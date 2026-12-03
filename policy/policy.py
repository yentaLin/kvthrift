"""Policies: what to release, when, and into which state.

ThriftPolicy       KVThrift.  Budget from the pressure controller (3.2); victims and their
                   target state from the block value (3.3); writes gated by the write budget.
MzFixedStepPolicy  The 'mzCache-style port' baseline of the midterm: a fixed share per
                   pressure signal, least recently used conversation first, mzCache ladder
                   inside it, every released cell written or compressed (no admission control).

ThriftPolicy's switches give the ablations of section 3.4:
    budget="fixed"        RQ1: fixed instead of pressure-adaptive budget
    victim_order="lru"    RQ2: recency-only eviction
    admission="always"    RQ3: write-through persistence
    admission="never"     RQ3: discard-and-recompute

Protection (2026-11-23).  With `protect_s` set, a conversation used in the last `protect_s`
seconds, or one the application said is waiting for a tool (hint_tool_call), is protected: its
KV does not count against the idle-KV budget and is not released.  Protected KV is released
only once the controller has confirmed in this episode that releasing helps
(FeedbackController.confirmed), or at critical pressure with a controller that cannot tell.
hint_done marks a finished task: return probability 0, so it goes first and is not written.
In the 8B agent pilot without this, a long conversation was restored and released again
about a second later, three times.

Volatile: park_idle makes idle KV purgeable.  It still counts as resident until purged, so the
release rules are unchanged; a VOLATILE column is released whole.
"""

import time

from engine.types import KVState, SwapStats
from .pressure import BudgetController, PressureMonitor
from .survival import SurvivalModel
from .value import Candidate, block_value, p_block
from .write_budget import WriteBudget


class ThriftPolicy:
    def __init__(self, max_idle_kv_bytes: int, monitor=None, controller: BudgetController = None,
                 survival: SurvivalModel = None, write_budget: WriteBudget = None,
                 budget: str = "adaptive", victim_order: str = "value", admission: str = "value",
                 use_q8: bool = False, q8_hot_p: float = 0.5, clock=None,
                 probation: bool = False, max_recompute_s: float = None, store_fmt: str = "f16",
                 protect_s: float = None, max_pass_s: float = None, volatile_idle_s: float = None):
        assert budget in ("adaptive", "fixed") and victim_order in ("value", "lru")
        assert admission in ("value", "always", "never")
        self.monitor = monitor or PressureMonitor()
        self.controller = controller or BudgetController(max_idle_kv_bytes)
        self.survival = survival or SurvivalModel()
        self.write_budget = write_budget or WriteBudget(clock=clock)
        self.budget_mode, self.victim_order, self.admission = budget, victim_order, admission
        self.use_q8, self.q8_hot_p = use_q8, q8_hot_p
        # probation: a column that was just recomputed is not written again until its conversation
        #   returns once more (avoids the write burst right after a mispredicted drop).
        # max_recompute_s: cap on the recompute time one conversation may accumulate through drops
        #   (bounds the worst-case resume latency, which an expected value ignores).
        self.probation, self.max_recompute_s = probation, max_recompute_s
        # store_fmt="q8": whatever is written goes to the SSD as 8-bit (about half the bytes, lossy).
        assert store_fmt in ("f16", "q8")
        self.store_fmt = store_fmt
        # protect_s: see the module docstring.  max_pass_s: main-thread time cap of one release
        #   pass; what is left is released by the next maintain() (needs kv.async_io to pay off).
        self.protect_s, self.max_pass_s = protect_s, max_pass_s
        self.volatile_idle_s = volatile_idle_s
        self.hints = {}              # ctx_id -> protected until (application said: waiting for a tool)
        self.done = set()            # ctx_ids the application said are finished
        self.fixed_budget = max_idle_kv_bytes
        self.last_signal = None
        self.log = []                # one dict per release pass

    # --- hooks called by the engine ---
    def attach(self, engine):
        engine.kv.on_write = self.write_budget.charge

    def observe_gap(self, gap_s: float):
        self.survival.add_gap(gap_s)

    def observe_end(self):
        self.survival.add_ended()

    # --- task state from the application (agent tool loops) ---
    def hint_tool_call(self, ctx_id: str, expected_s: float, now: float):
        """The conversation called a tool and returns when it answers: protect it a while."""
        self.done.discard(ctx_id)
        self.hints[ctx_id] = now + 1.5 * max(0.0, expected_s) + 1.0

    def hint_done(self, ctx_id: str):
        self.hints.pop(ctx_id, None)
        self.done.add(ctx_id)

    def protected(self, ctx, now: float) -> bool:
        if ctx.ctx_id in self.done:
            return False
        if ctx.running or self.hints.get(ctx.ctx_id, float("-inf")) > now:
            return True
        return self.protect_s is not None and now - ctx.last_used < self.protect_s

    def protected_columns(self, engine, now: float, allow: bool) -> dict:
        """id(column) -> column for the columns of protected conversations."""
        if allow or (self.protect_s is None and not self.hints):
            return {}
        kv = engine.kv
        keep = {cid for cid, c in kv.contexts.items() if self.protected(c, now)}
        return {id(col): col for col in kv.columns.values() if col.refs & keep}

    def maintain(self, engine, now: float):
        """Called at safe points (no request running).  Returns SwapStats or None."""
        sig = self.monitor.sample()
        self.last_signal = sig
        kv = engine.kv
        if getattr(kv, "regions", None):
            kv.refresh_volatile()
        if hasattr(self.controller, "confirmed") and self.budget_mode == "adaptive":
            allow = self.controller.confirmed
        else:
            allow = sig.score >= 0.95
        keep = self.protected_columns(engine, now, allow)
        resident = kv.resident_bytes()
        protected = sum(kv.col_resident_bytes(col) for col in keep.values())
        idle = resident - protected
        # Background jobs of the last release still hold their copies: its effect cannot show yet.
        settling = getattr(kv, "inflight_bytes", 0) > 0
        if self.budget_mode == "adaptive":
            budget = (self.controller.step(sig, idle, settling=settling)
                      if hasattr(self.controller, "confirmed") else self.controller.step(sig, idle))
        else:
            budget = self.fixed_budget
        need = idle - budget
        stage = getattr(self.controller, "stage", "full") if self.budget_mode == "adaptive" else "full"
        if need <= 0:
            if hasattr(self.controller, "released"):
                self.controller.released(0)
            if self.volatile_idle_s is not None:
                self.park_idle(engine, now, self.volatile_idle_s, exclude=keep)
            return None
        stats = self.release(engine, need, now, reversible_only=(stage == "reversible"), exclude=keep)
        if hasattr(self.controller, "released"):
            self.controller.released(stats.freed_bytes, idle)
        self.log.append({"t": now, "score": sig.score, "budget": budget, "need": need, "stage": stage,
                         "protected": protected, "pass_s": stats.pass_s, "deferred": stats.deferred,
                         "freed": stats.freed_bytes, "shortfall": max(0, need - stats.freed_bytes),
                         "written": stats.written_bytes,
                         "stored": stats.stored, "stored_clean": stats.stored_clean,
                         "dropped_cols": stats.dropped_cols, "compressed": stats.compressed})
        return stats if stats.freed_bytes else None

    # --- section 3.3 ---
    def p_ctx(self, ctx, now: float) -> float:
        """Return probability of one conversation (equation 3).  Overridden by the oracle."""
        if ctx.ctx_id in self.done:
            return 0.0
        return self.survival.p_return(max(0.0, now - ctx.last_used), reuse=ctx.reuse,
                                      evict_returns=ctx.evict_returns)

    def admit(self, col, value: float) -> bool:
        return {"value": value > 0, "always": True, "never": False}[self.admission]

    def candidate_key(self, candidate):
        order = candidate.density if self.victim_order == "value" else candidate.lru
        return order, -candidate.col.start

    def store_bytes(self, kv, col, layer: int) -> int:
        e = col.entries[layer]
        if e.backup or e.state not in (KVState.RAW, KVState.COMPRESSED, KVState.VOLATILE):
            return 0
        if self.store_fmt == "q8" and e.state == KVState.RAW:
            return kv.q8_bytes(col.n)
        return kv.cell_resident_bytes(col, layer)

    def candidates(self, engine, now: float, exclude=frozenset()):
        kv, prof = engine.kv, engine.profile
        lam = self.write_budget.shadow_price()
        p_ctx = {cid: self.p_ctx(c, now) for cid, c in kv.contexts.items()}
        out = []
        for col in kv.columns.values():
            resident = kv.col_resident_bytes(col)
            if (resident == 0 or id(col) in exclude or any(kv.contexts[r].running for r in col.refs)
                    or getattr(kv, "has_pending", lambda _c: False)(col)):
                continue                           # pending: already being released in the background
            p = p_block(p_ctx[r] for r in col.refs)
            c = prof.recompute_s(col.start, col.n)
            r = prof.restore_s(kv.n_layers * kv.cell_bytes(col.n))
            unbacked = sum(self.store_bytes(kv, col, i) for i in range(kv.n_layers))
            W = prof.write_s(unbacked) + lam * unbacked
            V = block_value(p, c, r, W)
            store = self.admit(col, V)
            if store and unbacked and self.probation and col.probation:
                store = False                      # recomputed, not reused yet: do not write it again
            if not store and unbacked == 0:
                store = True                       # a full SSD copy exists: keeping it is free
            action, loss = ("store", p * r + W) if store else ("drop", p * c)
            if (self.use_q8 and engine.core.compression == "q8" and action == "store" and unbacked
                    and p >= self.q8_hot_p and any(e.state == KVState.RAW for e in col.entries)):
                action, loss = "compress", p * resident / prof.decomp_bps
            lru = max(kv.contexts[r].last_used for r in col.refs)
            out.append(Candidate(col, p, c, r, W, V, action, loss, resident, unbacked, lru))
        out.sort(key=self.candidate_key)
        return out

    def _out_of_time(self, started: float, stats: SwapStats, kv=None) -> bool:
        """Past the pass cap, or the background copies are at their cap, once something was
        released (every pass makes progress)."""
        if stats.freed_bytes <= 0:
            return False
        if kv is not None and getattr(kv, "inflight_full", lambda: False)():
            return True
        return self.max_pass_s is not None and time.perf_counter() - started >= self.max_pass_s

    def release(self, engine, need: int, now: float, reversible_only: bool = False,
                exclude=frozenset()) -> SwapStats:
        """reversible_only: first response to pressure.  Only actions that write nothing and
        drop nothing: free cells whose SSD copy already exists, compress the rest to 8-bit in
        memory.  Memory comes back at once and the KV is one decompression away, so a release
        that turns out not to help costs almost nothing.  (8-bit is lossy; see benchmarks/sim/q8_quality.py.)"""
        core, stats = engine.core, SwapStats()
        started = time.perf_counter()
        if reversible_only:
            cands = self.candidates(engine, now, exclude)
            cands.sort(key=lambda x: (x.unbacked > 0, x.density, -x.col.start))   # clean copies first
            for cand in cands:
                if stats.freed_bytes >= need or self._out_of_time(started, stats, engine.kv):
                    break
                for layer in range(core.n_layers - 1, -1, -1):
                    if stats.freed_bytes >= need or self._out_of_time(started, stats, engine.kv):
                        break
                    e = cand.col.entries[layer]
                    if e.state == KVState.VOLATILE and e.backup:
                        core.apply("store", cand.col, layer, stats)     # free: the copy exists
                    elif e.state == KVState.RAW or (e.state == KVState.COMPRESSED and e.backup):
                        core.apply("store" if e.backup else "compress", cand.col, layer, stats)
        else:
            self.release_candidates(engine, now, stats, need=need, exclude=exclude, started=started)
        if hasattr(engine.kv, "revolatile"):
            engine.kv.revolatile()
        core.clear_cache()
        stats.deferred = int(stats.freed_bytes < need and self._out_of_time(started, stats, engine.kv))
        stats.pass_s = time.perf_counter() - started
        return stats

    def release_candidates(self, engine, now: float, stats: SwapStats, *, need=float("inf"), theta=float("inf"),
                           exclude=frozenset(), started: float = None):
        kv, core = engine.kv, engine.core
        dropped_s = {
            ctx.ctx_id: sum(engine.profile.recompute_s(c.start, c.n) for c in ctx.columns if c.dropped)
            for ctx in kv.contexts.values()
        }
        started = time.perf_counter() if started is None else started
        for cand in self.candidates(engine, now, exclude):
            if stats.freed_bytes >= need or self._out_of_time(started, stats, engine.kv):
                break
            if cand.density >= theta:
                continue
            col = cand.col
            can_drop = self.max_recompute_s is None or all(
                dropped_s[r] + cand.c <= self.max_recompute_s for r in col.refs
            )
            can_drop = can_drop and cand.p * cand.c / cand.resident < theta
            if cand.action == "drop" and can_drop:
                for r in col.refs:
                    dropped_s[r] += cand.c
                core.apply("drop", col, stats=stats)
                continue
            storing = cand.action in ("drop", "store")
            if storing and (cand.p * cand.r + cand.W) / cand.resident >= theta:
                continue
            denied = False
            whole = any(e.state == KVState.VOLATILE for e in col.entries)
            for layer in range(core.n_layers - 1, -1, -1):   # rear layers first, as in mzCache
                if not whole and (stats.freed_bytes >= need or self._out_of_time(started, stats, engine.kv)):
                    break
                if not storing:
                    core.apply("compress", col, layer, stats)
                    continue
                nbytes = self.store_bytes(kv, col, layer)
                if nbytes and not self.write_budget.can_write(nbytes):
                    denied = True
                    continue
                before = stats.written_bytes
                if self.store_fmt == "q8" and getattr(kv, "async_io", False):
                    core.apply("store_q8", col, layer, stats)    # compress + write as one background job
                else:
                    if self.store_fmt == "q8":
                        core.apply("compress", col, layer, stats)
                    core.apply("store", col, layer, stats)
                if kv.on_write != self.write_budget.charge and stats.written_bytes > before:
                    self.write_budget.charge(stats.written_bytes - before)
            # Avoid deleting a backup we just paid to write in this pass.
            if denied and can_drop and stats.freed_bytes < need and not any(e.backup for e in col.entries):
                for r in col.refs:
                    dropped_s[r] += cand.c
                core.apply("drop", col, stats=stats)


    def park_idle(self, engine, now: float, idle_s: float, max_bytes: float = float("inf"),
                  exclude=frozenset()) -> SwapStats:
        """Park columns of conversations idle >= idle_s, longest idle first, up to ~max_bytes."""
        kv, stats, moved = engine.kv, SwapStats(), 0
        started = time.perf_counter()
        for ctx in sorted(kv.contexts.values(), key=lambda c: c.last_used):
            if moved >= max_bytes:
                break
            if ctx.running or now - ctx.last_used < idle_s or self.protected(ctx, now):
                continue
            cols = [c for c in ctx.columns if id(c) not in exclude and kv.can_park(c)
                    and all(not kv.contexts[r].running and now - kv.contexts[r].last_used >= idle_s
                            for r in c.refs)]
            if cols:
                moved += kv.park_columns(cols)
                stats.parked_cols += len(cols)
        stats.pass_s = time.perf_counter() - started
        return stats


class MzFixedStepPolicy:
    """Baseline: mzCache's reaction to onTrimMemory, extended to several conversations in the
    most direct way. Translate sampled pressure into discrete events: at most one
    warning and one escalation to critical per episode. Normal pressure rearms
    the baseline. Each event releases its fraction of the full KV size.

    max_pass_s caps the main-thread time of one maintain(); what an event still owes is
    released by the following calls (the same mechanism ThriftPolicy uses), so the amount per
    event does not change, only when it is done."""

    def __init__(self, monitor=None, step_warn: float = 0.15, step_critical: float = 0.25,
                 *, store_fmt: str = "f16", max_pass_s: float = None):
        self.monitor = monitor or PressureMonitor()
        self.step_warn, self.step_critical = step_warn, step_critical
        self.store_fmt = store_fmt
        self.max_pass_s = max_pass_s
        self.last_signal = None
        self.peak_level = 1
        self.owed = 0                # bytes an event asked for that are not released yet
        self.log = []

    def attach(self, engine):
        pass

    def observe_gap(self, gap_s: float):
        pass

    def observe_end(self):
        pass

    def maintain(self, engine, now: float):
        sig = self.monitor.sample()
        self.last_signal = sig
        if sig.level == 1:
            self.peak_level = 1
        kv, core = engine.kv, engine.core
        event = sig.level in (2, 4) and sig.level > self.peak_level
        if event:
            self.peak_level = sig.level
            self.owed = int(kv.full_bytes() * (self.step_critical if sig.level >= 4 else self.step_warn))
        if self.owed <= 0:
            return None
        need = self.owed
        started = time.perf_counter()
        deadline = started + self.max_pass_s if self.max_pass_s is not None else None
        stats = SwapStats()
        for ctx in sorted(kv.contexts.values(), key=lambda c: c.last_used):
            if stats.freed_bytes >= need or ctx.running:
                continue
            if stats.freed_bytes > 0 and ((deadline is not None and time.perf_counter() >= deadline)
                                          or getattr(kv, "inflight_full", lambda: False)()):
                break
            ctx_full = kv.full_bytes(ctx)
            if ctx_full == 0:
                continue
            want = kv.resident_bytes(ctx) - (need - stats.freed_bytes)
            _, s = core.swapout(ctx, max(0.0, want / ctx_full), include_weights=False,
                                store_fmt=self.store_fmt, deadline=deadline)
            stats.add(s)
        progress = stats.freed_bytes > 0
        self.owed = max(0, need - stats.freed_bytes) if progress else 0   # nothing left to release: drop the rest
        stats.deferred = int(self.owed > 0)
        stats.pass_s = time.perf_counter() - started
        self.log.append({"t": now, "score": sig.score, "pressure_level": sig.level, "event": int(event),
                         "pass_s": stats.pass_s, "deferred": stats.deferred,
                         "need": need, "freed": stats.freed_bytes,
                         "written": stats.written_bytes, "stored": stats.stored,
                         "stored_clean": stats.stored_clean, "dropped_cols": 0,
                         "compressed": stats.compressed})
        return stats
