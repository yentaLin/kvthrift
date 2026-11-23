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
"""

from ..types import KVState, SwapStats
from .pressure import BudgetController, PressureMonitor
from .survival import SurvivalModel
from .value import Candidate, block_value, p_block
from .write_budget import WriteBudget


class ThriftPolicy:
    def __init__(self, max_idle_kv_bytes: int, monitor=None, controller: BudgetController = None,
                 survival: SurvivalModel = None, write_budget: WriteBudget = None,
                 budget: str = "adaptive", victim_order: str = "value", admission: str = "value",
                 use_q8: bool = False, q8_hot_p: float = 0.5, clock=None,
                 probation: bool = False, max_recompute_s: float = None, store_fmt: str = "f16"):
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

    def maintain(self, engine, now: float):
        """Called at safe points (no request running).  Returns SwapStats or None."""
        sig = self.monitor.sample()
        self.last_signal = sig
        resident = engine.kv.resident_bytes()
        budget = self.controller.step(sig, resident) if self.budget_mode == "adaptive" else self.fixed_budget
        need = resident - budget
        stage = getattr(self.controller, "stage", "full") if self.budget_mode == "adaptive" else "full"
        if need <= 0:
            if hasattr(self.controller, "released"):
                self.controller.released(0)
            return None
        stats = self.release(engine, need, now, reversible_only=(stage == "reversible"))
        if hasattr(self.controller, "released"):
            self.controller.released(stats.freed_bytes, resident)
        self.log.append({"t": now, "score": sig.score, "budget": budget, "need": need, "stage": stage,
                         "freed": stats.freed_bytes, "shortfall": max(0, need - stats.freed_bytes),
                         "written": stats.written_bytes,
                         "stored": stats.stored, "stored_clean": stats.stored_clean,
                         "dropped_cols": stats.dropped_cols, "compressed": stats.compressed})
        return stats if stats.freed_bytes else None

    # --- section 3.3 ---
    def p_ctx(self, ctx, now: float) -> float:
        """Return probability of one conversation (equation 3).  Overridden by the oracle."""
        return self.survival.p_return(max(0.0, now - ctx.last_used), reuse=ctx.reuse,
                                      evict_returns=ctx.evict_returns)

    def admit(self, col, value: float) -> bool:
        return {"value": value > 0, "always": True, "never": False}[self.admission]

    def candidate_key(self, candidate):
        order = candidate.density if self.victim_order == "value" else candidate.lru
        return order, -candidate.col.start

    def store_bytes(self, kv, col, layer: int) -> int:
        e = col.entries[layer]
        if e.backup or e.state not in (KVState.RAW, KVState.COMPRESSED):
            return 0
        if self.store_fmt == "q8" and e.state == KVState.RAW:
            return kv.q8_bytes(col.n)
        return kv.cell_resident_bytes(col, layer)

    def candidates(self, engine, now: float):
        kv, prof = engine.kv, engine.profile
        lam = self.write_budget.shadow_price()
        p_ctx = {cid: self.p_ctx(c, now) for cid, c in kv.contexts.items()}
        out = []
        for col in kv.columns.values():
            resident = kv.col_resident_bytes(col)
            if resident == 0 or any(kv.contexts[r].running for r in col.refs):
                continue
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

    def release(self, engine, need: int, now: float, reversible_only: bool = False) -> SwapStats:
        """reversible_only: first response to pressure.  Only actions that write nothing and
        drop nothing: free cells whose SSD copy already exists, compress the rest to 8-bit in
        memory.  Memory comes back at once and the KV is one decompression away, so a release
        that turns out not to help costs almost nothing.  (8-bit is lossy; see exp6.)"""
        core, stats = engine.core, SwapStats()
        if reversible_only:
            cands = self.candidates(engine, now)
            cands.sort(key=lambda x: (x.unbacked > 0, x.density, -x.col.start))   # clean copies first
            for cand in cands:
                if stats.freed_bytes >= need:
                    break
                for layer in range(core.n_layers - 1, -1, -1):
                    if stats.freed_bytes >= need:
                        break
                    e = cand.col.entries[layer]
                    if e.state == KVState.RAW or (e.state == KVState.COMPRESSED and e.backup):
                        core.apply("store" if e.backup else "compress", cand.col, layer, stats)
            core.clear_cache()
            return stats

        self.release_candidates(engine, now, stats, need=need)
        core.clear_cache()
        return stats

    def release_candidates(self, engine, now: float, stats: SwapStats, *, need=float("inf"), theta=float("inf")):
        kv, core = engine.kv, engine.core
        dropped_s = {
            ctx.ctx_id: sum(engine.profile.recompute_s(c.start, c.n) for c in ctx.columns if c.dropped)
            for ctx in kv.contexts.values()
        }
        for cand in self.candidates(engine, now):
            if stats.freed_bytes >= need:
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
            for layer in range(core.n_layers - 1, -1, -1):   # rear layers first, as in mzCache
                if stats.freed_bytes >= need:
                    break
                if not storing:
                    core.apply("compress", col, layer, stats)
                    continue
                nbytes = self.store_bytes(kv, col, layer)
                if nbytes and not self.write_budget.can_write(nbytes):
                    denied = True
                    continue
                if self.store_fmt == "q8":
                    core.apply("compress", col, layer, stats)
                before = stats.written_bytes
                core.apply("store", col, layer, stats)
                if kv.on_write != self.write_budget.charge and stats.written_bytes > before:
                    self.write_budget.charge(stats.written_bytes - before)
            # Avoid deleting a backup we just paid to write in this pass.
            if denied and can_drop and stats.freed_bytes < need and not any(e.backup for e in col.entries):
                for r in col.refs:
                    dropped_s[r] += cand.c
                core.apply("drop", col, stats=stats)


class MzFixedStepPolicy:
    """Baseline: mzCache's reaction to onTrimMemory, extended to several conversations in the
    most direct way. Translate sampled pressure into discrete events: at most one
    warning and one escalation to critical per episode. Normal pressure rearms
    the baseline. Each event releases its fraction of the full KV size."""

    def __init__(self, monitor=None, step_warn: float = 0.15, step_critical: float = 0.25,
                 *, store_fmt: str = "f16"):
        self.monitor = monitor or PressureMonitor()
        self.step_warn, self.step_critical = step_warn, step_critical
        self.store_fmt = store_fmt
        self.last_signal = None
        self.peak_level = 1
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
        if sig.level not in (2, 4) or sig.level <= self.peak_level:
            return None
        self.peak_level = sig.level
        kv, core = engine.kv, engine.core
        full = kv.full_bytes()
        need = int(full * (self.step_critical if sig.level >= 4 else self.step_warn))
        stats = SwapStats()
        for ctx in sorted(kv.contexts.values(), key=lambda c: c.last_used):
            if stats.freed_bytes >= need or ctx.running:
                continue
            ctx_full = kv.full_bytes(ctx)
            if ctx_full == 0:
                continue
            want = kv.resident_bytes(ctx) - (need - stats.freed_bytes)
            _, s = core.swapout(ctx, max(0.0, want / ctx_full), include_weights=False,
                                store_fmt=self.store_fmt)
            stats.add(s)
        self.log.append({"t": now, "score": sig.score, "pressure_level": sig.level,
                         "need": need, "freed": stats.freed_bytes,
                         "written": stats.written_bytes, "stored": stats.stored,
                         "stored_clean": stats.stored_clean, "dropped_cols": 0,
                         "compressed": stats.compressed})
        return stats
