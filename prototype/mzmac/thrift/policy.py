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

import mlx.core as mx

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
        if stats.freed_bytes == 0:                     # nothing left that this stage may release
            return None
        self.log.append({"t": now, "score": sig.score, "budget": budget, "need": need, "stage": stage,
                         "freed": stats.freed_bytes, "written": stats.written_bytes,
                         "stored": stats.stored, "stored_clean": stats.stored_clean,
                         "dropped_cols": stats.dropped_cols, "compressed": stats.compressed})
        return stats

    # --- section 3.3 ---
    def p_ctx(self, ctx, now: float) -> float:
        """Return probability of one conversation (equation 3).  Overridden by the oracle."""
        return self.survival.p_return(max(0.0, now - ctx.last_used), reuse=ctx.reuse,
                                      evict_returns=ctx.evict_returns)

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
            unbacked = sum(kv.cell_resident_bytes(col, i) for i, e in enumerate(col.entries) if not e.backup)
            if self.store_fmt == "q8":
                unbacked = sum((kv.q8_bytes(col.n) if e.state == KVState.RAW else kv.cell_resident_bytes(col, i))
                               for i, e in enumerate(col.entries) if not e.backup and e.state != KVState.STORED)
            W = prof.write_s(unbacked) + lam * unbacked
            V = block_value(p, c, r, W)
            store = {"value": V > 0, "always": True, "never": False}[self.admission]
            if store and unbacked and not self.write_budget.can_write(unbacked):
                store = False                      # hard limit of the write budget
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
        if self.victim_order == "value":
            out.sort(key=lambda x: (x.density, -x.col.start))
        else:                                      # recency only: oldest conversation, rear first
            out.sort(key=lambda x: (x.lru, -x.col.start))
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
                    if e.state == KVState.RAW:
                        core.apply("store" if e.backup else "compress", cand.col, layer, stats)
            mx.clear_cache()
            return stats
        dropped_s = {}                             # conversation -> recompute time it now owes
        for ctx in engine.kv.contexts.values():
            dropped_s[ctx.ctx_id] = sum(engine.profile.recompute_s(c.start, c.n) for c in ctx.columns if c.dropped)
        for cand in self.candidates(engine, now):
            if stats.freed_bytes >= need:
                break
            if cand.action == "drop":
                if self.max_recompute_s is not None and any(
                        dropped_s[r] + cand.c > self.max_recompute_s for r in cand.col.refs):
                    if not cand.unbacked or self.write_budget.can_write(cand.unbacked):
                        cand.action = "store"      # over the cap: pay the write instead
                    else:
                        continue
                else:
                    for r in cand.col.refs:
                        dropped_s[r] += cand.c
                    core.apply("drop", cand.col, stats=stats)
                    continue
            for layer in range(core.n_layers - 1, -1, -1):   # rear layers first, as in mzCache
                if stats.freed_bytes >= need:
                    break
                if cand.action == "store" and self.store_fmt == "q8":
                    core.apply("compress", cand.col, layer, stats)
                core.apply(cand.action, cand.col, layer, stats)
        mx.clear_cache()
        return stats


class MzFixedStepPolicy:
    """Baseline: mzCache's reaction to onTrimMemory, extended to several conversations in the
    most direct way.  Each signal at warning level releases `step_warn` of the full KV size,
    at critical level `step_critical`; nothing is ever dropped and nothing is admitted or
    refused: every released cell is written (or compressed, with compression='q8')."""

    def __init__(self, monitor=None, step_warn: float = 0.15, step_critical: float = 0.25):
        self.monitor = monitor or PressureMonitor()
        self.step_warn, self.step_critical = step_warn, step_critical
        self.last_signal = None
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
        if sig.level < 2:
            return None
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
            _, s = core.swapout(ctx, max(0.0, want / ctx_full), include_weights=False)
            stats.add(s)
        self.log.append({"t": now, "score": sig.score, "need": need, "freed": stats.freed_bytes,
                         "written": stats.written_bytes, "stored": stats.stored,
                         "stored_clean": stats.stored_clean, "dropped_cols": 0,
                         "compressed": stats.compressed})
        return stats
