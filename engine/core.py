"""Swap-out ladder and overlapped swap-in.  Port of mzcache/{include,src}/mzcache_core.{h,cpp}.

mzcache_core::swapout(target_ratio)   ->  MzCore.swapout(ctx, target_ratio)
mzcache_core::swapin_generate(...)    ->  MzCore.swapin_prefill(ctx, new_tokens)
derive_swapout_plan (kv_state.cpp)    ->  MzCore.derive_swapout_plan(ctx)
initialize_layer_sync / LayerSync     ->  the first block of swapin_prefill + threadpool.LayerSync

What is kept from mzCache
* Eviction order: rear layers first, last chunk first.  Restoration order: front layers
  first.  The prefill thread waits on a layer's LayerSync right before computing that layer,
  so reading layers i+1.. from the SSD overlaps with the GPU computing layer i.
* The per-layer chunk_bound that splits a layer into "compress" and "store" cells by
  decomp_load_ratio = D / (D + R_kv), so both restore pipelines finish together, and the
  per_layer_balance cells that are compressed next to each unloaded weight layer.
* The three phases of swapout: KV cells, then weight layers, then compressed cells to the SSD.

What is different on macOS
* No graph-allocation promise (g_graph_alloc_promise): MLX has no preallocated graph buffer
  that the restore jobs could race with.
* No decode_chunk_aligned: a live context is a joined array, so a prefill batch may cross
  256-token boundaries; columns are cut afterwards, at seal time.
* The ladder is derived from the state table on every call instead of keeping cursors
  (cur_layer_idx_to_compress ...), so growth of the context needs no apply_pending_growth.
* swapin_prefill also recomputes DROPPED columns (KVThrift), front to back, as extra
  prefill segments before the new tokens.
* swapin_prefill first takes back VOLATILE columns; purged ones are restored or recomputed.
"""

from __future__ import annotations

import time

import mlx.core as mx
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import KVCache

from .kv_state import joined_kv, set_joined_kv
from .threadpool import CoreType, LayerSync
from .types import TOKENS_PER_CHUNK, KVState, SwapinStats, SwapStats


class MzCore:
    def __init__(self, model, kv, weights, pool, profile, compression: str = "none",
                 prefill_step: int = 512):
        assert compression in ("none", "q8")
        self.model, self.kv, self.weights, self.pool = model, kv, weights, pool
        self.profile, self.compression, self.prefill_step = profile, compression, prefill_step
        self.layers = model.model.layers
        self.n_layers = len(self.layers)
        self.trace_layers = False      # diagnostics: per-layer timings in SwapinStats.extra["layers"]

    @staticmethod
    def clear_cache():
        mx.clear_cache()

    # ================================ swap-out ==========================================

    def apply(self, op: str, col, layer: int = -1, stats: SwapStats = None) -> SwapStats:
        """Run one state transition and account for it."""
        stats = stats if stats is not None else SwapStats()
        before = stats.freed_bytes
        try:
            return self._apply(op, col, layer, stats)
        finally:
            if stats.freed_bytes > before:     # something of this column left memory
                for rid in col.refs:
                    self.kv.contexts[rid].released_since_use = True

    def _apply(self, op: str, col, layer: int, stats: SwapStats) -> SwapStats:
        if op == "park":
            moved = self.kv.park_columns([col])
            stats.parked_cols += 1 if moved else 0
            if self.kv.volatile_free:      # release to purgeable: the bytes now count as free
                stats.freed_bytes += moved
            return stats
        if op == "drop":
            freed = self.kv.drop_column(col)
            stats.freed_bytes += freed
            stats.dropped_cols += 1 if freed or col.dropped else 0
            return stats
        if op == "store_q8":           # compress, then write the 8-bit file (one job with kv.async_io)
            results = self.kv.store_q8_chunk(col, layer)
        else:
            fn = {"compress": self.kv.compress_chunk, "backup_volatile": self.kv.backup_volatile}.get(op, self.kv.store_chunk)
            results = [fn(col, layer)]
        for freed, written, kind in results:
            stats.freed_bytes += freed
            stats.written_bytes += written
            if kind:
                setattr(stats, kind, getattr(stats, kind) + 1)
        return stats

    def derive_swapout_plan(self, ctx):
        """Per-layer chunk_bound: columns [0, bound) of a layer are compressed, [bound, N) stored.
        Front layers are compress-only until per_layer_balance * n_layers cells are covered:
        their restoration has to overlap with weight reads, which keep the SSD busy."""
        N, L = len(ctx.columns), self.n_layers
        if self.compression != "q8":
            return [0] * L, 0
        ratio = self.profile.decomp_load_ratio()
        balance = 0
        if self.weights is not None and self.weights.supported:
            balance = min(N, self.profile.per_layer_balance(self.weights.layer_bytes[0],
                                                            self.kv.cell_bytes(TOKENS_PER_CHUNK)))
        n_balance, cur, balancing, bound = balance * L, 0, True, []
        for _ in range(L):
            if balancing and cur + N > n_balance:
                comp_only = n_balance - cur
                bound.append(int(comp_only + (N - comp_only) * ratio))
                balancing = False
            elif balancing:
                bound.append(N)
                cur += N
            else:
                bound.append(int(N * ratio))
        return bound, balance

    def ladder(self, ctx):
        """Every KV action of a full swap-out, in mzCache order."""
        bound, balance = self.derive_swapout_plan(ctx)
        acts = []
        for i in range(self.n_layers - 1, -1, -1):
            cols = ctx.columns
            acts += [("store", cols[k], i) for k in range(len(cols) - 1, bound[i] - 1, -1)]
            acts += [("compress", cols[k], i) for k in range(bound[i] - 1, -1, -1)]
        return acts, balance

    def swapout(self, ctx, target_ratio: float, include_weights: bool = True, *, store_fmt: str = "f16",
                deadline: float = None):
        """Release this context (and, if weights are managed, the model) until
        resident / full <= target_ratio.  Returns (ratio reached, SwapStats).
        deadline: time.perf_counter() value after which no further cell is started."""
        kv = self.kv
        w = self.weights if (include_weights and self.weights is not None and self.weights.supported) else None
        stats = SwapStats()
        w_full = sum(w.layer_bytes) if w else 0
        full = kv.full_bytes(ctx) + w_full
        if full == 0:
            return 1.0, stats
        w_loaded = sum(b for b, u in zip(w.layer_bytes, w.unloaded) if not u) if w else 0
        start = kv.resident_bytes(ctx) + w_loaded

        def ratio():
            if stats.freed_bytes > 0 and ((deadline is not None and time.perf_counter() >= deadline)
                                          or (kv.async_io and kv.inflight_full())):
                return -1.0            # out of time or of background room: every loop stops
            return (start - stats.freed_bytes) / full

        def apply(op, col, layer):
            self.apply("store_q8" if op == "store" and store_fmt == "q8" else op, col, layer, stats)

        acts, balance = self.ladder(ctx)
        acts = [a for a in acts if a[1].entries[a[2]].state == KVState.RAW]
        n_bal = min(len(acts), balance * self.n_layers) if w else 0
        phase1, phase2 = acts[:len(acts) - n_bal], acts[len(acts) - n_bal:]

        # Phase 1: KV cells, rear layers first
        for op, col, layer in phase1:
            if ratio() <= target_ratio:
                break
            apply(op, col, layer)
        # Phase 2: one weight layer at a time, each with its balance cells
        if w and ratio() > target_ratio:
            while w.cur_layer_idx_to_unload >= 0 and ratio() > target_ratio:
                for op, col, layer in phase2[:balance]:
                    apply(op, col, layer)
                phase2 = phase2[balance:]
                freed = w.unload_layers(1)
                stats.freed_bytes += freed
                stats.unloaded_layers += 1
            for op, col, layer in phase2:
                if ratio() <= target_ratio:
                    break
                apply(op, col, layer)
        # Phase 3: compressed cells to the SSD (mzCache: arena offload), rear layers first
        if ratio() > target_ratio:
            for i in range(self.n_layers - 1, -1, -1):
                for col in reversed(ctx.columns):
                    if ratio() <= target_ratio:
                        break
                    e = col.entries[i]
                    if e.state == KVState.COMPRESSED and e.pending is None:   # pending: still compressing
                        self.apply("store", col, i, stats)
                if ratio() <= target_ratio:
                    break
        mx.clear_cache()               # hand the freed buffers back to macOS
        return (start - stats.freed_bytes) / full, stats

    # ================================ swap-in ===========================================

    def _job(self, kind, col, layer, sync):
        def run():
            try:
                if kind == "w":
                    self.weights.read_job(layer)
                elif kind == "r":
                    self.kv.read_job(col, layer)
                else:
                    self.kv.decomp_job(col, layer)
                sync.task_done()
            except BaseException as ex:  # surfaced on the prefill thread by LayerSync.wait
                sync.task_done(ex)
        return run

    def _advance(self, ctx, layer: int, cache, upto: int):
        """Extend a layer's joined cache with restored chunks so that it covers tokens [0, upto)."""
        off = cache.offset if cache.keys is not None else 0
        if off >= upto:
            return
        ks, vs, used = [], [], []
        if off > 0:
            K0, V0 = joined_kv(cache)
            ks.append(K0)
            vs.append(V0)
        for col in ctx.columns:
            if col.start < off:
                continue
            if col.end > upto:
                break
            e = col.entries[layer]
            assert e.k is not None, f"layer {layer} column @{col.start}: {e.state.name} has no data"
            ks.append(e.k)
            vs.append(e.v)
            used.append(col)
        K = mx.concatenate(ks, axis=2) if len(ks) > 1 else ks[0]
        V = mx.concatenate(vs, axis=2) if len(vs) > 1 else vs[0]
        mx.eval(K, V)
        set_joined_kv(cache, K, V)
        for col in used:               # private cells now live in the joined cache only
            if len(col.refs) == 1:
                col.entries[layer].k = col.entries[layer].v = None

    def head(self, h):
        m = self.model
        out = m.model.norm(h)
        return m.lm_head(out) if hasattr(m, "lm_head") else m.model.embed_tokens.as_linear(out)

    def swapin_prefill(self, ctx, new_tokens, overlap: bool = True):
        """Restore the context and prefill `new_tokens`; returns (logits of the last token, stats).

        overlap=True  : mzCache swapin_generate (restore overlapped with prefill)
        overlap=False : mzCache swapin_generate_no_prefill_overlap (restore, then prefill)
        """
        kv, L, st = self.kv, self.n_layers, SwapinStats()
        t_start = time.perf_counter()
        tokens = ctx.tokens + list(new_tokens)
        total, kv_before = len(tokens), ctx.kv_len
        assert total > kv_before, "nothing to prefill"

        # --- background release jobs of this context must finish before its restore is planned
        waited = kv.wait_columns(ctx.columns)
        st.stall_s += waited
        st.extra["pending_wait_s"] = waited

        # --- history for the return prediction (reuse count R, returns after eviction E)
        if kv_before > 0:
            ctx.reuse += 1
            came_back_evicted = False
            for col in ctx.columns:
                col.reuse += 1
                if any(e.state != KVState.RAW for e in col.entries):
                    col.evict += 1
                    came_back_evicted = True
            if came_back_evicted or ctx.released_since_use:
                ctx.evict_returns += 1
        ctx.released_since_use = False

        # --- VOLATILE columns back
        t = time.perf_counter()
        for col in ctx.columns:
            if col.key in kv.regions:
                if kv.reclaim_column(col):
                    st.volatile_kept_cols += 1
                else:
                    st.volatile_purged_cols += 1
        st.extra["volatile_reclaim_s"] = time.perf_counter() - t

        # --- initialize_layer_sync: count what every layer waits for, then enqueue front-first
        w = self.weights
        sync, jobs = [], []
        for i in range(L):
            lj = [("w", None)] if (w is not None and w.unloaded[i]) else []
            for col in ctx.columns:
                e = col.entries[i]
                if e.state == KVState.STORED:
                    lj.append(("r", col))
                    st.read_bytes += kv.cell_bytes(col.n) if e.backup == "f16" else kv.q8_bytes(col.n)
                elif e.state == KVState.COMPRESSED:
                    lj.append(("d", col))
            sync.append(LayerSync(len(lj)))
            jobs.append(lj)
        for i in range(L):
            for kind, col in jobs[i]:
                self.pool.enqueue(CoreType.DECOMP if kind == "d" else CoreType.READ,
                                  self._job(kind, col, i, sync[i]))
                st.restored_cells += kind == "r"
                st.decompressed_cells += kind == "d"
                st.reloaded_layers += kind == "w"
        st.enqueue_s = time.perf_counter() - t_start
        if not overlap:
            t = time.perf_counter()
            for s in sync:
                s.wait()
            st.stall_s += time.perf_counter() - t

        # --- segments to compute: DROPPED holes front to back, then the new tokens
        segs, hole = [], None
        for col in ctx.columns:
            if col.dropped:
                hole = [col.start, col.end] if hole is None else [hole[0], col.end]
            elif hole is not None:
                segs.append(tuple(hole))
                hole = None
        if hole is not None:
            segs.append(tuple(hole))
        st.recomputed_tokens = sum(e - s for s, e in segs)
        segs.append((kv_before, total))
        st.prefilled_tokens = total - kv_before
        steps = [(a, min(a + self.prefill_step, e)) for s, e in segs
                 for a in range(s, e, self.prefill_step)]

        caches = [c if c is not None else KVCache() for c in ctx.joined]
        ready = [False] * L
        embed = self.model.model.embed_tokens
        h = None
        for s, e in steps:
            h = embed(mx.array([tokens[s:e]]))
            for i, layer in enumerate(self.layers):
                if not ready[i]:
                    t = time.perf_counter()
                    sync[i].wait()             # mzCache: wait_for_layer_sync(layer)
                    t2 = time.perf_counter()
                    st.stall_s += t2 - t
                    for kind, col in jobs[i]:
                        if kind == "w":
                            w.materialize(i)
                        else:
                            kv.materialize(col, i)
                    st.assemble_s += time.perf_counter() - t2
                    ready[i] = True
                t = time.perf_counter()
                self._advance(ctx, i, caches[i], s)
                t2 = time.perf_counter()
                st.assemble_s += t2 - t
                mask = create_attention_mask(h, caches[i])
                h = layer(h, mask, cache=caches[i])
                mx.eval(h, caches[i].keys, caches[i].values)
                t3 = time.perf_counter()
                st.compute_s += t3 - t2
                if self.trace_layers:      # restore jobs of later layers still running during this compute
                    st.extra.setdefault("layers", []).append(
                        (s, i, t2 - t_start, t3 - t2, sum(x.remaining for x in sync[i + 1:])))
        logits = self.head(h[:, -1:, :])[:, -1, :]
        mx.eval(logits)

        for col in ctx.columns:                # recomputed holes are RAW again (data is joined)
            if col.dropped:
                col.probation = True
                for e in col.entries:
                    e.state, e.backup, e.lossy = KVState.RAW, None, False
        ctx.joined, ctx.tokens, ctx.kv_len = caches, tokens, total
        for col in ctx.columns:                # other conversations need chunk-form copies
            if len(col.refs) > 1:
                kv.publish(ctx, col)
        st.ttft_s = time.perf_counter() - t_start
        return logits, st
