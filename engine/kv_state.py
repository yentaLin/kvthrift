"""Chunked KV state.  Port of mzcache/{include,src}/mzcache_kv_state.{h,cpp}.

THE STATE TABLE
---------------
mzCache keeps, per layer, `KVstate states[MAX_CHUNKS_PER_TENSOR]` (Raw / Compressed /
Stored) and three parallel chunk arrays.  Here the same table is

    Column.entries[layer]  ->  ChunkEntry(state, k, v, q, backup, ...)

A *column* is one run of <= 256 consecutive tokens of a conversation, across all layers
(mzCache's "chunk index").  One cell of the table, (layer, column), is mzCache's chunk.

    layer \\ column     c0   c1   c2   c3
        0              R    R    R    .        R = RAW         FP16 in unified memory
        1              R    R    C    .        C = COMPRESSED  8-bit in host RAM
        2              R    S    S    .        S = STORED      SSD only
        3              S    S    S    .        . = DROPPED     recompute on return

Transitions (functions below; the mzCache function each one ports is in its docstring):

    RAW --compress_chunk--> COMPRESSED --store_chunk--> STORED(q8)
    RAW --store_chunk-----> STORED(f16)        (free if entry.backup is already set)
    any --drop_column-----> DROPPED            (whole column: recompute rebuilds all layers)
    STORED     --read_job + materialize-->   RAW   (backup kept: next eviction costs no write)
    COMPRESSED --decomp_job + materialize--> RAW   (lossy)
    DROPPED    --recompute in core.swapin--> RAW

DIFFERENCES FROM mzCache (all forced by MLX or added for KVThrift)
------------------------------------------------------------------
* Joined vs chunk form.  mzCache's OpenCL kernel reads K/V through a chunk table, so chunks
  are the live buffers.  MLX attention needs one contiguous array per layer, so a context
  that is being used holds each layer *joined* (a stock mlx_lm KVCache).  A layer is split
  into independently allocated chunk arrays only when something in it must be released
  (split_layer).  MLX slices are views that keep the parent buffer alive, so the split
  copies with mx.contiguous; that is what makes a single cell releasable to macOS.
* Variable-length, immutable columns.  A column is sealed at the end of a turn and never
  rewritten, so an SSD copy never goes stale (no rewrite of a half-filled tail chunk).
* Several conversations, shared prefixes.  Columns are keyed by a hash of the whole token
  prefix and reference-counted (Column.refs), so two conversations with the same system
  prompt share cells.  mzCache manages one context.
* backup flag.  mzCache deletes store files after swap-in (clean_after_read).  Here the
  file is kept and the cell becomes RAW+backup, so releasing it again writes nothing.
* DROPPED state, for the restore-versus-recompute decision of KVThrift.
* Background release (async_io, 2026-11-23).  By default compress_chunk / store_chunk do the
  8-bit compression and the SSD write on the calling (main) thread, as mzCache's swap-out does
  inside its trim callback.  With async_io on, the main thread only copies the cell out of MLX
  into numpy and frees the MLX arrays; a WRITE worker compresses and writes, then sets the
  backup.  Until it is done the cell carries entry.pending: swap-in, drop and forget wait for it.
  The state changes at once (accounting, policy decisions), the file appears later.  Physical
  memory comes back in two steps: the MLX arrays at once (after clear_cache), the numpy copy
  when the worker finishes.  The write ceiling counts scheduled bytes, and the write-budget
  callback is charged when the write is scheduled, on the main thread.
* VOLATILE: one purgeable region per column (purgeable.py); macOS may purge it at will.
      RAW      --park_columns------> VOLATILE   (one memcpy out of MLX)
      VOLATILE --reclaim_column----> RAW        (kept: one memcpy back)
      VOLATILE --purged------------> STORED if every cell has a backup, else DROPPED
      VOLATILE --store_chunk-------> STORED
      VOLATILE --backup_volatile---> VOLATILE + SSD copy   (written from the region, region kept)
  volatile_free (release to purgeable, 2026-12-03): VOLATILE cells do not count as resident.
  The batch controller then counts them as available memory instead: macOS purges them when it
  needs pages, before it swaps.
"""

from __future__ import annotations

import array
import fcntl
import hashlib
import json
import os
import threading
import time
from typing import Optional

import mlx.core as mx
import numpy as np

from . import kernels
from .purgeable import PurgeableRegion
from .threadpool import CoreType
from .types import TOKENS_PER_CHUNK, STATE_CHAR, ChunkEntry, KVState

_F_NOCACHE = 48  # macOS: bypass the page cache (the O_DIRECT analogue mzCache relies on)


def _open(path: str, write: bool, nocache: bool) -> int:
    fd = os.open(path, (os.O_RDWR | os.O_CREAT) if write else os.O_RDONLY, 0o644)
    if nocache:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except OSError:
            pass
    return fd


def pread_full(fd: int, nbytes: int, offset: int) -> np.ndarray:
    buf = np.empty(nbytes, dtype=np.uint8)
    view, done = memoryview(buf), 0
    while done < nbytes:
        n = os.preadv(fd, [view[done:]], offset + done)
        if n <= 0:
            raise IOError(f"short read at {offset + done} ({done}/{nbytes} bytes)")
        done += n
    return buf


def joined_kv(cache):
    """(K, V) up to the offset; mlx_lm's `state` changed shape after 0.32.0."""
    return cache.keys[..., :cache.offset, :], cache.values[..., :cache.offset, :]


def set_joined_kv(cache, K, V):
    cache.keys, cache.values, cache.offset = K, V, K.shape[2]


def pwrite_full(fd: int, data, offset: int, on_progress=None) -> int:
    view = memoryview(data)
    if not view.c_contiguous:          # an MLX view: take a host copy
        view = memoryview(np.ascontiguousarray(np.array(data)))
    view, done = view.cast("B"), 0
    while done < len(view):
        n = os.pwrite(fd, view[done:], offset + done)
        if n <= 0:
            raise IOError(f"short write at {offset + done} ({done}/{len(view)} bytes)")
        done += n
        if on_progress is not None:
            on_progress(n)
    return done


class Column:
    """<= 256 consecutive tokens of some token prefix, all layers.  Immutable once sealed."""

    __slots__ = ("key", "parent", "start", "n", "entries", "refs", "f16_layers", "q8_layers", "probation",
                 "reuse", "evict")

    def __init__(self, key: str, parent: str, start: int, n: int, n_layers: int):
        self.key, self.parent, self.start, self.n = key, parent, start, n
        self.entries = [ChunkEntry() for _ in range(n_layers)]
        self.refs: set = set()          # ids of the conversations that contain this column
        self.f16_layers: set = set()    # layers present in <key>.f16
        self.q8_layers: set = set()     # layers present in <key>.q8
        self.probation = False          # just recomputed after a drop; not yet reused (policy.py)
        self.reuse = 0                  # requests that used this column again after it was created
        self.evict = 0                  # times it had left RAW and a request then needed it back

    @property
    def end(self) -> int:
        return self.start + self.n

    @property
    def dropped(self) -> bool:
        return self.entries[0].state == KVState.DROPPED


class ContextKV:
    """One conversation.  tokens[:kv_len] have KV; tokens[kv_len:] are waiting to be prefilled
    (normally the last sampled token)."""

    def __init__(self, ctx_id: str, n_layers: int, now: float):
        self.ctx_id = ctx_id
        self.tokens: list = []
        self.kv_len = 0
        self.columns: list = []
        self.joined: list = [None] * n_layers   # per layer: mlx_lm KVCache or None
        self.created = now
        self.last_used = now                    # end of the last reply
        self.turns = 0
        self.running = False
        # History used by the return prediction (thrift/survival.py):
        self.reuse = 0                 # R: times the conversation was used again (turns after the first)
        self.evict_returns = 0         # E: times it came back after some of its KV had been released
        self.released_since_use = False

    @property
    def covered(self) -> int:
        return self.columns[-1].end if self.columns else 0


class KVStateManager:
    def __init__(self, n_layers: int, kv_heads: int, head_dim: int, store_dir: str,
                 model_tag: str, thread_pool, nocache: bool = True, fsync: bool = False):
        self.n_layers, self.kv_heads, self.head_dim = n_layers, kv_heads, head_dim
        self.store_dir = store_dir
        os.makedirs(store_dir, exist_ok=True)
        self.root_key = hashlib.blake2b(model_tag.encode(), digest_size=12).hexdigest()
        self.pool = thread_pool
        self.nocache, self.fsync = nocache, fsync
        self.contexts: dict = {}
        self.columns: dict = {}
        self.children: dict = {}       # parent key -> [child keys]   (prefix trie)
        self.written_bytes = 0         # cumulative SSD bytes written (KV only)
        self.read_bytes = 0
        self.on_write = None           # callback(nbytes) -> the write budget
        self.write_limit_bytes = None  # optional cumulative experiment ceiling
        self.async_io = False          # background compression and writes (module docstring)
        self.write_bps_limit = None    # optional cap on the background write rate (bytes/s)
        self.pending_write_bytes = 0   # scheduled, not yet written
        self.inflight_bytes = 0        # numpy copies held by background jobs (still in memory)
        self.max_inflight_bytes = None # optional cap on inflight_bytes (see inflight_full)
        self.pending_wait_s = 0.0      # time callers spent waiting for background jobs
        self.io_error = None
        self._io_lock = threading.Lock()
        self.regions: dict = {}        # column key -> purgeable region (VOLATILE cells)
        self.region_factory = PurgeableRegion
        self.volatile_counts = {"parked": 0, "kept": 0, "purged": 0}
        self.volatile_free = False     # VOLATILE cells count as free, not resident (module docstring)

    # ---- geometry -------------------------------------------------------------------

    @property
    def token_bytes(self) -> int:
        """FP16 KV bytes of one token over all layers."""
        return self.n_layers * self.cell_bytes(1)

    def cell_bytes(self, n: int) -> int:
        """FP16 bytes of one cell (K and V) with n tokens."""
        return 2 * self.kv_heads * n * self.head_dim * 2

    def q8_bytes(self, n: int) -> int:
        return kernels.q8_nbytes(self.kv_heads, n, self.head_dim)

    def _path(self, col: Column, fmt: str) -> str:
        return os.path.join(self.store_dir, f"{col.key}.{fmt}")

    def _child_key(self, parent: str, toks) -> str:
        h = hashlib.blake2b(digest_size=12)
        h.update(parent.encode())
        h.update(array.array("q", toks).tobytes())
        return h.hexdigest()

    # ---- contexts -------------------------------------------------------------------

    def new_context(self, ctx_id: str, now: float) -> ContextKV:
        ctx = ContextKV(ctx_id, self.n_layers, now)
        self.contexts[ctx_id] = ctx
        return ctx

    def adopt_prefix(self, ctx: ContextKV, tokens: list) -> int:
        """Prefix-cache hit for a new conversation: walk the column trie and reference every
        column whose token prefix matches.  Returns the number of tokens covered."""
        assert not ctx.columns
        parent, pos = self.root_key, 0
        while True:
            hit = None
            for key in self.children.get(parent, ()):
                col = self.columns[key]
                # leave at least one token to prefill (its logits start the reply)
                if col.end < len(tokens) and self._child_key(parent, tokens[pos:col.end]) == key:
                    hit = col
                    break
            if hit is None:
                break
            for rid in hit.refs:                      # owners must expose chunk arrays
                owner = self.contexts[rid]
                for i in range(self.n_layers):
                    self.split_layer(owner, i)
            hit.refs.add(ctx.ctx_id)
            hit.reuse += 1
            ctx.columns.append(hit)
            parent, pos = hit.key, hit.end
        ctx.tokens, ctx.kv_len = list(tokens[:pos]), pos
        return pos

    def seal(self, ctx: ContextKV):
        """End of a turn: register columns for the tokens that gained KV.  Metadata only,
        the data stays in the joined caches.  (mzCache: mz_grow_chunks / register_grown_chunks.)"""
        assert all(c is not None for c in ctx.joined)
        if ctx.columns:                # re-chunk a short private tail that never reached the SSD
            tail = ctx.columns[-1]
            if (tail.n < TOKENS_PER_CHUNK and tail.refs == {ctx.ctx_id}
                    and not tail.f16_layers and not tail.q8_layers
                    and all(e.state == KVState.RAW and e.k is None for e in tail.entries)):
                ctx.columns.pop()
                self._forget(tail)
        pos = ctx.covered
        parent = ctx.columns[-1].key if ctx.columns else self.root_key
        while pos < ctx.kv_len:
            n = min(TOKENS_PER_CHUNK, ctx.kv_len - pos)
            key = self._child_key(parent, ctx.tokens[pos:pos + n])
            col = self.columns.get(key)
            if col is None:
                col = Column(key, parent, pos, n, self.n_layers)
                self.columns[key] = col
                self.children.setdefault(parent, []).append(key)
            col.refs.add(ctx.ctx_id)
            ctx.columns.append(col)
            if len(col.refs) > 1:      # someone else already owns this prefix: share it
                self.publish(ctx, col)
            parent, pos = key, pos + n

    def publish(self, ctx: ContextKV, col: Column):
        """Give a shared column chunk-form RAW data copied out of ctx's joined caches."""
        if col.key in self.regions:
            self.reclaim_column(col)
        new = []
        for i, e in enumerate(col.entries):
            if ctx.joined[i] is None or (e.state == KVState.RAW and e.k is not None):
                continue
            K, V = joined_kv(ctx.joined[i])
            e.k = mx.contiguous(K[..., col.start:col.end, :])
            e.v = mx.contiguous(V[..., col.start:col.end, :])
            e.q, e.host, e.state, e.lossy = None, None, KVState.RAW, False
            new += [e.k, e.v]
        mx.eval(new)

    def truncate(self, ctx: ContextKV, new_len: int) -> int:
        """Keep only whole columns inside tokens[:new_len] (the prompt diverged from history)."""
        keep = [c for c in ctx.columns if c.end <= new_len]
        b = keep[-1].end if keep else 0
        for col in ctx.columns[len(keep):]:
            self._unref(ctx, col)
        ctx.columns = keep
        for c in ctx.joined:
            if c is not None and c.offset > b:
                c.trim(c.offset - b)
        ctx.tokens, ctx.kv_len = ctx.tokens[:b], b
        return b

    def release_context(self, ctx: ContextKV):
        for col in ctx.columns:
            self._unref(ctx, col)
        ctx.columns, ctx.joined = [], [None] * self.n_layers
        self.contexts.pop(ctx.ctx_id, None)

    def _unref(self, ctx: ContextKV, col: Column):
        if len(col.refs) > 1:          # survivors need chunk-form data
            for i, e in enumerate(col.entries):
                if e.state == KVState.RAW and e.k is None and ctx.joined[i] is not None:
                    self.publish(ctx, col)
                    break
        col.refs.discard(ctx.ctx_id)
        if not col.refs:
            self._forget(col)

    def _forget(self, col: Column):
        self.wait_columns([col])       # a background write must not recreate the deleted file
        self._free_region(col)
        for e in col.entries:
            e.k = e.v = e.q = e.host = None
        self._delete_files(col)
        self.columns.pop(col.key, None)
        sib = self.children.get(col.parent)
        if sib and col.key in sib:
            sib.remove(col.key)

    def _delete_files(self, col: Column):
        paths = [self._path(col, f) for f, s in (("f16", col.f16_layers), ("q8", col.q8_layers)) if s]
        col.f16_layers, col.q8_layers = set(), set()
        for e in col.entries:
            e.backup = None
        if paths:                      # unlink off the critical path (mzCache: CoreType::FREE)
            # With background writes, unlink on the same FIFO worker: a later write of this
            # column (after a drop and recompute) must not be deleted by an earlier unlink.
            ct = CoreType.WRITE if self.async_io else CoreType.FREE
            self.pool.enqueue(ct, lambda: [os.path.exists(p) and os.remove(p) for p in paths])

    # ---- joined <-> chunk form --------------------------------------------------------

    def split_layer(self, ctx: ContextKV, layer: int):
        """Joined layer -> independently allocated chunk arrays (so cells can be released)."""
        c = ctx.joined[layer]
        if c is None:
            return
        K, V = joined_kv(c)
        new = []
        for col in ctx.columns:
            e = col.entries[layer]
            if e.state == KVState.RAW and e.k is None:
                e.k = mx.contiguous(K[..., col.start:col.end, :])
                e.v = mx.contiguous(V[..., col.start:col.end, :])
                new += [e.k, e.v]
        mx.eval(new)
        ctx.joined[layer] = None

    def ensure_chunk_form(self, col: Column, layer: int):
        for rid in col.refs:
            self.split_layer(self.contexts[rid], layer)

    # ---- swap-out primitives ----------------------------------------------------------

    def compress_chunk(self, col: Column, layer: int):
        """RAW -> COMPRESSED (8-bit, host RAM).  mzCache: mzcache_compress_chunks.
        Returns (freed_bytes, written_bytes, kind)."""
        e = col.entries[layer]
        if e.state != KVState.RAW:
            return 0, 0, None
        if e.backup:                   # a valid SSD copy exists: releasing is free, do that
            return self.store_chunk(col, layer)
        if self.async_io:
            k, v = self._take_host(col, layer)
            e.state, e.lossy = KVState.COMPRESSED, True

            def job(write):
                e.q = kernels.q8_compress(k, v)
            self._schedule(e, job, 0, host_bytes=k.nbytes + v.nbytes)
            return self.cell_bytes(col.n) - self.q8_bytes(col.n), 0, "compressed"
        self.ensure_chunk_form(col, layer)
        e.q = kernels.q8_compress(np.array(e.k[0]), np.array(e.v[0]))
        e.k = e.v = None
        e.state, e.lossy = KVState.COMPRESSED, True
        return self.cell_bytes(col.n) - e.q.nbytes, 0, "compressed"

    def store_q8_chunk(self, col: Column, layer: int):
        """RAW -> STORED(q8) in one step (compress, then write the 8-bit file).  Synchronously
        this is compress_chunk + store_chunk; with async_io both run on the worker.
        Returns [(freed, written, kind), ...] for the transitions it made."""
        e = col.entries[layer]
        if e.state == KVState.VOLATILE:  # FP16 only
            return [self.store_chunk(col, layer)]
        if not self.async_io or e.state != KVState.RAW or e.backup:
            out = [self.compress_chunk(col, layer)]
            if col.entries[layer].state == KVState.COMPRESSED:
                out.append(self.store_chunk(col, layer))
            return out
        size = self.q8_bytes(col.n)
        self._check_limit(size)
        k, v = self._take_host(col, layer)
        e.state, e.lossy = KVState.STORED, True
        offset = layer * size

        def job(write):
            payload = kernels.q8_pack(kernels.q8_compress(k, v))
            write(col, "q8", payload, offset)
            col.q8_layers.add(layer)
            e.backup = "q8"
        self._schedule(e, job, size, host_bytes=k.nbytes + v.nbytes)
        return [(self.cell_bytes(col.n) - size, 0, "compressed"), (size, size, "stored")]

    def store_chunk(self, col: Column, layer: int):
        """RAW -> STORED (FP16 file) or COMPRESSED -> STORED (q8 file).
        mzCache: mzcache_store_chunks and, for the q8 case, mzcache_offload_arenas.
        Also VOLATILE -> STORED (FP16 file written from the region; see _store_volatile)."""
        e = col.entries[layer]
        if e.state == KVState.VOLATILE:
            return self._store_volatile(col, layer)
        if e.pending is not None and e.state == KVState.COMPRESSED:
            self.wait_entries([e])     # its 8-bit payload is still being computed
        if not e.backup and e.state in (KVState.RAW, KVState.COMPRESSED):
            self._check_limit(self.cell_bytes(col.n) if e.state == KVState.RAW else self.q8_bytes(col.n))
        if self.async_io and not e.backup and e.state in (KVState.RAW, KVState.COMPRESSED):
            if e.state == KVState.RAW:
                nb = self.cell_bytes(col.n)
                k, v = self._take_host(col, layer)
                half = nb // 2

                def job(write):
                    write(col, "f16", k, layer * nb)
                    write(col, "f16", v, layer * nb + half)
                    col.f16_layers.add(layer)
                    e.backup = "f16"
                fmt_size, freed, host = nb, nb, k.nbytes + v.nbytes
            else:
                q, nb = e.q, self.q8_bytes(col.n)

                def job(write):
                    write(col, "q8", kernels.q8_pack(q), layer * nb)
                    col.q8_layers.add(layer)
                    e.backup = "q8"
                fmt_size, freed, host = nb, q.nbytes, q.nbytes
                e.q = None
            e.state = KVState.STORED
            self._schedule(e, job, fmt_size, host_bytes=host)
            return freed, fmt_size, "stored"
        written = 0
        if e.state == KVState.RAW:
            self.ensure_chunk_form(col, layer)
            nb = self.cell_bytes(col.n)
            if e.backup is None:
                fd = _open(self._path(col, "f16"), True, self.nocache)
                try:
                    half = nb // 2
                    written += pwrite_full(fd, e.k, layer * nb, self._record_write)
                    written += pwrite_full(fd, e.v, layer * nb + half, self._record_write)
                    if self.fsync:
                        os.fsync(fd)
                finally:
                    os.close(fd)
                e.backup = "f16"
                col.f16_layers.add(layer)
            e.k = e.v = None
            freed = nb
        elif e.state == KVState.COMPRESSED:
            if e.backup is None:
                fd = _open(self._path(col, "q8"), True, self.nocache)
                try:
                    written += pwrite_full(fd, kernels.q8_pack(e.q), layer * self.q8_bytes(col.n), self._record_write)
                    if self.fsync:
                        os.fsync(fd)
                finally:
                    os.close(fd)
                e.backup = "q8"
                col.q8_layers.add(layer)
            freed = e.q.nbytes
            e.q = None
        else:
            return 0, 0, None
        e.state = KVState.STORED
        return freed, written, ("stored" if written else "stored_clean")

    def _record_write(self, nbytes: int):
        with self._io_lock:
            self.written_bytes += nbytes
        if self.on_write:              # main-thread writes only; background ones are charged when scheduled
            self.on_write(nbytes)

    # ---- background release (async_io) ------------------------------------------------

    def _check_limit(self, size: int):
        if self.write_limit_bytes is not None:
            with self._io_lock:
                total = self.written_bytes + self.pending_write_bytes
            if total + size > self.write_limit_bytes:
                raise RuntimeError(f"KV write would exceed --max-write-gb: "
                                   f"{total} + {size} > {self.write_limit_bytes} bytes")

    def _take_host(self, col: Column, layer: int):
        """Main thread: copy a RAW cell out of MLX into numpy and drop the MLX arrays."""
        self.ensure_chunk_form(col, layer)
        e = col.entries[layer]
        k, v = np.array(e.k[0]), np.array(e.v[0])
        e.k = e.v = None
        return k, v

    def _write_file(self, col: Column, fmt: str, data, offset: int, on_progress):
        fd = _open(self._path(col, fmt), True, self.nocache)
        try:
            pwrite_full(fd, np.ascontiguousarray(data) if isinstance(data, np.ndarray) else data,
                        offset, on_progress)
            if self.fsync:
                os.fsync(fd)
        finally:
            os.close(fd)

    def _schedule(self, e: ChunkEntry, job, write_bytes: int, host_bytes: int = 0):
        """Run `job(write)` on the WRITE worker; e.pending is set until it has finished.

        host_bytes: the numpy copy the job holds.  The MLX arrays are already freed, so these
        bytes are still in memory until the job ends: inflight_bytes counts them, and the
        policy treats a release as done only once inflight_bytes is back to zero.
        write_bytes: what the job will write.  pending_write_bytes counts the part not written
        yet (each written chunk moves from pending to written_bytes), so the write ceiling
        never counts a byte twice."""
        done = threading.Event()
        e.pending = done
        with self._io_lock:
            self.pending_write_bytes += write_bytes
            self.inflight_bytes += host_bytes
        if write_bytes and self.on_write:  # charged now, on the main thread (WriteBudget is not thread-safe)
            self.on_write(write_bytes)
        progress = [0]

        def advance(n: int):
            with self._io_lock:
                self.written_bytes += n
                self.pending_write_bytes -= n
            progress[0] += n

        def write(col, fmt, data, offset):
            self._write_file(col, fmt, data, offset, advance)

        def run():
            t0 = time.perf_counter()
            try:
                job(write)
            except BaseException as ex:    # surfaced to the main thread by wait_entries / drain
                self.io_error = self.io_error or ex
            finally:
                with self._io_lock:
                    self.pending_write_bytes -= write_bytes - progress[0]
                    self.inflight_bytes -= host_bytes
                if write_bytes and self.write_bps_limit:
                    time.sleep(max(0.0, write_bytes / self.write_bps_limit - (time.perf_counter() - t0)))
                e.pending = None
                done.set()
        self.pool.enqueue(CoreType.WRITE, run)

    def has_pending(self, col: Column) -> bool:
        return any(e.pending is not None for e in col.entries)

    def inflight_full(self) -> bool:
        """The background copies have reached max_inflight_bytes: schedule no more for now."""
        return self.max_inflight_bytes is not None and self.inflight_bytes >= self.max_inflight_bytes

    def drain(self) -> float:
        """Wait for every background job; raise if one of them failed.  Returns the wait."""
        t0 = time.perf_counter()
        self.pool.wait_idle_all()
        waited = time.perf_counter() - t0
        self.pending_wait_s += waited
        if self.io_error is not None:
            raise RuntimeError(f"background KV release failed: {self.io_error}") from self.io_error
        return waited

    def wait_entries(self, entries) -> float:
        """Block until the background jobs of these cells are done.  Returns the wait."""
        t0 = time.perf_counter()
        for e in entries:
            ev = e.pending
            if ev is not None:
                ev.wait()
        waited = time.perf_counter() - t0
        self.pending_wait_s += waited
        if self.io_error is not None:
            raise RuntimeError(f"background KV release failed: {self.io_error}") from self.io_error
        return waited

    def wait_columns(self, cols) -> float:
        return self.wait_entries([e for col in cols for e in col.entries])

    def drop_column(self, col: Column) -> int:
        """Any state -> DROPPED for every layer of the column; SSD copies are deleted."""
        if col.dropped:
            return 0
        self.wait_columns([col])
        freed = self.col_resident_bytes(col)
        self._free_region(col)
        for i, e in enumerate(col.entries):
            if e.state == KVState.RAW:
                self.ensure_chunk_form(col, i)
            e.k = e.v = e.q = e.host = None
            e.state, e.lossy = KVState.DROPPED, False
        self._delete_files(col)
        return freed

    # ---- swap-in primitives -------------------------------------------------------------

    def read_job(self, col: Column, layer: int):
        """Worker thread: SSD -> host buffers.  mzCache: kv_read_worker."""
        e = col.entries[layer]
        H, n, D = self.kv_heads, col.n, self.head_dim
        if e.backup == "f16":
            nb = self.cell_bytes(n)
            fd = _open(self._path(col, "f16"), False, self.nocache)
            try:
                buf = pread_full(fd, nb, layer * nb)
            finally:
                os.close(fd)
            a = buf.view(np.float16).reshape(2, H, n, D)
            e.host = (a[0], a[1])
        elif e.backup == "q8":
            nb = self.q8_bytes(n)
            fd = _open(self._path(col, "q8"), False, self.nocache)
            try:
                buf = pread_full(fd, nb, layer * nb)
            finally:
                os.close(fd)
            e.host = kernels.q8_decompress(kernels.q8_unpack(buf, H, n, D))
            e.lossy = True
        else:
            raise IOError(f"column {col.key} layer {layer}: STORED without a backup")
        self.read_bytes += nb
        return nb

    def decomp_job(self, col: Column, layer: int):
        """Worker thread: q8 in RAM -> FP16 host buffers.  mzCache: kv_decomp_worker."""
        e = col.entries[layer]
        e.host = kernels.q8_decompress(e.q)

    def materialize(self, col: Column, layer: int):
        """Main thread: host buffers -> chunk-form mx.arrays; the cell becomes RAW."""
        e = col.entries[layer]
        if e.host is not None:
            k, v = e.host
            e.k, e.v = mx.array(k)[None], mx.array(v)[None]
            e.host, e.q = None, None
            e.state = KVState.RAW

    # ---- VOLATILE (purgeable regions; module docstring) ---------------------------------

    def _views(self, col: Column, layer: int, buf: np.ndarray):
        """(k, v) FP16 views [kv_heads, n, head_dim] of one cell inside a column's region."""
        nb = self.cell_bytes(col.n)
        a = buf[layer * nb:(layer + 1) * nb].view(np.float16).reshape(2, self.kv_heads, col.n, self.head_dim)
        return a[0], a[1]

    def can_park(self, col: Column) -> bool:
        return (col.key not in self.regions and not col.dropped and not self.has_pending(col)
                and all(e.state == KVState.RAW for e in col.entries))

    def park_columns(self, cols) -> int:
        """RAW -> VOLATILE for whole columns.  Layer by layer, so at most one extra layer is in
        MLX at a time.  Returns the bytes moved."""
        cols = [c for c in cols if self.can_park(c)]
        if not cols:
            return 0
        bufs = {}
        for col in cols:
            region = self.region_factory(self.n_layers * self.cell_bytes(col.n))
            self.regions[col.key] = region
            bufs[col.key] = region.array()
        for layer in range(self.n_layers):
            for col in cols:
                self.ensure_chunk_form(col, layer)
                e = col.entries[layer]
                assert e.k is not None, f"column @{col.start} layer {layer}: RAW without data"
                k, v = self._views(col, layer, bufs[col.key])
                np.copyto(k, np.array(e.k[0], copy=False))   # MLX -> region: the one copy
                np.copyto(v, np.array(e.v[0], copy=False))
                e.k = e.v = None
                e.state = KVState.VOLATILE
            mx.clear_cache()
        for col in cols:
            self.regions[col.key].make_volatile()
        self.volatile_counts["parked"] += len(cols)
        return sum(self.n_layers * self.cell_bytes(c.n) for c in cols)

    def _hold(self, col: Column) -> bool:
        """Make the region readable.  False: it was purged (the column is settled)."""
        region = self.regions[col.key]
        if not region.volatile:
            return True
        if region.make_nonvolatile():
            return True
        self._settle_purged(col)
        return False

    def reclaim_column(self, col: Column) -> bool:
        """VOLATILE -> RAW if kept, else settled.  Returns whether it was kept."""
        if col.key not in self.regions:
            return True
        if not self._hold(col):
            return False
        buf = self.regions[col.key].array()
        new = []
        for layer, e in enumerate(col.entries):
            if e.state == KVState.VOLATILE:
                k, v = self._views(col, layer, buf)
                e.k, e.v = mx.array(k)[None], mx.array(v)[None]     # mx.array copies the data
                e.state, e.lossy = KVState.RAW, False
                new += [e.k, e.v]
        mx.eval(new)
        self._free_region(col)
        self.volatile_counts["kept"] += 1
        return True

    def _settle_purged(self, col: Column):
        """Purged: STORED if every lost cell has a backup, else the whole column is DROPPED."""
        self._free_region(col)
        self.volatile_counts["purged"] += 1
        lost = [e for e in col.entries if e.state == KVState.VOLATILE]
        if all(e.backup for e in lost):
            for e in lost:
                e.state = KVState.STORED
        else:
            self.drop_column(col)

    def _free_region(self, col: Column):
        region = self.regions.pop(col.key, None)
        if region is not None:
            region.free()

    def _store_volatile(self, col: Column, layer: int):
        """VOLATILE -> STORED, written from the region; frees it after the last cell."""
        e = col.entries[layer]
        if e.backup is None and not self._hold(col):
            return 0, 0, None          # purged meanwhile
        written = 0
        if e.backup is None:
            nb = self.cell_bytes(col.n)
            self._check_limit(nb)
            k, v = self._views(col, layer, self.regions[col.key].array())
            fd = _open(self._path(col, "f16"), True, self.nocache)
            try:
                written += pwrite_full(fd, k, layer * nb, self._record_write)
                written += pwrite_full(fd, v, layer * nb + nb // 2, self._record_write)
                if self.fsync:
                    os.fsync(fd)
            finally:
                os.close(fd)
            e.backup = "f16"
            col.f16_layers.add(layer)
        e.state = KVState.STORED
        if all(x.state != KVState.VOLATILE for x in col.entries):
            self._free_region(col)
        return self.cell_bytes(col.n), written, ("stored" if written else "stored_clean")

    def backup_volatile(self, col: Column, layer: int):
        """Write the SSD copy of one VOLATILE cell from its region and keep the region: the cell
        stays VOLATILE (purge then means STORED, not DROPPED).  Returns (0, written, kind)."""
        e = col.entries[layer]
        if e.state != KVState.VOLATILE or e.backup:
            return 0, 0, None
        if not self._hold(col):
            return 0, 0, None          # purged meanwhile
        nb = self.cell_bytes(col.n)
        self._check_limit(nb)
        k, v = self._views(col, layer, self.regions[col.key].array())
        fd = _open(self._path(col, "f16"), True, self.nocache)
        written = 0
        try:
            written += pwrite_full(fd, k, layer * nb, self._record_write)
            written += pwrite_full(fd, v, layer * nb + nb // 2, self._record_write)
            if self.fsync:
                os.fsync(fd)
        finally:
            os.close(fd)
        e.backup = "f16"
        col.f16_layers.add(layer)
        return 0, written, "stored"

    def revolatile(self):
        """Hand regions read during a release back to macOS."""
        for region in self.regions.values():
            if not region.volatile:
                region.make_volatile()

    def refresh_volatile(self) -> int:
        """Settle purged columns.  Returns how many."""
        n = 0
        for key in list(self.regions):
            region = self.regions.get(key)
            if region is not None and region.volatile and region.purged():
                self._settle_purged(self.columns[key])
                n += 1
        return n

    def volatile_bytes(self) -> int:
        """Bytes in VOLATILE cells not yet found purged."""
        return sum(self.cell_bytes(self.columns[k].n) * sum(e.state == KVState.VOLATILE
                                                            for e in self.columns[k].entries)
                   for k in self.regions)

    # ---- accounting ---------------------------------------------------------------------

    def cell_resident_bytes(self, col: Column, layer: int) -> int:
        e = col.entries[layer]
        if e.state == KVState.RAW:
            return self.cell_bytes(col.n)
        if e.state == KVState.COMPRESSED:
            return e.q.nbytes if e.q is not None else self.q8_bytes(col.n)   # None: being compressed
        if e.state == KVState.VOLATILE:
            return self.cell_bytes(col.n) if col.key in self.regions and not self.volatile_free else 0
        return 0

    def col_resident_bytes(self, col: Column) -> int:
        return sum(self.cell_resident_bytes(col, i) for i in range(self.n_layers))

    def resident_bytes(self, ctx: Optional[ContextKV] = None) -> int:
        """KV bytes resident in RAM (each shared column counted once)."""
        cols = ctx.columns if ctx is not None else self.columns.values()
        return sum(self.col_resident_bytes(c) for c in cols)

    def full_bytes(self, ctx: Optional[ContextKV] = None) -> int:
        cols = ctx.columns if ctx is not None else self.columns.values()
        return sum(self.n_layers * self.cell_bytes(c.n) for c in cols)

    def stored_file_bytes(self) -> int:
        return sum(len(c.f16_layers) * self.cell_bytes(c.n) + len(c.q8_layers) * self.q8_bytes(c.n)
                   for c in self.columns.values())

    def state_table(self, ctx: ContextKV) -> str:
        """The table from the module docstring, for one conversation ('*' = cell has an SSD copy)."""
        lines = [f"ctx {ctx.ctx_id}: {ctx.kv_len} tokens, {len(ctx.columns)} columns, "
                 f"resident {self.resident_bytes(ctx) / 2**20:.1f} / {self.full_bytes(ctx) / 2**20:.1f} MiB, "
                 f"reuse {ctx.reuse}, returns after eviction {ctx.evict_returns}"]
        for i in range(self.n_layers):
            row = "".join(STATE_CHAR[c.entries[i].state] + ("*" if c.entries[i].backup else " ")
                          for c in ctx.columns)
            lines.append(f"  L{i:02d} {'J' if ctx.joined[i] is not None else ' '} {row}")
        return "\n".join(lines)

    # ---- restart (workload W4) ------------------------------------------------------------

    def save_index(self, path: Optional[str] = None):
        """Persist what is needed to reuse SSD copies after a restart."""
        self.pool.wait_idle_all()
        cols = {c.key: {"parent": c.parent, "start": c.start, "n": c.n,
                        "f16": sorted(c.f16_layers), "q8": sorted(c.q8_layers)}
                for c in self.columns.values()}
        ctxs = {c.ctx_id: {"tokens": c.tokens, "kv_len": c.kv_len, "last_used": c.last_used,
                           "turns": c.turns, "reuse": c.reuse, "evict_returns": c.evict_returns,
                           "columns": [col.key for col in c.columns]}
                for c in self.contexts.values()}
        path = path or os.path.join(self.store_dir, "index.json")
        with open(path + ".tmp", "w") as f:
            json.dump({"root": self.root_key, "saved": time.time(), "columns": cols, "contexts": ctxs}, f)
        os.replace(path + ".tmp", path)

    def load_index(self, path: Optional[str] = None) -> int:
        """Rebuild the table from an index: fully backed-up columns come back STORED, the rest
        DROPPED (their RAM content died with the old process)."""
        path = path or os.path.join(self.store_dir, "index.json")
        if not os.path.exists(path):
            return 0
        with open(path) as f:
            idx = json.load(f)
        if idx.get("root") != self.root_key:
            return 0
        full = set(range(self.n_layers))
        for key, m in idx["columns"].items():
            col = Column(key, m["parent"], m["start"], m["n"], self.n_layers)
            fmt = "f16" if set(m["f16"]) == full else "q8" if set(m["q8"]) == full else None
            if fmt and os.path.exists(self._path(col, fmt)):
                setattr(col, f"{fmt}_layers", set(full))
                for e in col.entries:
                    e.state, e.backup = KVState.STORED, fmt
            else:
                for e in col.entries:
                    e.state = KVState.DROPPED
            self.columns[key] = col
            self.children.setdefault(col.parent, []).append(key)
        for cid, m in idx["contexts"].items():
            ctx = self.new_context(cid, m["last_used"])
            ctx.tokens, ctx.kv_len, ctx.turns = m["tokens"], m["kv_len"], m["turns"]
            ctx.reuse, ctx.evict_returns = m.get("reuse", 0), m.get("evict_returns", 0)
            ctx.columns = [self.columns[k] for k in m["columns"]]
            for col in ctx.columns:
                col.refs.add(cid)
        for key in [k for k, c in self.columns.items() if not c.refs]:
            self._forget(self.columns[key])
        return len(idx["contexts"])
