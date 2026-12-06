"""Core types.  Port of mzcache/include/mzcache_types.h.

mzCache (Android)                      ->  engine (macOS / MLX)
-----------------------------------------------------------------------
TOKENS_PER_CHUNK = 256                 ->  TOKENS_PER_CHUNK = 256 (max; a column may be shorter)
enum KVstate {Raw, Compressed, Stored} ->  KVState {RAW, COMPRESSED, STORED} + DROPPED (KVThrift)
raw_chunk / compressed_chunk /         ->  ChunkEntry: one (layer, column) cell. K and V of the
  stored_chunk in array_of_chunks          same cell always share one state, as in mzCache.
layer_kv_chunks.states[chunk]          ->  Column.entries[layer].state   (see kv_state.py)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Optional

TOKENS_PER_CHUNK = 256


class KVState(IntEnum):
    RAW = 0         # FP16 in unified memory (mx.array), directly usable by attention
    COMPRESSED = 1  # 8-bit quantized, resident in host RAM (lossy)        [mzCache: Compressed]
    STORED = 2      # only on the SSD (FP16 lossless, or q8 if it was compressed first) [mzCache: Stored]
    DROPPED = 3     # nowhere: must be recomputed from the tokens          [KVThrift addition]
    VOLATILE = 4    # FP16 in a purgeable region; macOS may purge it      [Volatile addition]


STATE_CHAR = {KVState.RAW: "R", KVState.COMPRESSED: "C", KVState.STORED: "S", KVState.DROPPED: ".",
              KVState.VOLATILE: "V"}


@dataclass
class QChunk:
    """8-bit quantized K and V of one cell (FLEXGEN_8BIT analogue): uint8 codes plus
    per-channel min/max in FP16, like mzCache's compressed_chunk.mins / .maxs."""
    kq: Any
    kmin: Any
    kmax: Any
    vq: Any
    vmin: Any
    vmax: Any

    @property
    def nbytes(self) -> int:
        return sum(a.nbytes for a in (self.kq, self.kmin, self.kmax, self.vq, self.vmin, self.vmax))


@dataclass
class ChunkEntry:
    """State of one (layer, column) cell."""
    state: KVState = KVState.RAW
    # RAW in chunk form: [1, kv_heads, n, head_dim] FP16 mx.arrays.  None while the owning
    # context holds this layer in joined form (ContextKV.joined[layer]); state is still RAW.
    k: Any = None
    v: Any = None
    q: Optional[QChunk] = None      # COMPRESSED payload
    backup: Optional[str] = None    # valid SSD copy of this cell: None | "f16" | "q8"
    lossy: bool = False             # RAW content came from q8 (not bit-identical to the original)
    host: Any = None                # (k_np, v_np) staged by a restore worker, not yet an mx.array
    pending: Any = None             # threading.Event while a background compress/write of this cell runs


@dataclass
class SwapStats:
    """What one release (swap-out) pass did."""
    freed_bytes: int = 0
    written_bytes: int = 0
    stored: int = 0        # cells RAW/COMPRESSED -> STORED with a write
    stored_clean: int = 0  # cells -> STORED for free (a valid backup already existed)
    compressed: int = 0
    dropped_cols: int = 0
    parked_cols: int = 0   # columns RAW -> VOLATILE
    unloaded_layers: int = 0
    deferred: int = 0      # passes stopped by their time cap with need left (released next pass)
    pass_s: float = 0.0    # main-thread time of the pass(es)

    def add(self, o: "SwapStats") -> "SwapStats":
        for f in self.__dataclass_fields__:
            setattr(self, f, getattr(self, f) + getattr(o, f))
        return self


@dataclass
class SwapinStats:
    """Timing breakdown of one swap-in + prefill (mzCache logs 'swapin phases')."""
    ttft_s: float = 0.0
    enqueue_s: float = 0.0
    stall_s: float = 0.0        # main thread blocked on layer sync (restore not ready)
    assemble_s: float = 0.0     # host buffers -> mx.arrays, joining chunks
    compute_s: float = 0.0      # GPU prefill (new suffix + recomputed holes)
    restored_cells: int = 0
    decompressed_cells: int = 0
    read_bytes: int = 0
    recomputed_tokens: int = 0
    prefilled_tokens: int = 0
    reloaded_layers: int = 0
    prefix_hit_tokens: int = 0
    volatile_kept_cols: int = 0
    volatile_purged_cols: int = 0
    extra: dict = field(default_factory=dict)
