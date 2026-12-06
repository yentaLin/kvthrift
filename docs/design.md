# Design

KVThrift serves several LLM conversations on a 16 GB Apple Silicon Mac, where the model and every other app share one pool of unified memory. When another app needs memory, KVThrift gives KV cache back *before* macOS has to swap, and gets it back quickly when the conversation returns.

- **When and how much**: a watermark on available memory (`policy/watermark.py`).
- **Which KV and how**: KVThrift's block value decides, per 256-token column, whether to write it to the SSD or drop it (`policy/policy.py`).
- **Getting it back**: the engine restores stored KV layer by layer, overlapped with prefill (`engine/core.py`).
- **Volatile**: released KV is handed to macOS as purgeable memory instead of being freed, so the OS takes it only when it needs the pages (`engine/purgeable.py`).

## 1. Engine (`engine/`)

An MLX port of the mzCache architecture (MobiCom 2026), extended to several conversations.

| File | Contents |
|---|---|
| `types.py` | `KVState`, `ChunkEntry` (one cell), `SwapStats` |
| `kv_state.py` | the state table and every state transition; SSD files; purgeable regions |
| `core.py` | swap-out ladder; swap-in overlapped with prefill; recompute of dropped columns |
| `engine.py` | `MacKVEngine`: model, conversations, prefix sharing, safe points for the policy |
| `purgeable.py` | Mach purgeable memory (`mach_vm_allocate` + `mach_vm_purgable_control`) |
| `profile.py` | device cost profile: recompute α/β, SSD read/write, q8 speed |
| `kernels.py`, `weights.py`, `threadpool.py`, `osmem.py` | 8-bit KV, weight-layer unload, worker pool, macOS memory counters |

**State table.** A *column* is up to 256 consecutive tokens of a conversation across all layers; a *cell* is one (layer, column). On Llama-3.1-8B (FP16 KV) a cell is 1 MiB, a column 32 MiB, a token 128 KiB.

| State | Where the cell is | Origin |
|---|---|---|
| `RAW` | FP16 in MLX memory | mzCache |
| `COMPRESSED` | 8-bit in RAM (lossy) | mzCache |
| `STORED` | only on the SSD | mzCache |
| `DROPPED` | nowhere; recomputed on return | KVThrift |
| `VOLATILE` | FP16 in a purgeable region; macOS may purge it | Volatile |

```
RAW --store--> STORED --read back--> RAW      (the SSD copy is kept: releasing again writes nothing)
RAW --drop---> DROPPED --recompute--> RAW
RAW --park---> VOLATILE --take back--> RAW    (kept: one memcpy)
               VOLATILE --purged--> STORED if every cell has an SSD copy, else DROPPED
```

**Differences from mzCache** (forced by MLX or added for several conversations): a conversation in use holds each layer as one contiguous array, cut into separately allocated chunks only when something must be released (MLX slices are views, so the cut copies); columns are immutable, so SSD copies never go stale; columns are keyed by a hash of the token prefix and shared between conversations; SSD files are kept after a restore (`backup`); optional background writes (`async_io`).

**Restore.** `swapin_prefill` queues SSD reads per layer, front layers first; the prefill waits on a layer only right before computing it, so reading overlaps compute. Dropped columns are recomputed front to back as extra prefill segments.

## 2. Policy (`policy/`)

At every safe point (before each turn, and every second while all conversations are idle):

```
avail = (free + inactive) pages          read from the sampler process, every 0.25 s
N     = new KV of the next turn + T      T = 512 MiB of per-turn temporary buffers
M     = avail − F − R − N                F = 10% of RAM, R = 1 GiB reserve
M ≤ 0 → release ceil(−M / Q) batches     Q = 192 MiB
```

Which KV goes, and how (`ThriftPolicy.release`, `--victim-order value --admission value`):

```
V = p (c − r) − W      p: return probability (survival model of think times)
                       c: recompute time, r: read-back time
                       W: write time + λ × bytes (λ rises as the write budget is used)
V > 0 → write to the SSD, V ≤ 0 → drop; lowest expected loss per byte first
```

The conversation about to run is never released. Cells that already have an SSD copy are released for free.

| File | Contents |
|---|---|
| `watermark.py` | the watermark rule (`BatchRule`) and its tried extensions |
| `policy.py` | `ThriftPolicy` (block value, release, protection, Volatile); `MzFixedStepPolicy` (mzCache Trigger / Full baselines) |
| `survival.py`, `value.py`, `write_budget.py` | p, V and λ |
| `pressure.py`, `background.py`, `price.py` | the earlier pressure-score controller (not part of the current method) |

**Baselines and ablations** (names as in the paper). No Release; vLLM-Metal (stock server, fixed KV pool); mzCache Trigger (release 15% / 25% of all KV, LRU, write, when macOS pressure rises to warning / critical) and mzCache Full (the same, with an 8-bit in-RAM tier first); Fixed KV Cap (release whenever KV exceeds 2 GiB); Store All (watermark, LRU, always write); Drop All (watermark, never write); Value Order (watermark, value order, always write); Value Admission (watermark, LRU, write if V > 0). KVThrift is watermark, value order, write if V > 0.

**Tried and left off by default** (all behind flags): releasing one batch early when the time to the line is short (`--policy ttx`); a dynamic reserve (`--policy dynamic`); three release levels plus weight unloading (`--tiers --allow-weights`); protecting recently used conversations (`--protect-s`); T growing with prompt length. None improved the main results; see `experiments.md` §3.

**Why the earlier controller was replaced.** The first design combined a hand-weighted pressure score with a feedback budget controller. In the signal study the score warned ≥ 2 s before only 2 of 28 slowdowns (avail: 9 of 28; macOS pressure level: 0 of 28), and an idle machine already scored above its release threshold.

## 3. Volatile (tested; not used)

macOS can purge memory marked *volatile* (purgeable) whenever it needs pages, without paging it out, and stops counting it in the owner's footprint. Volatile asked: instead of freeing what the watermark releases, can we leave it to macOS and keep it if the OS never needs it? In the 8B relief experiment the answer was no; KVThrift frees released KV. The mechanism stays in the engine (strategy `volatile`) so the result can be reproduced.

**Mechanics** (`engine/kv_state.py`, `engine/purgeable.py`):
- `park_columns` copies a column's cells out of MLX into one purgeable region per column and marks it volatile. The column is the unit because macOS purges a region whole and the column is also the unit of recompute. One memcpy; the MLX arrays are freed.
- At the start of a turn, `reclaim_column` marks the region non-volatile, which reports whether it was purged. Kept: one memcpy back. Purged: the column becomes STORED (every cell has an SSD copy) or DROPPED (recompute).
- `refresh_volatile` finds purged regions at each safe point, so resident-memory accounting stays exact.
- `backup_volatile` writes a cell's SSD copy from the region and keeps the region, so a purge leaves STORED, not DROPPED.

**Policy** (`--release-to-volatile`, strategy `volatile`). The watermark and the block value decide exactly as in KVThrift. Only the last step changes: a *store* column is made purgeable and its SSD copy written from the region; a *drop* column is made purgeable with no copy. If macOS purges it, the outcome is KVThrift's (SSD read / recompute); if the conversation returns first, it is one memcpy back. Purgeable KV counts as free memory for the watermark (`avail = free + inactive + our purgeable KV`), because `free + inactive` does not include purgeable pages (measured: marking 1 GiB volatile left it unchanged).

**Why it does not help** (8B relief, seed 1; `results/excluded/relief/volatile_release/`). It was worse than KVThrift: swap while the app was open 1,306 vs 889 MiB, 71 vs 38 slow touches in the other app, recovery 23.9 vs 13.6 s. It did halve the KV read back from the SSD (5.1 vs 9.8 GiB). Two measurements explain it:
1. macOS purges our KV before it swaps (purgeable memory in RAM was ~0 MiB at every sample that swapped), but only once free memory is nearly gone (median 143 MiB free at those samples), and its page-out then also compresses and swaps other memory. Purgeable KV is still occupied memory, so counting it as free shrinks the real free-memory cushion by the amount held: free memory was below 300 MiB in 43% of samples vs 21% for KVThrift, and 71 vs 39 GiB of pages were compressed.
2. Taking KV back from memory does not shorten chat turns, because KVThrift's SSD read is overlapped with prefill: the median stall was 2 ms (0.15 s over the whole run), so TTFT is set by prefilling the new tokens.

Free memory protects other apps better than purgeable memory, which is why KVThrift releases early. Releasing early is cheap: re-releasing KV whose SSD copy already exists writes nothing (9.7 of 15.5 GiB released in seed 1), and the read-back hides behind prefill.

**Removed: idle marking near the line.** The first Volatile design marked KV of idle conversations purgeable whenever the margin was within 1 GiB of the line, with no SSD copy, and the watermark still counted it as used. In the 8B relief run (seed 1) it was worse than KVThrift on swap, time below the line and TTFT: macOS purged 121 of 173 columns that KVThrift would have stored, and they were recomputed.

**Measured** (1B, `tests/test_engine.py` check 10): parking 22 MiB lowered `phys_footprint` by 68 MiB (the KV plus freed MLX buffers); taking it back took 4.9 ms with identical output; purged columns came back from the SSD bit-identical, or by recompute with 12/12 greedy tokens equal. 8B relief results: `experiments.md`.

## 4. Why this engine, not vllm-metal, for dynamic memory

vllm-metal allocates a fixed paged KV pool at startup; offloading to the SSD goes through vLLM's CPU tier, a second pre-allocated pool that on unified memory duplicates KV in the same DRAM. Releasing memory therefore means emptying parts of a pool that still exists, and the host tier adds swap (KVThrift on vllm-metal with a 0.75 GiB host pool swapped 0.5–0.8 GiB more than stock during the app hold, three seeds; the two arms differ in policy as well).

This engine allocates KV per conversation, as it grows, and frees a released cell's MLX buffer (after `mx.clear_cache()`), so memory use follows the conversations. SSD copies are written directly, with no host tier. Volatile costs one memcpy each way (MLX arrays cannot live in purgeable memory); the 1B check shows it is milliseconds per column.
