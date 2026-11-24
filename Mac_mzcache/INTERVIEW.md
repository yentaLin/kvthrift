# KVThrift interview prep

Part 1 covers how to present the project and likely questions. Part 2 describes the system itself.
Every number is tagged with its source. "8B measurement" comes from the midterm report. "1B prototype" comes from the experiments in `Mac_mzcache/` (Llama-3.2-1B-4bit, 16 GB M1, machine already under memory pressure during the runs). Do not mix the two in one sentence.

---

# Part 1: Presenting the project

## 1. One sentence

KVThrift is a KV cache manager for local LLMs on Apple Silicon: when the system is under memory pressure, it decides for each idle conversation which KV to keep in memory, which to write to SSD, and which to drop and recompute later, while limiting SSD writes.

## 2. Thirty-second version

> I'm working on memory management for local LLMs on Macs. On Apple Silicon, the CPU, the GPU and every app share one pool of memory, and the KV cache of idle conversations keeps occupying it. We measured that the cost falls on other apps rather than on the LLM, and that restoring KV from SSD is 10 to 60 times faster than recomputing it. So we built a prototype on MLX, based on mzCache, that decides under memory pressure which KV to keep, which to write to SSD, and which to drop.

## 3. Two-minute version

> This semester I'm working on a systems project about running LLMs locally on Macs. On Apple Silicon, the CPU, the GPU, and every other app share the same memory. An 8B model's KV cache is 128 KB per token, so one 4K-token conversation is half a gigabyte, and it stays in memory even when the conversation is idle.
>
> We started with a measurement study. The interesting finding was that the LLM doesn't pay for this memory. Its own speed barely changed, but a program running next to it had 71 to 88 percent of its memory compressed just from loading the model, and adding KV cache pushed the system into swapping. We also found that restoring KV from SSD is 10 to 60 times faster than recomputing it.
>
> So we built a prototype. We ported mzCache's mechanism to MLX, where KV is offloaded by layer and restored while prefill is running. On top we added a decision layer that gives every block a value: the chance the conversation comes back, times the time saved by restoring instead of recomputing, minus the cost of writing. Positive blocks go to SSD, the rest are dropped.
>
> When we evaluated it, the mechanism worked: outputs after restoring are identical to native MLX, and overlapping restore with prefill cut time-to-first-token by 20 to 45 percent. But the policy result was mixed. It wrote only 23 percent as much as writing everything, yet resume latency doubled, with occasional one-second spikes.
>
> To understand why, I compared against an oracle that knows which conversations return. The oracle got low writes and low latency, so the formula was fine and the problem was prediction. Statistical features like turn count barely helped. What did help was letting the application tell the engine when a conversation is over, plus storing KV in 8-bit. Together that brought writes down to 15 percent of writing everything, at the same latency.
>
> This is on a 1B model with simulated pressure, so the next step is the 8B model under real memory pressure.

## 4. Story skeleton (fall back on this order)

1. **Problem**: unified memory; 128 KiB per token; 0.5 GiB for a 4K conversation; it stays resident while idle.
2. **Measurement**: other apps pay the cost; restore is 10 to 60 times faster than recompute; lossless compression does not help.
3. **System**: mzCache's mechanism ported to MLX, plus our decision layer.
4. **Evaluation**: the mechanism is correct and overlap helps; the decision layer saves writes but hurts latency.
5. **Diagnosis and fix**: the oracle shows the problem is prediction; features help little; end-of-conversation hints and 8-bit storage do help.
6. **Status**: 1B model, simulated pressure; next is 8B under real pressure.

## 5. Numbers you can quote

| Claim | Number | Source |
|---|---|---|
| KV size | 128 KiB per token; 0.5 GiB for 4K tokens; model about 4.5 GiB | 8B measurement |
| Cost is externalized | Model load compressed 71–88% of a 2 GiB test program; its p99 latency rose 5–10×; LLM prefill 16.1 vs 16.2 s | 8B measurement, one run per setting |
| Restore vs recompute | 10× (128 tokens), 52× (2,048 tokens, 0.17 vs 8.8 s), 60× (4,096 tokens) | 8B measurement |
| Lossless compression | Saves at most 7.3% | 8B measurement |
| Restore vs recompute in the prototype | 4,096 tokens: 138 ms vs 5,315 ms (38×) | 1B prototype, 5 repetitions |
| Overlap | TTFT 20–45% lower (KV only); about 40% lower (with weights) | 1B prototype, 5 repetitions |
| Weight unloading | 16 layers free 546 MiB; identical output after reload; zero writes | 1B prototype |
| Decision layer | 23% of the writes of write-everything; mean TTFT 158 vs 76 ms; worst case 1.09 s | 1B prototype, 53 returns |
| Oracle | 29% of the writes, 84 ms | same |
| Statistical features | AUC 0.61 (0.5 is idle time alone) | WildChat, 172,418 replies |
| 8-bit quality | Perplexity 6.504 → 6.507; top-1 agreement 99.3% | 1B prototype, 40 samples |
| End hints + 8-bit | 15% of the writes of write-everything; TTFT 72 vs 76 ms | 1B prototype, perfect hints |

The midterm introduction says "17× to 73×" and the figure says "10–60×"; they come from different runs. Use 10–60× consistently.

## 6. Limitations to raise yourself

- All policy comparisons use the 1B model, and pressure is an injected signal.
- End-of-conversation hints are perfect in the experiment; a real application provides only some of them.
- We have not measured how much other apps benefit. That is the central claim of the motivation and it is still unverified.
- Model weights cause most of the memory harm. The prototype can unload weights, but this has not been evaluated under real pressure.

## 7. Things not to say

- "Faster than mzCache" or "reduces swap by X": there is no such data.
- "Recompute gives the same result": the greedy tokens matched; the values are not bit-identical.
- Presenting the oracle's numbers as the system's results.

---

## 8. Q&A: motivation and positioning

**Why not let the OS swap?**
The OS cannot tell which pages belong to conversations that will never be used again, so it compresses or swaps out other apps' memory. KV is also nearly incompressible. The engine knows which KV is useless and can drop it without writing anything.

**Why not write everything to SSD?**
It wears the SSD, and many conversations never return. In WildChat, 34.9% of turns are the last turn of their conversation.

**How is this different from mzCache?**
mzCache answers "how to restore fast". We build on it to answer "whether to save, and whose". mzCache handles one conversation, frees a fixed share per callback, never recomputes, and ignores write volume.

**Why Apple Silicon?**
Unified memory makes the CPU, the GPU and other apps compete for the same pool, so the problem is most visible there. Local inference on Macs is also already practical.

**What is the biggest weakness?**
Two things. First, weights are the main source of harm, so managing only KV has a ceiling. Second, returns cannot be predicted accurately, so saving writes costs latency on some returns.

## 9. Q&A: method

**What is the block value formula?**
`V = p × (c − r) − W`. p is the return probability, c the recompute time, r the restore time, W the write cost. If V > 0 the block is written to SSD, otherwise it is dropped.

**How is the return probability estimated?**
We log gaps between a reply and the next user message. The survival function S(x) is the fraction of gaps longer than x. For a conversation idle for a seconds, the chance of returning within the next 30 minutes is `(S(a) − S(a+H)) / S(a)`, multiplied by the chance that the conversation has not ended. A shared block is needed if any conversation that contains it returns, so `p = 1 − ∏(1 − p_c)`.

**How is "probability the conversation has ended" computed?**
The midterm does not define it. The prototype uses a Bayes posterior: `π0 / (π0 + (1 − π0) × S(a))`, where π0 is the fraction of turns that are the last of their conversation. This is an implementation choice.

**Why does recompute cost depend on position?**
Each token in a block attends to every token before it, so the cost is roughly `αB + βB²(k + ½)`. On the 1B model the effect is weak: recompute time is almost proportional to token count (8.5× from 512 to 4,096 tokens). The 8B model and longer contexts are not measured yet.

**Why does the write cost need λ?**
The write itself takes only tens of milliseconds. With time alone, V is almost always positive and everything gets written. λ is an exchange rate: how many seconds of expected latency one GiB of writes must buy back. It rises as the daily write budget runs down. It is set by hand; the prototype default is 4 seconds.

**In what order are blocks released?**
The expected loss of releasing a block is `min(p·r + W, p·c)`. Blocks are released in increasing order of loss per byte. The minimum picks "store" exactly when V > 0. A block that already has an SSD copy has the smallest loss and goes first.

**When and how much is released?**
The engine polls the OS for the pressure level and the compression and swap rates, and combines them into a score. A persistently high score cuts the budget for idle KV; after it falls the budget grows back slowly; between the two thresholds nothing happens. It does not rely on system notifications, which were unreliable in our experiments.

## 10. Q&A: evaluation and results

**What is the oracle, and why compare against something impossible?**
It knows in advance who returns, so it is an unreachable upper bound. It differs from our policy only in where the probability comes from, so it tells us whether the gap is due to prediction or to the formula.

**Why not simply write everything in 8-bit?**
That is a strong, simple baseline: half the writes, same latency, no prediction needed (1B experiment: 880 MiB, 71 ms). Our method needs end-of-conversation hints to beat it. Without hints, the simple approach may be enough.

**Where do end-of-conversation hints come from?**
The application knows when a window is closed or an agent task has finished. The engine needs an interface for it; the prototype has `close_context`.

**Why did statistical features not help?**
Turn count carries some signal (at one minute idle, first-turn conversations return 36% of the time, turns 5 to 8 return 63%), but overall separation is weak. Whether a user asks one more question depends on what they need at that moment, which the system cannot see.

**What happened with delayed re-writing and the recompute cap?**
Delayed re-writing had no effect: at the second pressure episode the policy chose to drop again, so the rule never triggered. The recompute cap lowered the worst latency from 1.09 s to 0.39 s, but writes went back up to 73% of write-everything.

**How reliable are the results?**
1B model, 8 conversations, 3 seeds, 53 returns, injected pressure. Enough to show the mechanism and the trend, not enough for a performance claim.

## 11. Q&A: implementation details

**How is KV organized?**
The smallest unit is a cell: the K and V of one layer for up to 256 consecutive tokens. The same token range across all layers is a column. Each cell has its own state and a flag for whether a valid SSD copy exists.

**How do you know memory is really returned to the system?**
An MLX slice is a view that still points at the original buffer. Before a single cell can be released, every cell must be copied into its own allocation, the large array dropped, and the MLX cache cleared. Verified: releasing 22 MiB of KV lowered MLX's allocated memory by 24 MiB.

**Why is an active conversation kept as one contiguous array?**
mzCache has its own GPU kernel that reads scattered chunks through a table. MLX attention needs one contiguous array, and re-joining the cells for every token would copy the whole KV at each step. So an active conversation stays joined, and a layer is split only when something in it must be released.

**How does restore overlap with prefill?**
Each layer has a counter of cells still to restore. Read jobs are queued to background threads from the first layer to the last. The main thread waits for layer i's counter to reach zero before computing layer i, while the background threads are already reading later layers. That is also why rear layers are released first: front layers stay resident so prefill can start immediately.

**What is the threading model?**
Background threads only read files and decompress, producing numpy arrays. Conversion to MLX arrays happens on the main thread only. macOS has no CPU affinity, so QoS classes separate restore work from cleanup work.

**What is the file format?**
One file per column with a fixed position for each layer, written with `pwrite`, so a subset of layers can be written. Files are opened with `F_NOCACHE` to bypass the page cache.

**How does prefix sharing work?**
A column's key is a chained hash of all tokens up to the end of that column. Conversations with the same beginning produce the same keys, so they reference the same column, which keeps a reference count.

**How is a dropped part rebuilt?**
On return, the dropped ranges are found and fed through the model again from front to back, with the cache holding only the KV that precedes each range. KV depends only on earlier tokens, so filling front to back is sufficient.

**How are weights unloaded?**
The safetensors header gives the byte range of every tensor. Unloading replaces a layer's parameters with placeholder arrays. Reloading reads the ranges back from the original file on a background thread. No separate dump is needed, so unloading writes nothing.

**How does the 8-bit format work?**
Each channel stores its minimum and maximum, and values map to 0–255. The result is 51% of the FP16 size. It matches mzCache's 8-bit variant. There is no 4-bit variant, and the compressed memory is not locked.

**How is correctness tested?**
The same multi-turn conversation runs through unmodified mlx_lm as a reference, and generated tokens are compared. Nine end-to-end tests: no release, store and restore, partial release, drop and recompute, shared prefix, 8-bit, weights, decision layer, and save and reload of the index.

**What is not done?**
Concurrent requests; falling back to recompute when a read fails; locking compressed memory; proactive backup and proactive restore; integration with vllm-metal; evaluation under real pressure.

---

# Part 2: The system

## 12. What it is

`Mac_mzcache/` is a port of the mzCache architecture to macOS and MLX, plus the KVThrift decision layer. It is a research prototype: a single process, one request at a time, with models loaded through mlx_lm.

## 13. Architecture

```
request ──► engine.py ──► restore + prefill (core.py) ──► decode ──► register new columns
               │                                                          │
               │                                           safe point: no request running
               ▼                                                          ▼
       state table kv_state.py  ◄────────  decision layer thrift/  ◄──  OS pressure signal
               │
               ├─ memory: FP16 (RAW) or 8-bit (COMPRESSED)
               └─ SSD: one file per column (STORED); or not kept (DROPPED)
```

| Layer | File | Role |
|---|---|---|
| Engine | `mzmac/engine.py` | Loads the model, manages conversations, provides the safe point |
| Core | `mzmac/core.py` | Release ladder, restore overlapped with prefill, recompute of dropped ranges |
| State table | `mzmac/kv_state.py` | Per-cell state and transitions, file I/O, prefix sharing |
| Compression | `mzmac/kernels.py` | 8-bit quantization |
| Weights | `mzmac/weights.py` | Unloading and reloading weight layers |
| Profile | `mzmac/profile.py` | Measures recompute, read, write and decompression speed |
| Decision layer | `mzmac/thrift/` | Pressure monitor, return probability, block value, write budget, policies |

## 14. The four states

| State | Location | Cost on return | Writes |
|---|---|---|---|
| RAW | Memory, FP16 | None | None |
| COMPRESSED | Memory, 8-bit | Decompression (lossy) | None |
| STORED | SSD (FP16 or 8-bit) | File read, overlapped with prefill | Yes; zero if a copy already exists |
| DROPPED | Not kept | Recompute | None |

The first three come from mzCache. DROPPED is new.

## 15. Life of a request

1. Existing conversation: log the idle gap into the survival model. New conversation: match the shared prefix.
2. Count the cells each layer must restore, and queue read and decompression jobs from the first layer to the last.
3. Prefill layer by layer, waiting for each layer's restore before computing it. Dropped ranges are recomputed first, front to back.
4. Decode.
5. At the end of the turn, register the new KV as columns (metadata only).
6. Safe point: sample pressure and, if needed, release blocks in order of loss.

## 16. Differences from mzCache

| | mzCache | This prototype |
|---|---|---|
| Platform | Android, llama.cpp, OpenCL | macOS, MLX |
| Conversations | One | Several, with shared prefixes |
| Amount released | Fixed 15 or 25 percentage points per callback | Adjusted to pressure |
| What is released | Fixed order | Ranked by return probability and cost |
| Drop and recompute | No | Yes |
| Write control | None | Write budget and admission |
| SSD files after restore | Deleted | Kept, so the next release writes nothing |
| Weights | Dumped to per-layer files first | Read back directly from the checkpoint |
| Active KV | Chunks are the live buffers | Joined array, split only when releasing |

## 17. Policies

| Policy | Description |
|---|---|
| `ThriftPolicy` | Budget control plus block value; switches for ordering, admission and storage format |
| `PricePolicy` | Puts the cost of holding memory into the same comparison; weight layers included |
| `MzFixedStepPolicy` | mzCache-style baseline: fixed share, write everything |

Main switches of `ThriftPolicy`: `victim_order` (value or recency), `admission` (by value, always, never), `store_fmt` (FP16 or 8-bit), `max_recompute_s` (recompute cap).

## 18. Running it

From `Mac_mzcache/`, with the kv-profiling virtual environment:

```bash
../kv-profiling/.venv/bin/python -m tests.test_engine
```

```bash
../kv-profiling/.venv/bin/python examples/mz_chat.py --q8 --weights
```

`mz_chat` is interactive: `/out 0.5` releases down to a resident ratio of 0.5, `/table` prints the state table, `/mem` shows memory counters. Try it once before the interview.

Experiment scripts are in `experiments/`, results in `results/*.csv`, figures in `results/figs/`.

## 19. Results at a glance (1B prototype)

**Mechanism**

| Tokens in the conversation | Resident | Restored from SSD | Restored, no overlap | Recomputed |
|---|---|---|---|---|
| 512 | 71 ms | 65 | 81 | 628 |
| 1,024 | 76 | 71 | 91 | 1,271 |
| 2,048 | 78 | 80 | 147 | 2,463 |
| 4,096 | 85 | 138 | 199 | 5,315 |

**Policies (same bytes released, 53 returns)**

| Policy | Total writes | Mean TTFT | Worst TTFT |
|---|---|---|---|
| Write everything | 1,732 MiB | 76 ms | 122 ms |
| Write everything, 8-bit | 880 MiB | 71 ms | 100 ms |
| KVThrift | 400 MiB | 158 ms | 1,090 ms |
| KVThrift + end hints, 8-bit | 267 MiB | 72 ms | 111 ms |
| Discard everything | 0 | 449 ms | 1,081 ms |
| Oracle | 501 MiB | 84 ms | 121 ms |

## 20. Known limitations

- Verified only on Llama-3.2-1B; the 8B model has not been run.
- The pressure signal is injected; the benefit to other apps has not been measured.
- Release is verified through MLX's allocated memory, not the process's physical footprint.
- One request at a time; not integrated with vllm-metal.
- Neither recompute nor 8-bit is bit-identical; 8-bit quality was tested in one setting only.
- Parameters such as λ and the pressure thresholds are not calibrated.

## 21. Next steps

1. Rerun the mechanism and policy experiments on the 8B model.
2. Measure under real memory pressure with a victim program.
3. Test how much of the benefit remains when end hints are incomplete.
4. Under mild pressure, take reversible actions first and drop only if pressure persists.
5. Integrate with vllm-metal's paged blocks to remove the copy between joined and split forms.
