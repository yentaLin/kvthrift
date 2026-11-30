# Mac_mzcache: a macOS / MLX port of the mzCache architecture + the KVThrift policy

> A standalone MLX prototype. Existing measurements support the KV restore, overlap and memory-release mechanisms. The new WildChat replay compares q8 storage, partial end-of-conversation notifications and value-based admission; results are in the next section. End-to-end benefit on a shared machine and whole-device writes still need real-machine validation.
>
> **For the pressure-aware controller and the real-workload experiments on Llama-3.1-8B** (watermark + KVThrift, compared with vLLM-Metal, an mzCache-style policy, store-all and drop-all), see [pressure_score/METHOD.md](pressure_score/METHOD.md) and [pressure_score/real.md](pressure_score/real.md), and the repository [README](../README.md).

## WildChat replay and revised results

The new replay splits training and held-out data by conversation hash, builds within-conversation turn gaps from the assistant-reply timestamps of the same WildChat shard, and computes prefix lengths with the 1B tokenizer. The simulation keeps conversations of at most 4,096 tokens, staggers their start times, and schedules several pressure events. All policies share the same requests, notifications and resident-KV target after each release. It is an offline replay of real turn gaps combined with synthetic concurrency and pressure. Reply gaps include generation time.

Calibration targets whether the next turn is observed within 30 minutes of a decision. A decision point is left out of calibration when no next turn is observed and the data does not cover the full observation window; returns after 30 minutes are still replayed and counted in latency. The last assistant timestamp of the shard approximates the observable data cutoff. End notifications are synthesized 30 s after the last turn in the data and are sampled only when a full follow-up observation window exists. False alarms are sampled once per eligible non-final turn, and the next turn clears any earlier notification. These parameters describe the simulated scenario; they cannot be used to infer notification coverage or accuracy in real applications.

| Policy | KV of conversations notified as ended | Other KV | Order |
|---|---|---|---|
| q8 store-all | no notification | stored as q8 | LRU |
| notification + q8 store-all | released first, may be dropped | stored as q8 | LRU |
| notification + q8 value admission | same | decided by return probability and cost | LRU |
| notification + q8 value admission and ordering | same | decided by return probability and cost | value density |

Conversations without a notification keep the original survival model. Every group keeps existing SSD copies; the priority-release rule for notifications applies only when every conversation referencing a whole shared KV segment has been notified as ended. Both this simulation and the MLX validation entry point use per-conversation KV and do not cover prefixes shared across conversations.

- [New Fig. 2](results/replay/fig2_replay_writes.png), [new Fig. 8](results/replay/fig8_replay_tradeoff.png) and the [results table](results/replay/replay_summary.csv). In the main setting (8 conversations, 48 replays, 616 returns), with 50% notification coverage and no false alarms, q8 store-all writes 896.8 MiB, notification alone 225.0 MiB, notification with LRU plus value admission 215.5 MiB, and value ordering 180.7 MiB. Notification alone saves about 75% of engine writes; with LRU fixed, value admission saves about another 4.2%. In this simulated setting none of the three notification policies produced a return more than 200 ms slower than the paired q8 baseline. Every group reaches the same resident target; per-layer storing and whole-column dropping over-release by different amounts, and the largest difference in resident KV in the main setting is about 8 MiB.
- [New Fig. 9](results/replay/fig9_replay_sensitivity.png) shows the results with more conversations or a tighter memory budget. In the main setting with 50% coverage and a 5% false-alarm rate, all three notification policies have 2 returns more than 200 ms slower. The results table includes the actual release amount, release shortfall, read and write volumes, the shares of history tokens restored or recomputed, and decision-point calibration. SSD restores are counted in cross-layer token equivalents.
- A paper could present the benefits of q8 and of end notifications separately, then estimate the marginal benefit of prediction against a control with the same notifications and ordering. Simulated TTFT uses costs measured on 1B; whole-device writes, real pressure, 8B performance and real notifications still need to be measured.

Run the commands below from the prototype directory. Set `WILDCHAT_PARQUET` and `LLAMA_TOKENIZER_JSON` to the WildChat parquet and to the tokenizer.json of the Llama-3.2-1B-Instruct-4bit checkpoint.

```bash
python -m experiments.exp11_replay --trace "$WILDCHAT_PARQUET" --tokenizer "$LLAMA_TOKENIZER_JSON" --trials 48 --out results/replay-base
```

```bash
python -m experiments.exp11_replay --trace "$WILDCHAT_PARQUET" --tokenizer "$LLAMA_TOKENIZER_JSON" --trials 48 --sessions 32 --coverage .5 1 --false-rate 0 .05 --out results/replay-dense
```

```bash
python -m experiments.exp11_replay --trace "$WILDCHAT_PARQUET" --tokenizer "$LLAMA_TOKENIZER_JSON" --trials 48 --release-fraction .5 --coverage .5 1 --false-rate 0 .05 --out results/replay-deeper
```

```bash
python -m experiments.replay_report --run base results/replay-base --run dense results/replay-dense --run deeper results/replay-deeper --out results/replay
```

To validate the simulator, first run `--backend sim` and `--backend mlx` once each with a small `--trials` and the same parameters. `--first-trial` starts from a given replay seed while keeping the held-out conversations chosen by `--seed`. The MLX backend generates fixed tokens of the trace's lengths, advances events in virtual time, and measures restores, recomputes and TTFT with the real engine. By default it writes at most 5 GiB of KV payload and deletes its temporary KV. Per-request and per-release events can be compared with `python -m experiments.replay_report --validate SIM_DIR MLX_DIR --out RESULTS_DIR`.

The [1B paired validation](results/replay/replay_validation.csv) uses replay 47, which contains both restores and recomputes, and compares q8 store-all with value admission (50% coverage, 5% false alarms). Each group has 12 release events and 19 returns. Every release amount and the cumulative read, write and recompute accounting agree. The mean absolute error of the TTFT difference relative to the q8 baseline is 20 ms; the mean absolute error of absolute TTFT is 237–245 ms. This supports the state and I/O accounting of that replay; absolute latency still needs separate calibration. [Per-event results](results/replay/replay_validation_events.csv)

The write budget is checked before storing each layer, in the actual format; releases of KV that already has a copy are not charged. When both the budget and the recompute cap block a release, the policy keeps that KV and records a release shortfall. This is an engine KV-payload budget; whole-device writes must be measured separately. The E history term stays off by default.

## Running

Use the kv-profiling virtual environment (MLX 0.32.4, mlx-lm 0.32.0), from `Mac_mzcache/`:

```bash
../kv-profiling/.venv/bin/python -m tests.test_policy
```

```bash
../kv-profiling/.venv/bin/python -m tests.test_engine
```

```bash
../kv-profiling/.venv/bin/python examples/demo_multictx.py
```

```bash
../kv-profiling/.venv/bin/python examples/mz_chat.py --q8 --weights
```

```bash
../kv-profiling/.venv/bin/python examples/mz_device_profile.py --model mlx-community/Llama-3.1-8B-Instruct-4bit
```

- `test_policy`: no model needed. `test_engine`: writes about 100 MiB of temporary KV, then deletes it.
- `demo_multictx`: five conversations, a simulated clock and an injected pressure signal, comparing four policies.
- `mz_chat`: interactive; `/out 0.5` releases down to a resident fraction of 0.5, `/table` prints the state table, `/mem` shows memory.
- If the engine finds no device profile at startup, it runs a short one and saves it; run `mz_device_profile` before real experiments.

## File map

| mzCache (C++ / Android) | Here | Contents |
|---|---|---|
| `mzcache_types.h` | `mzmac/types.py` | `KVState`, `ChunkEntry` |
| `mzcache_kv_state.{h,cpp}` | `mzmac/kv_state.py` | **the state table** and every state transition |
| `mzcache_core.{h,cpp}` | `mzmac/core.py` | the swap-out ladder; swap-in overlapped with prefill |
| `kernels/compress.cpp` | `mzmac/kernels.py` | 8-bit quantization (FLEXGEN_8BIT) |
| `mzcache_threadpool.h`, `LayerSync` | `mzmac/threadpool.py` | QoS instead of core affinity |
| `mzcache_profile.*`, `mz_device_profile` | `mzmac/profile.py` | device profile, cost model |
| `mzcache_weight*.cpp` | `mzmac/weights.py` | unloading / reloading weight layers (not validated) |
| llama.cpp hooks, `mz_chat` | `mzmac/engine.py` | model, multiple conversations, safe points |
| (none) | `mzmac/thrift/` | **our methodology** |

## How mzCache's state is represented

The original keeps `KVstate states[chunk]` (Raw / Compressed / Stored) per layer. Here it is `Column.entries[layer].state`, in `kv_state.py`:

- **Column** = a run of ≤ 256 consecutive tokens across all layers (mzCache's chunk index).
- **ChunkEntry** = one cell (layer, column) of the table; K and V share a state.

| State | Meaning | Origin |
|---|---|---|
| `RAW` | FP16 in unified memory | mzCache Raw |
| `COMPRESSED` | 8-bit in main memory (lossy) | mzCache Compressed |
| `STORED` | only on the SSD (FP16 or q8) | mzCache Stored |
| `DROPPED` | not kept; recomputed on return | added by KVThrift |

Transition functions: `compress_chunk`, `store_chunk`, `drop_column`, `read_job` / `decomp_job` + `materialize`. `eng.state_table(ctx_id)` prints the whole table (`*` marks a cell with an SSD copy).

Differences from the original (the reasons are in the header of `kv_state.py`):

1. **Joined and chunk forms**: MLX attention needs one contiguous array per layer, so a conversation in use is kept as an mlx_lm `KVCache`; only when it is released is it cut into separately allocated chunks with `split_layer`. MLX slices are views, so they must be copied with `mx.contiguous` before their memory can be returned on its own (measured).
2. **Columns are immutable, of variable length**: SSD copies never go stale.
3. **The `backup` flag**: the file is kept after a restore, so releasing again needs no write (the original deletes the file).
4. **Multiple conversations and shared prefixes**: columns are keyed by the hash of the whole token prefix, with a `refs` count.

mzCache mechanisms kept in `core.py`: later layers are released first and earlier layers restored first; the prefill thread waits on layer i's `LayerSync` before computing it, so SSD reads overlap GPU compute; `derive_swapout_plan`'s `chunk_bound` and the three-phase `swapout`.

## Where the methodology is added

| Midterm report | File | Contents |
|---|---|---|
| §3.1 cost profile | `mzmac/profile.py` | measures α, β (eq. 6), SSD read / write, q8 speed |
| §3.2 pressure-aware budget | `thrift/pressure.py` | `PressureMonitor` polls the OS itself; `BudgetController` multiplicative decrease, additive recovery, hysteresis |
| §3.3 eqs. 2–3 | `thrift/survival.py` | S(x), p_c; q_c as a Bayesian posterior (not defined in the report; my choice) |
| §3.3 eqs. 1, 4 | `thrift/value.py` | V_k = p_k(c_k − r_k) − W_k |
| RQ3 write budget | `thrift/write_budget.py` | token bucket; the shadow price λ enters W_k |
| integration and baselines | `thrift/policy.py` | `ThriftPolicy`; `MzFixedStepPolicy` (fixed 15 / 25 pp) |
| DROPPED recompute | `core.py` `swapin_prefill` | holes are recomputed front to back, then the new tokens are prefilled |

`ThriftPolicy`'s `budget` / `victim_order` / `admission` parameters correspond to the three ablation groups of §3.4.

## Verified (Llama-3.2-1B-4bit, M1 16 GB, one run each)

The nine checks in `tests/test_engine.py`:

| # | Check | Result |
|---|---|---|
| 1 | no release | output identical to native mlx_lm |
| 2 | write everything to SSD, then restore | MLX active memory down 24.0 MiB (22.2 MiB written); same output; TTFT 72–89 ms |
| 3 | release again, partial ladder | 24 cells with zero writes; first 8 layers RAW, last 8 STORED; same output |
| 4 | drop two columns, then recompute | 282 tokens recomputed; 12/12 greedy tokens identical |
| 5 | shared prefix | a new conversation reuses 512 tokens |
| 6 | q8 compression, then write to SSD | 12 cells COMPRESSED; after restore 12/12 greedy tokens match FP16 (a single example, not a quality evaluation) |
| 7 | unload / reload weight layers | 16 layers, 546 MiB freed; same output; TTFT about 190 ms |
| 8 | ThriftPolicy | after the budget is halved, the longest-idle conversation is released first; 3 columns dropped, 8.6 MiB written |
| 9 | save / load the index | fully backed-up columns return to STORED |

`examples/demo_multictx.py` (5 conversations × 1024 tokens, 154 MiB of KV in total; the pressure is an injected signal, not measured):

| Policy | Resident after the first pressure | First write | Second write | Return TTFT |
|---|---|---|---|---|
| thrift | 38.5 MiB | 58.9 MiB | 85.7 MiB | restores about 70 ms; dropped c0, c1 recomputed in 1.0–1.3 s |
| lru + write-through | 38.5 MiB | 115.9 MiB | 42.5 MiB | all about 70 ms |
| discard-only | 32.5 MiB | 0 | 0 | about 1.27 s for each of four conversations |
| mz-fixed-step | 61.0 MiB | 93.3 MiB | 59.3 MiB | all about 75 ms |

Interpretation: at the first pressure, thrift writes about half of what write-through writes, at the cost of recomputing two conversations that had been idle for 1–8 hours when they return. At the second pressure thrift writes more: the just-recomputed c0 and c1 have no SSD copy, and every conversation has just been used, so all return probabilities are high. This is a single run with synthetic text on a 1B model; it shows that the mechanism works, not a performance conclusion.

## How the methodology evolved (added after the midterm report)

| Change | File | Contents | Status |
|---|---|---|---|
| One formula for three prices | `thrift/price.py` | each block compares "keep: θ × bytes", "write: p·r + W" and "drop: p·c"; the pressure controller now adjusts the memory price θ instead of setting a budget | done |
| Weights in the same formula | `thrift/price.py` | weight layers are treated as blocks: not recomputable, zero write cost, p = probability that any request arrives within H | done |
| Recompute-time cap | `thrift/policy.py` `max_recompute_s` | the recompute time each conversation accumulates from drops may not exceed a cap; beyond it, blocks are written instead | done |
| Deferred rewrite | `thrift/policy.py` `probation` | a just-recomputed column is not written until its conversation returns again | done, but no effect in experiments |
| Restore cost accounts for overlap | `profile.py` `restore_stall_frac` | parameter added, not yet filled with a measured value | partial |
| Fit to real gaps | `experiments/common.py` | survival model fitted to WildChat gaps; not split by category | partial |

### Return prediction with the conversation's own history (reuse and eviction)

The survival function only knows how conversations behave on average. Two new counters record how *this* conversation behaves; they are used in `p_return` in `thrift/survival.py`, off by default, enabled by setting `reuse_k` / `evict_c`:

| Counter | Meaning | Where updated | How used |
|---|---|---|---|
| R (`ctx.reuse`) | times the conversation was used again after its first turn | `core.swapin_prefill` | `π0 = floor + (first − floor) × k / (k + R)` replaces the shared π0 |
| E (`ctx.evict_returns`) | times it came back after some of its KV was released | marked at release in `core.apply`, counted on return in `swapin_prefill` | `p ← (c × p + E) / (c + E)` |

Each column also has its own `reuse` and `evict` counters. R and E play the roles of SARIA's request-reuse count and cross-residency eviction count, but here they adjust a probability rather than gate admission.

`experiments/exp8_history_fit.py` fits the R term on WildChat (no model needed):

- π0 falls with R, then levels off: 0.488 at R = 0, 0.339 at R = 1, about 0.22–0.25 for R ≥ 4. Fitted values: `reuse_k=0.90`, `pi0_first=0.488`, `pi0_floor=0.195`.
- On the other, held-out half of the data, the calibration error grouped by R falls from 0.095 to 0.011 after 1 minute idle and from 0.059 to 0.025 after 5 minutes.
- Discrimination is still limited: AUC 0.58–0.61; the half with the lower release probability loses 33–41% of returners (50% without R).

The E term cannot be validated on WildChat (there are no release events); `evict_c=2` is an unfitted setting. A 1B check shows that after 20 minutes idle, the probability of a conversation with R = 2, E = 2 rises from 0.085 to 0.554, a large change. To see its effect on writes and latency, run `python -m experiments.exp5_probation` (its `value+history` variant).

### Reading other programs' signals (`thrift/background.py`)

`pressure.py` reads system-wide counters: it knows the machine is under pressure, not who pays for it. `BackgroundMonitor` reads other processes directly, without root:

| Signal | Source | Meaning |
|---|---|---|
| per-process footprint, resident size, cumulative page-ins | `proc_pid_rusage` | rising page-ins mean the process is reading its own pages back from the compressor or swap, i.e. it is being slowed down |
| foreground application | `lsappinfo` | the program the user is looking at; its page-ins are harm the user can feel |

Two samples are differenced into rates and combined into a 0–1 score (foreground page-ins weigh more). With `PressureMonitor(background=BackgroundMonitor())` this score is combined with the system score by taking the larger.

Measured: 382 processes are visible on this machine, and one sample takes about 30–37 ms. The score's two thresholds (foreground 200, others 2,000 pages/s) are not calibrated; processes of other users and of the system are not visible, and neither is how much of a process has been compressed. Programs like browsers keep most of their memory in child processes, and the foreground signal currently looks only at the main process.

### Reacting to pressure while idle, and adding the decompression rate to the score

- `MzEngine.idle(duration_s, interval_s)`: calls `maintain()` periodically when there are no requests. Previously pressure was checked only when a request ended, so idle conversations were not released even when system pressure rose. It runs on the caller's thread, because MLX cannot be used from two threads at once.
- `pressure_score` gains a decompression-rate term: when a victim's memory is compressed its page-ins do not increase (page-ins count only disk reads), so the system-wide decompression rate is the only signal of this harm visible from outside. The threshold (8,000 pages/s scores 0.8) was set from one short test and is not calibrated.

A 1B check: with an injected score of 0.8, three idle checks released 84 of 96 MiB without any request; with the real system signal (pressure level 2, score 0.70 at the time), the budget fell from 96 to 30 MiB within 8 s, the process's physical footprint dropped 127 MiB and 66 MiB were written. This was the first release driven by a real signal. While the pressure level stays at 2, the controller cuts every two samples with no feedback, all the way to nearly 0.

### Reacting to pressure: flow first, with feedback, reversible first (`thrift/pressure.py`, `thrift/policy.py`)

The earlier controller cut every two samples while the pressure level stayed at 2, down to nearly 0, even when the pressure was not ours. Three changes:

1. **Flow-based score** (`flow_score`, `pressure_score`): pressure level 2 alone scores only 0.5, below the release threshold; it triggers only together with flow (swap-out, compression and decompression rates). Level 4 still triggers directly.
2. **Feedback and backoff** (`FeedbackController`): after each cut, watch 3 samples. The cut counts as effective only if the relative drop in flow reaches half of the share of our resident memory this release removed (at least 5%); otherwise wait and double the interval. After 3 ineffective cuts in a row, the pressure is judged not ours and cutting stops until the pressure clears or the flow rises to 1.5×.
3. **Reversible first** (`ThriftPolicy.release(reversible_only=True)`): the first phase of each pressure event releases only cells that already have an SSD copy and compresses the rest to 8-bit in place, with no writes or drops; only after a cut is judged effective does it move on to the phase that can write and drop. 8-bit is lossy.

`experiments/exp10_feedback.py` (1B, 3 idle conversations with 96 MiB in total, the injected signal closing the loop, one run each):

![](results/figs/fig10_feedback.png)

| Scenario | Controller | Final resident | Written to SSD | Cell states (compressed / SSD / dropped) |
|---|---|---|---|---|
| tight but stable | old, new | 96 MiB | 0 | no action |
| pressure caused by us | old: fixed cuts | 30.0 MiB | 66.0 MiB | 0 / 132 / 0 |
| pressure caused by us | new: feedback | 29.9 MiB | 42.0 MiB | 96 / 85 / 0 |
| pressure not caused by us | old: fixed cuts | 0 MiB | 96.0 MiB | 0 / 192 / 0 |
| pressure not caused by us | new: feedback | 48.8 MiB | 0 | 192 / 0 / 0, stopped after 3 ineffective cuts |

Return TTFT was 78–89 ms in every case. The signal is injected; "pressure caused by us" assumes flow proportional to our resident memory. The observation window, drop threshold and backoff interval are not yet calibrated against real pressure.

Not implemented: proactive backup, proactive restore, survival curves per workload category.

## Earlier experimental results

The mechanism and pilot results of the prototype are kept below. The single-pressure experiments of the old Figs. 2, 8 and 9 drew the next-turn gap first and then the current idle time from that gap, with complete end labels. For the benefits of each policy, the new replay and the fair q8 comparison take precedence.

All on Llama-3.2-1B-4bit, 16 GB M1. During these runs the machine was already at memory-pressure warning with about 3.8 GB of swap in use, so absolute numbers are conservative and noisy. To reproduce:

```bash
../kv-profiling/.venv/bin/python -m experiments.exp1_restore
```

```bash
../kv-profiling/.venv/bin/python -m experiments.plots
```

The other scripts are `exp2_policies`, `exp3_calibration`, `exp4_price_timeline`, `exp5_probation` and `exp6_q8_quality`; raw data is in `results/*.csv`, figures in `results/figs/`.

### 1. Restore vs recompute, overlapped vs not (5 reps, median)

![](results/figs/fig1a_restore_vs_recompute_1b.png)

| Existing tokens | Resident | SSD restore (overlapped) | SSD restore (not overlapped) | Recompute | Restore + weights (overlapped) | Restore + weights (not overlapped) |
|---|---|---|---|---|---|---|
| 512 | 71 ms | 65 | 81 | 628 | 176 | 291 |
| 1,024 | 76 | 71 | 91 | 1,271 | 197 | 325 |
| 2,048 | 78 | 80 | 147 | 2,463 | 208 | 354 |
| 4,096 | 85 | 138 | 199 | 5,315 | 344 | 553 |

![](results/figs/fig1b_overlap_1b.png)

- Restore is 10–38× faster than recompute; up to 2,048 tokens a restore is nearly as fast as resident KV.
- Overlap cuts TTFT by 20–45% (KV only) and by about 40% (with weights).
- Recompute time is nearly proportional to token count (512 → 4,096 is 8.5×); the superlinear position effect is small on 1B.

### 2. Policies at the same release amount (3 seeds × 5 scenarios, 53 returns)

![](results/figs/fig2_policies.png)

| Policy | Total writes | Mean return TTFT | Worst TTFT |
|---|---|---|---|
| LRU + write everything | 1,732 MiB | 76 ms | 122 ms |
| KVThrift (value) | 400 MiB | 158 ms | 1,090 ms |
| KVThrift + 0.5 s recompute cap | 1,265 MiB | 105 ms | 389 ms |
| drop everything | 0 | 449 ms | 1,081 ms |
| Oracle (knows who returns) | 501 MiB | 84 ms | 121 ms |

- KVThrift writes 23% of write-everything, with 2.1× its mean return latency and worst cases around 1 s.
- The Oracle gets close to write-everything's latency with 29% of its writes, so the gap comes from wrong return predictions.
- The recompute cap holds the worst latency to 0.39 s, but writes go back up to 73% of write-everything.
- When 75% or more of conversations have ended, KVThrift writes nothing and matches write-everything's latency.

### 3. Survival-model calibration (WildChat, no model needed)

![](results/figs/fig3_survival_calibration.png)

- Median gap 98 s, 90% within 1,233 s; 34.9% of turns are the last turn of their conversation.
- After fitting, the weighted mean error between predicted and observed is 0.002, vs 0.034 for the built-in assumed distribution.
- Both halves come from the same dataset: this validates the form of eq. 3 and q_c, not generalization across workloads.

### 4. Budget-based vs price-based (one run, injected pressure)

![](results/figs/fig4_price_timeline.png)

- Budget-based manages KV only: it releases at most 116 MiB, and 522 MiB of weights stay resident.
- Price-based releases down to 0, weights included, once pressure persists; a just-used conversation returns in 346 ms (95 ms budget-based).
- Weights are released before the KV of popular conversations, because unloading weights needs no write. Whether this order is right is not yet validated.

### 5. Deferred rewrite (3 reps)

![](results/figs/fig5_probation.png)

- No difference with or without it: same writes and latency. After fitting to WildChat, the policy chooses to drop again rather than write at the second pressure, so the rule never fires.
- In the same experiment every conversation returns; KVThrift's mean TTFT is about 780–810 ms vs about 80–100 ms for write-everything; writes are 24 vs 122 MiB.

### 6. 8-bit restore quality (40 WildChat samples)

![](results/figs/fig6_q8_quality_1b.png)

- Perplexity 6.504 → 6.507 (ratio 1.0004), top-1 agreement 99.3%, worst sample 96.1%.
- Only 1B, 512-token prefixes and 128 following tokens; downstream tasks not tested.

### 7. Which signals separate returning conversations (WildChat, no model needed)

![](results/figs/fig7_features.png)

- Conversations that stop after the first turn return least: after 1 minute idle, 36% return vs 63% for turns 5–8.
- Overall discrimination is weak: single features have AUC 0.52–0.61, and a lookup model of turn count × reply length reaches 0.61 on held-out data (0.5 is idle time only, 1.0 is the Oracle).
- As a decision: dropping the half with the lower predicted probability loses 30–41% of returners, vs 50% without features.

### 8. Trade-offs with more actions and signals (the same 53 returns as item 2)

![](results/figs/fig8_tradeoff.png)

| Policy | Total writes | Mean return TTFT | Worst TTFT |
|---|---|---|---|
| LRU + write everything | 1,732 MiB | 76 ms | 122 ms |
| LRU + write everything, 8-bit | 880 MiB | 71 ms | 100 ms |
| KVThrift | 400 MiB | 158 ms | 1,090 ms |
| KVThrift, 8-bit | 230 MiB | 138 ms | 1,084 ms |
| KVThrift + application signal | 525 MiB | 81 ms | 119 ms |
| KVThrift + application signal, 8-bit | 267 MiB | 72 ms | 111 ms |
| Oracle | 501 MiB | 84 ms | 121 ms |

- 8-bit writes (`store_fmt="q8"`) roughly halve the writes of any policy with no latency change; they do not remove the 1 s spikes caused by dropping the wrong conversations.
- In this batch of pilot cases with complete end labels, notification plus q8 together come to about 15% of FP16 write-everything, or about 30% of q8 write-everything. Using the same labels to drop ended conversations first and then storing the rest of the KV as q8 reproduces the write accounting of all fifteen configurations. Whether the two approaches have the same latency on a real machine needs direct measurement.
- 8-bit is lossy; its quality has been validated only in the setting of item 6.

### 9. How long pressure events last (existing kv-profiling sampler logs)

- Across 68 runs and 2.8 hours of samples, the pressure level rose to warning or above and fell back 62 times: median duration 6.5 s, 90% within 25.6 s, longest 119 s. Another 31 had not cleared when the run ended.
- These runs are benchmarks that create pressure on purpose, not everyday use; they only show that short pressure events are common, which supports "reversible actions first, drop only if pressure persists"; they are not a real distribution.

### 10. How robust the conclusions are: policy simulation (no model needed)

The real experiments have only 3 seeds per setting. `experiments/sim_policies.py` uses the same decision rules as `thrift/policy.py` with costs measured on 1B (base TTFT 77 ms, +0.31 ms per MiB restored, 1.08 ms per recomputed token) and runs each scenario 2,000 times. This is a model, not a measurement.

**Simulator fidelity**: replaying the random draws of the real experiments, the conversation outcomes are identical in all 120 settings; total writes per policy are within 4–8% of the measurements (19% for KVThrift 8-bit), and mean TTFT within 20 ms.

![](results/figs/fig9_robustness.png)

| Scenario | KVThrift writes | KVThrift clearly slower returns | KVThrift 8-bit | With end signal, 8-bit |
|---|---|---|---|---|
| 1B WildChat | about 41% | 3.6–3.8% | 23%, 1.7–1.9% | 22%, 0% |
| cost model off by about 1.6× | 42% | 5.0% | 24%, 2.5% | 23%, 0% |
| agent-style gaps | 92% | 0.1% | 47%, 0.1% | 47%, 0% |
| bimodal gaps, model matches | 55% | 8.8% | 44%, 0.6% | 31%, 0% |
| bimodal gaps, model fitted to WildChat | 29% | 16.6% | 19%, 13.8% | 31%, 0% |
| 8B, 3,072 tokens (costs partly assumed) | 39% | 4.7%, mean TTFT 902 vs 296 ms | 22%, 2.5% | 22%, 0% |

Writes are relative to "write everything as FP16"; "write everything as 8-bit" is always 50.8% with no slower returns.

- **The biggest source of error is a workload that does not match the model**: when the survival model is fitted to WildChat but the gaps are bimodal, clearly slower returns rise from about 4% to 16.6%.
- **Cost-model error matters little**: a 1.6× error raises the share of slower returns only from about 4% to 5%.
- **Prediction does nothing for agent-style workloads**: nearly every conversation returns, KVThrift writes 92% and so does the Oracle; all savings come from 8-bit.
- **The cost of a wrong guess grows with model and length**: at 8B and 3,072 tokens the share of slower returns is still about 5%, but mean TTFT is 3× write-everything's.
- **End signal plus 8-bit has no slower returns in any scenario**, with 10–47% of writes; but the signal is assumed perfect.
- **KVThrift alone never beat "write everything as 8-bit" on both counts**: it writes less or about the same, but always at the cost of some slower returns.

In addition, `experiments/make_profile.py` takes the median of 5 measurements and fixes it as the shared device profile: on the same machine SSD write speed varied 3.25× between runs and read speed 2.24×, which is why two runs of the same experiment differed earlier (24 vs 56 MiB written).

### Reading the pilot results

- Supported: the mechanism is correct, restoring is far faster than recomputing, overlap works, 8-bit is nearly lossless in this setting, and the survival model is well calibrated within the same distribution.
- Not supported: that KVThrift is better than write-everything across the board. It trades return latency (2× on average, occasional 1 s) for about a quarter of the writes; whether that is worth it depends on how much writes matter.
- The calibration and AUC of about 0.61 with fixed idle times on the same shard describe the originally defined prediction samples. Policy benefits are now evaluated with the new decision points and a paired q8 control.

## Limitations and open work

- Run only on Llama-3.2-1B; 8B and Qwen untested here (the machine was already under memory pressure during these experiments, so 8B load measurements were not trustworthy). Pressure was injected only through `ScriptedMonitor`; the thresholds of `PressureMonitor` and `PriceController` are not calibrated.
- Release amounts were checked with `mx.get_active_memory()`; `phys_footprint` and the victim's improvement were not measured.
- Recompute and q8 are not bit-identical; q8 quality is not evaluated.
- A conversation in use is in joined form, so a layer briefly exists twice during split / join. A shared column has one copy in joined form and one in chunk form; `resident_bytes` counts it once.
- An SSD read failure raises an error; there is no fallback to recompute.
- Until 200 gaps have been collected, the engine's default survival model uses a built-in assumed distribution; experiments use a WildChat fit instead, but WildChat gaps include the generation time of the next turn.
- Prefetch (proactively restoring when the budget recovers) is not implemented. Not connected to vllm-metal.

## Recommendations

1. Eq. 1 allows holes anywhere, not only a suffix: early columns are cheap to recompute, so one can drop the front and keep the back. The abstract's "cut point" is a special case; the report could be revised accordingly.
2. If W_k counts only write time, V_k is almost always positive; admission has an effect only with λ (how many seconds of TTFT each GiB written must buy back).
3. Keeping the copy (`backup`) is the cheapest way to save writes; it is worth a separate ablation.
4. A production system should work on vllm-metal's paged blocks, which avoids the joined / split copies.
