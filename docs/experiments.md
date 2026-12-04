# Experiments

All runs: Apple M1 Pro, 16 GB unified memory, macOS 26, 16 KiB pages; MLX 0.32.4. Final numbers use Llama-3.1-8B-Instruct-4bit (FP16 KV, 128 KiB/token); 1B models are for debugging only. Every run writes `results/runs/<area>/<UTC time>_<name>/` with `meta.json` and raw CSVs; figures and tables are derived from them into `results/reports/` (`scripts/figures.sh`). Run anything with `scripts/run.sh <experiment> [KEY=VALUE ...]` (`scripts/run.sh list`).

**Safety rules.** KV-writing scripts cap SSD writes (`--max-write-gb`, default 5) and delete temporary KV. Pressure runs stop at 2 GiB of swap written, at critical pressure, or when the sampler goes silent. Runs that start with more than 1 GiB of swap are marked invalid, except in the warm-start condition below. MLX runs only on its own main thread; samplers, the other app and clients are separate processes. Long runs start on AC power, after a reboot (cold start) or right after the previous run (warm start).

## 1. Cost measurements (`benchmarks/measurement/`, `run.sh measure`)

The costs the policy builds on, measured on a contiguous `mlx_lm` KV cache. Timing in `harness/measure.py`, validity rules in `harness/validity.py` (a row is valid only if no swap-in and normal pressure fall inside its timed window, unless pressure is the variable).

| Question | Script | Result |
|---|---|---|
| Restore from the SSD vs recompute (H2) | `recompute_vs_restore.py` | Restore 16.7× / 47× / 73× faster at N = 256 / 1024 / 2048 (cold restore 123–222 ms vs 2.1–16.2 s); recompute ≈ 7.9 ms/token, nearly constant in N |
| Partial restore | same, `--partial-fracs` | time linear in the fraction read back |
| The same under controlled pressure | `recompute_vs_restore_pressure.py`, `pressure_report.py` | at N = 2048 with 3–4.5 GiB held by another process: cold restore 213–231 ms, recompute 16.8 s, both nearly unchanged from idle |
| Peak memory | same | recompute needs 0.6–0.74 GiB more temporary memory than restore at N = 2048 (all-position logits) |
| Does the LLM push another app into compression (H1) | `victim_slowdown.py` | a victim slowed down (p50 8.2×) at normal pressure with no swap-out: pressure level and swap-out alone miss harm |
| Does MLX's freed memory return to macOS (F2) | `mlx_memory.py` | yes, `mx.clear_cache()` lowers the footprint within 18–49 ms |
| macOS pressure notifications (F3) | `pressure_events.py` | notifications never arrived; polling `kern.memorystatus_vm_pressure_level` caught every transition |
| How well KV pages compress (F4) | `kv_compress.py` | per 16 KiB page: LZ4 0.1%, LZFSE 6.0%, ZLIB 7.3% saved; q8 halves file size |
| End-to-end on vllm-metal | `vllm_offload_load.py`, `vllm_offload_ttft.py` | WildChat replay with vLLM's offloading on/off |
| Reuse skew, write admission (H3, offline) | `wildchat_reuse.py` | WildChat timestamps are reply-completion times, not arrivals: usable for gap distributions, not as an arrival trace |

Also seen: speed drifts within one boot (recompute 9.54 → 7.98 s at N = 1024), so comparisons interleave conditions. Reports: `report.py` (per run), `paper.py` (figures).

Not done: N above 2048 on 8B, a raw `pread` baseline, a second final model (Qwen2.5-7B), and paged-layout restore (`paged_restore.py` exists, not run formally).

## 2. Pressure-signal study (`benchmarks/pressure/`, `run.sh signal`)

Which system signal predicts that another program is about to slow down? A victim process touches its memory and times every access; a slowdown is a second with access latency above a threshold. Controlled pressure comes from memory-holding processes started on a timetable (ramp, saw, step, burst; `pressure.py`, `hog.py`); a sampler records raw counters every 0.25 s (`sampler.py`). Candidate scores were frozen before a confirmation round (`freeze.py`, `frozen/candidates.json`).

| Signal | Warned ≥ 2 s before a slowdown |
|---|---|
| `avail = free + inactive` | 9 of 28 |
| hand-weighted pressure score (old controller) | 2 of 28 |
| macOS pressure level | 0 of 28 |
| any signal, sudden spikes | 0 of 14 |

Outcome: the watermark uses `avail`; no signal is relied on to anticipate spikes, so the watermark keeps a reserve instead.

## 3. Watermark rounds (`run_real.py`, `llm_load.py`)

Our engine serves WildChat conversations (six at a time, think times from WildChat gaps × 0.1, clipped to 2–60 s) while another app (`app_load.py`) grows to 3 GiB and stays open.

- **Watermark vs no release:** swap −64% to −85%, time below the line about halved, the other app's slow accesses during recovery 1681 / 686 → 348 / 296; chat TTFT −1% to +6%.
- **Watermark vs mzCache-style:** time below the line 49.5 → 18.0 s and 37.3 → 16.5 s; swap 2050 → 1277 and 2057 → 318 MiB.
- **KVThrift scoring vs store all:** 5–8% fewer SSD writes; store all reached the 5 GB write cap at 481–496 s, KVThrift lasted to 545–553 s.
- **Extensions** (TTX, dynamic reserve, tiers + weight unload, protection, length-dependent T): no measurable gain; under steady serving there is no idle time to unload weights, and 5 s protection did not stop repeated release (3–4 GB read back within 30 s).

## 4. Main experiment: pressure relief (`run.sh relief`)

Six WildChat conversations; at 180 s another app grows to 2 GiB at 50 MiB/s, holds 60 s and closes; two long (~4.1k-token) L-Eval conversations built at 100 s return 5 s after it closes. 8B. Final results (warm start, below): seeds 1-3 for the main arms, 1-2 for Drop All, mzCache Full and vLLM-Metal.

**Two start conditions (2026-12-03).** *Cold*: after a reboot, swap 0 (`results/runs/relief/`). *Warm*: back to back without a reboot, valid only with 1.0–2.5 GiB of swap in use at start, as on a Mac that has been in use (`results/runs/relief_warm/`, `CONFIG=scripts/configs/relief_warm.env`). The start state changes the results, so the two are reported separately: in the warm runs macOS had already swapped out idle memory, and swap while the app was open was 3–7× lower than in the cold runs. Seven runs made back to back on 2026-12-03 were first marked invalid by the cold rule (start swap > 1 GiB); they were re-checked under the warm rule and moved to `relief_warm/` (`meta.json` `revalidated` keeps the original verdict).

Final comparison, warm start (one M1 Pro, 2026-12-03; mean over seeds, range in `dev_notes/current_results.md`; figures in `results/paper_figures/`). "Stopped" = reached the 2 GiB swap stop after the app launched; a stopped run is a valid result.

| | KVThrift | Store All | Value Admission | Value Order | Drop All | mzCache Trigger | mzCache Full | Fixed KV Cap | No Release | vLLM-Metal |
|---|---|---|---|---|---|---|---|---|---|---|
| Seeds (stopped) | 3 (0) | 3 (0) | 3 (0) | 3 (1) | 2 (0) | 3 (1) | 2 (1) | 2 (1) | 3 (3) | 2 (2) |
| Swap, first 60 s of the app (GiB) | 0.16 | 0.06 | 0.49 | 0.71 | 0.36 | 1.35 | 1.11 | – | 1.76 | 1.45 |
| Swap while the app is open (MiB) | 518 | 65 | 786 | 730 | 422 | 1449 | 1441 | 1437 | 2141 | 2105 |
| Long-return TTFT, slower of 2 (s) | 1.65 | 1.90 | 1.87 | 1.77 | 20.0 | 1.56 | 1.63 | 2.23 | stopped | stopped |
| Goodput, app open (turns/min) | 11.7 | 12.3 | 11.9 | 11.7 | 9.2 | 11.2 | 11.6 | 9.8 | 10.1 | 12.6 |
| KV written to SSD (GiB) | 4.25 | 4.65 | 4.70 | 4.24 | 0 | 2.84 | 2.13 | 2.69 | 0 | 0 |

- **When:** releasing at the watermark kept swap low with no run stopped; waiting for the macOS pressure level (mzCache), a fixed 2 GiB KV cap, or never releasing let macOS swap 1.1-1.8 GiB in the first minute, and 8 of those 12 runs were stopped.
- **Store vs drop:** reading released KV back makes a returning conversation 10-13x faster than recomputing it (1.6-1.9 s vs 20 s); about half of the released KV is needed again (`figA2a_released_share`).
- **Order and admission:** value order (lowest expected loss per byte) returned about as fast as LRU, and V > 0 for almost every column, so admission stores nearly everything. The 10 GB write cap also prices writes (4.1-8.8 s/GiB, store when p > 7-14%). The cost profile (recompute ~2 s vs read back 24 ms per 32 MiB column) is from a teammate's Mac and overestimates recompute here by about 1.8x. On seeds 1-3 KVThrift and Store All are not clearly different (KVThrift faster and fewer writes on average, not in seed 3; Store All swapped less in all three seeds).
- **2 GB write budget** (seeds 1-2): no consistent advantage. In each run one long conversation was recomputed fully or mostly (17-20 s); Store All read the other back in both seeds, KVThrift in one. Recomputed tokens 11.1k (KVThrift) vs 11.7k. The share of chat turns served from the SSD (79% / 62% vs 75% / 25%) is not shown to come from selective writing: in seed 2 KVThrift had spent almost its whole budget before the app opened.
- **Conservative signal** (file-backed inactive pages only): swap not reliably lower (1213 / 122 MiB), and it wrote more KV (6.9 vs 4.7 GiB).

The earlier two-seed comparison on a teammate's Mac (cold start, 5 GB write cap, older names: "Ours (Watermark + KVThrift)", "store all", "mzCache-style") is in git history; its findings agree on store vs drop and on when to release.

**Restore sweep** (`restore_sweep.py`): read-back time barely grows with size (1 GiB adds 0.15 s over all-resident; stall 1–4 ms); recompute is ~8.5 ms/token (4,096 tokens: 35.8 s).

**Harm to other programs** (post-hoc): the other app's accesses almost never exceed 1 ms under any strategy; the idle victim's slow accesses vary by thousands between seeds of the same strategy. Every strategy left ~1 GiB of the victim's cold data compressed. We reduce swap and time below the line; measured latency harm is small and does not separate strategies with two seeds.

## 5. Agentic workload (`--workload swe-agent`)

Four SWE-agent trajectories (8–12 steps, 2–6k tokens each) replayed as concurrent agents; tool times are modelled per command type (the data has no timestamps). 2 GiB app, swap stop 8 GiB.

| | Makespan s1 / s2 | Read back | SSD written | Swap |
|---|---|---|---|---|
| Ours | 430.8 / 435.9 s | 6.5 / 8.9 GiB | 1.8 / 2.7 GiB | 2.6 / 2.5 GiB |
| Store all | 408.6 / 412.2 s | 6.8 / 8.5 GiB | 2.4 / 2.9 GiB | 2.3 / 1.4 GiB |
| No release | 402.6 / 406.5 s | 0 | 0 | 2.7 / 2.2 GiB |
| vLLM-Metal | stopped / 548.5 s | – | 0 | – |

Agents reuse their KV every 30–40 s, so releasing it only adds read-back; not releasing was fastest. The benefit of offloading depends on how long KV stays idle. Our single drop came from the return model treating an agent queued for the engine as idle.

## 6. Simulations and engine pilots (`benchmarks/sim/`, `run.sh restore`, `run.sh agent-pilot`)

1B, injected pressure; these validate mechanisms, not end-to-end benefit.

| Script | Result |
|---|---|
| `restore_vs_recompute.py` | restore 10–38× faster than recompute; overlap with prefill cuts TTFT 20–45% |
| `policy_compare.py`, `policy_sim.py` | KVThrift writes ~23% of write-everything at 2.1× its mean return latency; an oracle needs 29% — the gap is return prediction |
| `return_calibration.py`, `return_history.py` | survival model on WildChat gaps: calibration error 0.002; per-conversation reuse history improves calibration but AUC stays 0.58–0.61 |
| `q8_quality.py` | 8-bit KV: perplexity ratio 1.0004, top-1 agreement 99.3% |
| `wildchat_replay.py`, `wildchat_replay_report.py` | WildChat replay: end-of-conversation hints cut writes ~75%; value admission ~4% more |
| `agent_replay.py`, `agent_record.py` | agent trace record and replay (resident / mzCache-style / KVThrift) under scripted pressure |

## 7. Volatile

Engine checks: `tests/test_volatile.py` (model-free: purgeable regions, take back, purge with and without SSD copies, release to Volatile, watermark accounting) and `tests/test_engine.py` check 10 (1B, see `design.md` §3). Two designs were run in the 8B relief experiment (seed 1) and were worse than KVThrift, so neither is in the main comparison: idle KV marked purgeable near the line (`results/excluded/relief/volatile_idle/`, design removed), and released KV kept purgeable (`results/excluded/relief/volatile_release/`, strategy `volatile`). Both folders' `REASON.md` give the numbers; `design.md` §3 the explanation.

## Provenance

The numbers in §1-6 come from runs made before 2026-12-03 (§4-5 on a teammate's Mac). Their raw folders were removed from `results/` on 2026-12-03 and remain in git history (`git show HEAD:<path>` until the removal is committed, then the commit before it). The final comparison in §4 was rerun on one Mac on 2026-12-03 (`results/runs/relief_warm/`, `relief_budget2/`).

The pre-registered designs and run-by-run log of these experiments (in Chinese) are in git history: `prototype/pressure_score/real.md`, `1a_design.md`, `confirm.md`, `METHOD.md` and `docs/D1_*.md` at commit `07610d2`.
