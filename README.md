# KVThrift: Pressure-Aware KV Cache Offloading on Apple Silicon

Code, experiments and figures for the CMU 11-868 LLM Systems final report.

On Apple Silicon the LLM and every other application share one pool of unified memory. Resident KV from
idle conversations competes with those applications: a server that keeps it forces macOS to swap when
another app needs memory, and a server that drops it must recompute it when the conversation returns.
**KVThrift** is a KV-cache manager on our own MLX serving engine that releases idle KV between turns
before macOS swaps, and stores the released KV on the SSD or drops it depending on its expected value.

## Design

| Component | Question | Rule |
|---|---|---|
| Watermark (RQ1) | when and how much to release | at safe points between turns, `M = avail − F − R − N`, where `avail` = free + inactive (`vm_stat`), `F` = 10% of RAM, `R` = 1 GiB reserve, `N` = next turn's memory need. If `M < 0`, release `−M` of idle KV in 192 MiB batches. Running conversations are never released. |
| Value rule (RQ2) | which KV and where | for each 256-token column (32 MiB in FP16 on Llama-3.1-8B), `V = p(c − r) − W`. **Value admission:** store on SSD if `V > 0`, drop otherwise. **Value order:** release the lowest expected loss per byte first, `min(p·r + W, p·c)`; a column that already has an SSD copy has `W = 0` and goes first. |
| Return model | `p` | probability of a next message within `H = 180 s`, from the survival function `S(x) = Pr(G > x)` of 56,612 WildChat think-time gaps (scaled by 0.1) and the end-of-conversation prior `π0 = 0.346`. |
| Costs | `c`, `r`, `W` | `c` (recompute) grows with the column's position; `r` (read back) from size alone. Profile for the first column: `c ≈ 2.0 s`, `r ≈ 24 ms`, write ≈ 12 ms. |
| Write budget (RQ3) | how much to write | token bucket on KV writes to the SSD (OS swap excluded). `W` = write time + price × unbacked GiB; the price is 4 s/GiB with a full bucket and rises inversely with the fraction left. Storing threshold `p > W/(c − r)`: 0.6% with write time alone, 6.9% with a full bucket, 63% with 10% left. |
| Restore | getting KV back | stored columns are read back layer by layer with uncached reads, overlapped with prefill; dropped columns are recomputed. The SSD index survives an engine restart. |

**Why our own engine.** The evaluated vLLM-Metal configuration reserves a fixed paged KV pool at startup
(16,384 tokens, 2 GiB); freed blocks return to the pool and stay reserved when other apps need memory, and
SSD offload uses a second pre-allocated CPU pool in the same unified memory. Our engine allocates KV per
conversation and frees released buffers, returning the memory to macOS (Fig 4 of the report).

Further design notes: [docs/design.md](docs/design.md). Experiment log: [docs/experiments.md](docs/experiments.md).

## Main results

Setup: Apple M1 Pro, 16 GB, on AC power; Llama-3.1-8B-Instruct (4-bit weights, FP16 KV, MLX); six WildChat
conversations replayed by closed-loop clients (think times = WildChat gaps × 0.1, 2–60 s). Another app opens
at 180 s, ramps to 2 GiB at 50 MiB/s, holds for 60 s and closes; two long (~4.1k-token) L-Eval conversations
return after it closes. Warm start (1.0–2.5 GiB of swap in use). A run is *stopped* when macOS writes 2 GiB of
swap after app launch or the engine writes 10 GB of KV. Write budget 10 GB (2 GB in RQ3).

Table 2 of the report (means over seeds; seed counts and stopped runs in Table A1):

| Arm | Swap after app launch (MiB) ↓ | Long-return TTFT (s) ↓ | Goodput, app open (turns/min) ↑ | Chat TTFT p90 (s) ↓ | KV written (GiB) ↓ |
|---|---:|---:|---:|---:|---:|
| **KVThrift** | 518 | 1.65 | 11.7 | **5.35** | 4.25 |
| Store All | **65** | 1.90 | **12.3** | 5.48 | 4.65 |
| mzCache* Trigger | 1449 | **1.56** | 11.2 | 5.37 | 2.84 |
| vLLM-Metal | 2105 | stopped | 12.6 | 5.05 | 0 |
| No Release | 2141 | stopped | 10.1 | 5.53 | 0 |

\* mzCache* is our MLX reproduction of mzCache's pressure-triggered release policy (15% / 25% of all KV in
LRU order at the macOS warning / critical pressure level, stored on SSD); it does not run the original
Android code.

- **RQ1, when to release.** No KVThrift or Store All run was stopped; 6 of the 8 runs of mzCache* Trigger,
  vLLM-Metal and No Release reached the 2 GiB swap stop. In the first 60 s after app launch, both watermark
  arms spent 9% of the time below the reserve and macOS wrote 0.06 (Store All) and 0.16 GiB (KVThrift) of
  swap, versus 0.93 GiB for a fixed 2 GiB KV cap and 1.35 GiB for mzCache* Trigger. The main difference was
  how much KV had been released before and during the app's demand, not the timing of the pressure warning.
- **RQ2, store vs drop.** Reading stored KV back made long returns 10–13× faster than recomputing it
  (1.6–1.9 s vs 20.0 s with Drop All). Value order showed no consistent benefit over LRU. Under the 10 GB
  budget the value rule stored almost every released column (KVThrift dropped at most 0.07 GiB per seed).
- **KVThrift vs Store All.** KVThrift had lower mean long-return TTFT (1.65 vs 1.90 s) and wrote 9% less KV
  (4.25 vs 4.65 GiB), but both differences reversed in seed 3, and Store All swapped less in every seed. Initial
  memory also differed between runs, so these differences are not attributed to the value rule.
- **RQ3, 2 GB write budget (seeds 1–2).** No consistent advantage. KVThrift restored all released KV from SSD
  in 70% of chat turns that needed it (Store All 50%), mostly from seed 2, but swapped more (844 vs 125 MiB);
  at least one long conversation per run was recomputed (17–20 s).
- **Qwen3-4B (more KV than weights, one cold-start seed).** With eight idle 4,096-token conversations (4.5 GiB
  of KV, 2.1× the weights), KVThrift had the lowest swap (0.13 GiB with two returns vs 0.87 GiB for Store All)
  but dropped KV that was later needed: median return TTFT 4.8 / 15.6 s with two / six returns vs about 1 s
  for Store All.
- **Reuse after the engine quits.** A new process that reads the stored KV back answers the follow-up in
  1.79 s, versus 1.34 s with KV still in RAM and 18.98 s with recomputation; generated tokens are identical.

Limitations (Section 6 of the report): one machine and one model in the main comparison, 2–3 seeds per arm,
arms run in a fixed order so initial swap differs between runs, a synthetic co-running app, a cost profile from
another Mac that overestimates `c` by about 1.8×, and a watermark signal (`free + inactive`) that does not catch
every swap.

## Repository layout

```
engine/                MLX serving engine: per-conversation KV, column state table, SSD store,
                       layer-by-layer restore overlapped with prefill, purgeable regions
policy/                watermark, value rule, return model (survival.py), write budget and price, baselines
benchmarks/
  pressure/            main experiment (run_real.py), co-running app, analysis, paper figures and tables
  measurement/         cost measurements: recompute vs restore, MLX memory, pressure events
  sim/                 offline simulations and replays
examples/              interactive chat, multi-conversation demo, device profiling
tests/                 self-tests (model-free, except test_engine.py)
scripts/run.sh         one entry point for every experiment; defaults in scripts/configs/<experiment>.env
scripts/figures.sh     figures and tables from finished runs into results/reports/<UTC>_<set>/
scripts/paper_figures.sh  copies the report's figures into results/paper_figures/
scripts/tile_poster.py cuts the poster PDF into printable tiles
results/
  runs/                raw data, one folder per run (meta.json + CSVs), never edited
                       relief_warm/ (main runs), relief_budget2/ (RQ3), restart/ (engine restart)
  paper_figures/       every figure in the report, named by its figure number (see its README)
  excluded/            runs left out of every report, each with a REASON.md
  profiles/            device cost profiles
docs/                  design.md, experiments.md
tools/                 pressure_events.swift (macOS memory-pressure notifications)
data/                  datasets (git-ignored): WildChat, L-Eval, SWE-agent trajectories
```

## Setup

Apple Silicon Mac on AC power, [uv](https://docs.astral.sh/uv/) and Python 3.12. The vLLM-Metal baseline
(`STRATEGY=vllm`) also needs a `vllm-metal` checkout next to this repository (`../vllm-metal`).

```bash
uv sync
scripts/run.sh preflight     # swap, memory pressure, power, model files
scripts/run.sh test          # model-free self-tests (< 1 min)
```

## Reproducing the report

```bash
# Main warm-start runs (about 9 min each; runs back to back so each starts with swap in use)
CONFIG=scripts/configs/relief_warm.env scripts/run.sh relief STRATEGY=kvthrift SEED=1
CONFIG=scripts/configs/relief_warm.env scripts/run.sh relief-all \
    STRATEGIES="kvthrift storeall lruvalue valueorder dropall fixedcap mzcache none vllm" SEEDS="1 2 3"

# RQ3: 2 GB write budget
CONFIG=scripts/configs/relief_budget2.env scripts/run.sh relief-all STRATEGIES="kvthrift storeall" SEEDS="1 2"

# Reuse after the engine quits
.venv/bin/python -m benchmarks.pressure.restart_restore --convs 2 --tokens 4096

# Tables and figures
.venv/bin/python -m benchmarks.pressure.metrics_table    # Table 2 / Table A1 metrics per arm
.venv/bin/python -m benchmarks.pressure.poster_figures   # Figs 1, 3, 5-7, A1, A2 -> results/reports/<UTC>_poster/
scripts/paper_figures.sh                                 # copy them to results/paper_figures/
```

Arms in the report (`STRATEGY` name → report name; trigger / order / storage):

| `STRATEGY` | Report | Trigger | Order | Storage |
|---|---|---|---|---|
| `kvthrift` | KVThrift | watermark | value | store or drop by `V` |
| `lruvalue` | Value Admission | watermark | LRU | store or drop by `V` |
| `valueorder` | Value Order | watermark | value | store |
| `storeall` | Store All | watermark | LRU | store |
| `dropall` | Drop All | watermark | LRU | drop |
| `fixedcap` | Fixed KV Cap | KV > 2 GiB | LRU | store |
| `mzcache` | mzCache* Trigger | macOS pressure level | LRU | store |
| `none` | No Release | never | – | – |
| `vllm` | vLLM-Metal | never (fixed 2 GiB pool) | – | – |

Other strategies in `scripts/run.sh` (`volatile`, `mzcache_full`, `storeall_cons`, `kvthrift_hist`,
`lruvalue_hist`, `lruvalue_cons`) are exploratory and not part of the main comparison; Volatile (purgeable
memory) is discussed in Section 6 and Table A3. Any `KEY=VALUE` on the command line overrides the config
defaults; `scripts/run.sh list` shows every experiment.
