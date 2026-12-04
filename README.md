# kvthrift

Pressure-aware KV cache offloading for LLM serving on memory-constrained Apple Silicon Macs (CMU LLM Systems, Group 11).

On a Mac the LLM and every other app share one pool of unified memory. When another app needs memory, a server that keeps its KV cache forces macOS to swap, and one that drops it must recompute it when the conversation returns. **KVThrift** gives memory back before macOS has to swap, and gets the KV cache back fast when the pressure is gone:

- **Watermark** decides *how much* and *when*: at safe points it releases the shortfall below `free + inactive − (10% of RAM + 1 GiB + the next turn's need)`, in 192 MiB batches.
- **KVThrift scoring** decides *which* KV and *how*: each 256-token column is written to the SSD if `V = p(c − r) − W > 0` (expected recompute saved minus write cost), dropped otherwise.
- **Restore** reads stored KV back layer by layer, overlapped with prefill.
- **Volatile** (tested, not used): keeping released KV in purgeable memory instead of freeing it. macOS reclaims purgeable memory only when free memory is nearly gone, together with compression and swap, so it protected the other app less than freeing (see `docs/design.md` §3).

Design: [docs/design.md](docs/design.md). Experiments and results: [docs/experiments.md](docs/experiments.md).

## Results at a glance

The figures of the final report are in [`results/paper_figures/`](results/paper_figures/README.md).

Llama-3.1-8B-Instruct (4-bit, MLX) on one Apple M1 Pro with 16 GB, six WildChat conversations at a time;
another app ramps to 2 GiB, holds it for 60 s and closes; two long (~4.1k-token) conversations return after
it closes. Warm start (1.0-2.5 GiB of swap in use when the LLM starts). Mean of seeds; "stopped" = the run
hit the 2 GiB swap safety stop. Arms that name no trigger release at the watermark.

| Arm | Seeds (stopped) | Swap, first 60 s of the app (GiB) | Long-return TTFT, slower of 2 (s) | Goodput, app open (turns/min) | KV written to SSD (GiB) |
|---|---|---|---|---|---|
| **KVThrift** (value order, value admission) | 3 (0) | 0.16 | 1.7 | 11.7 | 4.3 |
| Value Admission (LRU, value admission) | 3 (0) | 0.49 | 1.9 | 11.9 | 4.7 |
| Store All (LRU, always write) | 3 (0) | 0.06 | 1.9 | 12.3 | 4.7 |
| Value Order (value order, always write) | 3 (1) | 0.71 | 1.8 | 11.7 | 4.2 |
| Drop All (LRU, never write) | 2 (0) | 0.36 | 20.0 | 9.2 | 0 |
| mzCache Trigger (macOS warning, LRU, write) | 3 (1) | 1.35 | 1.6 | 11.2 | 2.8 |
| mzCache Full (macOS warning, 8-bit, then write) | 2 (1) | 1.11 | 1.6 | 11.6 | 2.1 |
| No Release | 3 (3) | 1.76 | stopped first | 10.1 | 0 |
| vLLM-Metal | 2 (2) | 1.45 | stopped first | 12.6 | 0 |

- **When to release:** Store All and KVThrift (watermark) kept swap low (0.06 and 0.16 GiB in the first
  minute of the app) and no run was stopped; waiting for
  macOS's pressure warning (mzCache) or never releasing (No Release, vLLM-Metal) let macOS swap 1.35-1.76 GiB
  on average, and 7 of their 10 runs were stopped. One watermark run (Value Order s1) was also stopped:
  `free + inactive` stayed above the line while macOS swapped, which the conservative signal targets.
- **Store vs drop:** a returning conversation is 10-13x faster when its KV is read back from the SSD
  than when it is recomputed (1.6-1.9 s vs 20 s).
- **Which KV first:** value order is about the same as LRU, in return TTFT; value order ranks by expected loss per byte
  (columns with an SSD copy first), and p knows only idle time.
- **Where it goes:** in these runs the value rule stored almost every released column (KVThrift dropped
  at most 0.07 GiB in a seed, Value Admission at most 0.35 GiB), under a 10 GB write cap that
  also prices writes (4.1-8.8 s/GiB: store when p > 7-14%). On the same three seeds KVThrift and Store All are not clearly
  different: KVThrift returned faster and wrote less on average (1.65 vs 1.90 s, 4.3 vs 4.7 GiB) but not in
  seed 3, and Store All swapped less after the app opened in all three seeds.
- **Write budget (2 GB, 2 seeds):** no consistent advantage. KVThrift read released KV back in 79% / 62% of
  the chat turns that needed it (Store All 75% / 25%), but the logs do not show that selective writing caused
  it. At least one long conversation per run was recomputed (17-20 s); Store All read the other one back in
  both seeds, KVThrift in one. KVThrift swapped more (844 vs 125 MiB).
- **Restart:** after an engine restart, reading stored KV back gives a 1.8 s first turn vs 19.0 s to recompute.

The poster (V7) numbers came from a
teammate's Mac and are not mixed with these.

## Layout

Organized like vLLM: library packages, then benchmarks, examples, tests and docs.

```
engine/                MLX serving engine: KV state table, SSD store, restore overlapped with prefill, purgeable regions
policy/                KVThrift policy: watermark, block value, return model, write budget, baselines
benchmarks/
  measurement/         cost measurements: recompute vs restore, MLX memory, pressure events (+ harness/)
  pressure/            pressure-signal study and real-workload experiments (relief, agentic) and their analysis
  sim/                 offline simulations, replays and engine pilots
  paths.py             repository locations (results/, data/)
examples/              interactive chat, multi-conversation demo, device profiling
tests/                 self-tests (model-free, except test_engine.py)
scripts/run.sh         one entry point for every experiment; settings in scripts/configs/
scripts/figures.sh     figures and tables from finished runs, into results/reports/<UTC>_<set>/
results/
  runs/                raw data, one folder per run (meta.json + CSVs), never edited: relief/<strategy>/, pressure/, measurement/, sim/
  logs/                console log of each run
  reports/             derived, regenerable: <UTC>_<set>/ with figures/ (PNG), csv/, tables.md, meta.json
  excluded/            runs kept but left out of every report, each with a REASON.md
  profiles/            device profiles (inputs, tracked in git)
docs/                  design.md, experiments.md
tools/                 pressure_events.swift (macOS pressure notifications)
data/                  datasets (git-ignored): WildChat, L-Eval, SWE-agent trajectories
```

## Setup

Apple Silicon Mac on AC power, [uv](https://docs.astral.sh/uv/), Python 3.12, and, only for the pure vLLM-Metal baseline arm (`STRATEGY=vllm`), a `vllm-metal` checkout next to this repo (`../vllm-metal`).

```bash
uv sync
scripts/run.sh preflight
scripts/run.sh test
```

## Running experiments

```bash
scripts/run.sh list                                        # every experiment
CONFIG=scripts/configs/relief_warm.env scripts/run.sh relief STRATEGY=kvthrift SEED=1   # main (warm start), ~9 min
scripts/run.sh relief STRATEGY=storeall SEED=1             # an ablation (strategies below)
scripts/run.sh relief-all STRATEGIES="kvthrift storeall dropall" SEEDS="1 2 3"
scripts/run.sh relief-report                               # figures and tables (= scripts/figures.sh)
.venv/bin/python -m benchmarks.pressure.poster_figures     # paper figures, results/reports/<UTC>_poster/
scripts/paper_figures.sh                                   # copy them to results/paper_figures/ (tracked)
.venv/bin/python -m benchmarks.pressure.metrics_table      # all metrics per arm, one Markdown table
scripts/run.sh test-engine MODEL=mlx-community/Llama-3.2-1B-Instruct-4bit
```

Strategies (name in figures): `kvthrift` (KVThrift), `volatile` (KVThrift + Volatile), `storeall` (Store All), `dropall` (Drop All), `valueorder` (Value Order), `lruvalue` (Value Admission), `fixedcap` (Fixed KV Cap), `storeall_cons` (Store All, Conservative), `kvthrift_hist`, `lruvalue_hist`, `lruvalue_cons`, `mzcache` (mzCache Trigger), `mzcache_full` (mzCache Full), `none` (No Release), `vllm` (vLLM-Metal); definitions in `dev_notes/2026-12-03_release_decisions.md` section 3. Defaults are in `scripts/configs/<experiment>.env`; any `KEY=VALUE` on the command line overrides them, and `CONFIG=<file>` loads another set.

## Limitations

The device profile in `results/profiles/` was measured on a teammate's Mac, not the M1 Pro used for the runs; it predicts 34.7 s for a 4.1k-token prompt that takes about 19 s here, and KVThrift used it.
One Mac, one model, 2-3 seeds per arm, run in a fixed order rather than randomized; a synthetic app (2 GiB ramp, hold, close); warm start depends on
swap left by earlier runs, so start state varies between runs; the 2 GiB swap stop is our cutoff, not a
measured user threshold; `free + inactive` undercounts pressure while macOS swaps; the return model uses
idle time only (reuse history is implemented but not evaluated end to end); clients are closed-loop.
