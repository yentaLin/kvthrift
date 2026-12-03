# kvthrift

Pressure-aware KV cache offloading for LLM serving on memory-constrained Apple Silicon Macs (CMU LLM Systems, Group 11).

On a Mac the LLM and every other app share one pool of unified memory. When another app needs memory, a server that keeps its KV cache forces macOS to swap, and one that drops it must recompute it when the conversation returns. **KVThrift** gives memory back before macOS has to swap, and gets the KV cache back fast when the pressure is gone:

- **Watermark** decides *how much* and *when*: at safe points it releases the shortfall below `free + inactive − (10% of RAM + 1 GiB + the next turn's need)`, in 192 MiB batches.
- **KVThrift scoring** decides *which* KV and *how*: each 256-token column is written to the SSD if `V = p(c − r) − W > 0` (expected recompute saved minus write cost), dropped otherwise.
- **Restore** reads stored KV back layer by layer, overlapped with prefill.
- **Volatile** (new): idle KV can be parked in purgeable memory that macOS reclaims by itself under pressure.

Design: [docs/design.md](docs/design.md). Experiments and results: [docs/experiments.md](docs/experiments.md).

## Results at a glance

Llama-3.1-8B-Instruct (4-bit, MLX) on a 16 GB Mac, six WildChat conversations at a time; another app grows to 2 GiB, holds it for 60 s and closes; two long (~4.1k-token) conversations return after it closes. Seeds 1 and 2. These are the earlier runs (a teammate's Mac); the final comparison is being rerun on one machine.

| | Ours (Watermark + KVThrift) | Store all (LRU) | Drop all | vLLM-Metal | mzCache-style |
|---|---|---|---|---|---|
| Return TTFT of a long conversation | **2.8 s** (read back) | 2.9 s | 34.6 s (recompute) | stopped before return | 2.7–2.8 s (1 seed) |
| Swap written after the app opens | 706 / 0 MiB | 605 / 0 MiB | 911 / 286 MiB | 1852 / 1943 MiB (stopped at 46–52 s) | 1155 (stopped) / 450 MiB |
| Goodput while the app is open (turns/min) | 9.5 / 11.3 | 10.1 / 11.3 | 1.2 / 1.2 | — | 8.7 / 11.3 |
| Recovery after the app closes | 27 / 23 s | 22 / 20 s | 187 / 96 s | — | — / 24 s |
| SSD written by the engine | 2.2 / 4.1 GiB | 3.6 / 4.6 GiB | 0 | 0 | 1.1 / 1.5 GiB |

- **Store vs drop:** returning conversations are 12× faster when their KV is read back from the SSD than when it is recomputed.
- **Releasing vs keeping:** systems that do not give memory back (vLLM-Metal, no release) reach the 2 GiB swap safety stop before the app closes.
- **KVThrift vs LRU:** 5–37% fewer SSD writes at the same return latency; swap and recovery are not better.
- **Signal:** `avail = free + inactive` warned ≥ 2 s before 9 of 28 slowdowns (hand-tuned score 2/28, macOS pressure level 0/28); nothing warned of sudden spikes.

## Layout

Organized like vLLM: library packages, then benchmarks, examples, tests and docs.

```
engine/                MLX serving engine: KV state table, SSD store, restore overlapped with prefill, Volatile
policy/                KVThrift policy: watermark, block value, return model, write budget, baselines
benchmarks/
  measurement/         cost measurements: recompute vs restore, MLX memory, pressure events (+ harness/)
  pressure/            pressure-signal study and real-workload experiments (relief, agentic) and their analysis
  sim/                 offline simulations, replays and engine pilots
  paths.py             repository locations (results/, data/)
examples/              interactive chat, multi-conversation demo, device profiling
tests/                 self-tests (model-free, except test_engine.py)
scripts/run.sh         one entry point for every experiment; settings in scripts/configs/
scripts/figures.sh     figures and tables from finished runs, into results/figures/<UTC>_<set>/
results/               pressure/ (runs, meta.json + CSV each; logs/), figures/ (figures and tables), profiles/
docs/                  design.md, experiments.md
tools/                 pressure_events.swift (macOS pressure notifications)
data/                  datasets (git-ignored): WildChat, L-Eval, SWE-agent trajectories
```

## Setup

Apple Silicon Mac on AC power, [uv](https://docs.astral.sh/uv/), Python 3.12, and a `vllm-metal` checkout next to this repo (`../vllm-metal`, used as a baseline).

```bash
uv sync
scripts/run.sh preflight
scripts/run.sh test
```

## Running experiments

```bash
scripts/run.sh list                                        # every experiment
scripts/run.sh relief STRATEGY=kvthrift SEED=1             # main experiment, ~10 min, reboot first
scripts/run.sh relief STRATEGY=volatile SEED=1             # the same with Volatile parking
scripts/run.sh relief-all STRATEGIES="kvthrift volatile storeall dropall" SEEDS="1 2 3"
scripts/run.sh relief-report                               # figures and tables (= scripts/figures.sh)
FIG_FORMAT=pdf scripts/figures.sh                          # the same as vector PDF for the paper
scripts/run.sh test-engine MODEL=mlx-community/Llama-3.2-1B-Instruct-4bit
```

Strategies: `kvthrift`, `volatile`, `storeall`, `dropall`, `none`, `mzcache`, `vllm`. Defaults are in `scripts/configs/<experiment>.env`; any `KEY=VALUE` on the command line overrides them, and `CONFIG=<file>` loads another set.

## Limitations

Two seeds and one model; the machine is near the watermark before the other app opens; the 2 GiB swap stop ends the baselines before the relief phase; the return model has no reply gaps over 60 s; clients are closed-loop; Volatile on this engine has passed its correctness checks but has not been run in the 8B relief experiment yet.
