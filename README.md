# kvthrift

Measurement harness for KV cache offloading on memory-constrained Apple Silicon Macs (CMU LLM Systems, Group 11).

On a 16 GB M1 serving Llama-3.1-8B, restoring a KV cache from the SSD is 15–87× faster than recomputing it, and memory pressure shows up as SSD writes (swap) rather than LLM latency. This repo measures those costs to inform a write-aware, pressure-aware offload policy.

## Requirements

- Apple Silicon Mac, macOS, on AC power
- [uv](https://docs.astral.sh/uv/), Python 3.12
- A `vllm-metal` checkout next to this repo (`../vllm-metal`), used as an editable dependency
- Optional, for cold-read experiments: passwordless `sudo -n /usr/sbin/purge` (a sudoers entry for that one command)

## Setup

```bash
uv sync
scripts/preflight.sh --model mlx-community/Llama-3.1-8B-Instruct-4bit
```

Preflight checks power, swap, memory pressure, disk space and a clean git tree; benchmarks refuse to start unless it passes (`--force` runs anyway, labelled as excluded from results).

## Usage

Every script runs from the repo root and writes `results/<timestamp>_<name>/` with `meta.json` and raw CSVs.

```bash
# recompute vs SSD restore, N = 256 / 1024 / 2048 tokens
uv run python -m bench.phase1_recompute_vs_restore --model mlx-community/Llama-3.1-8B-Instruct-4bit --n 256 1024 2048 --reps 5

# report and figures for a run
uv run python -m analysis.report results/<run_dir>
```

| Script | Measures |
|---|---|
| `bench/phase1_recompute_vs_restore.py` | Recompute vs warm / cold / partial restore TTFT; 8-bit KV |
| `bench/pressure_recompute_vs_restore.py` | The same under controlled memory pressure |
| `bench/phase1c_load.py` | End-to-end vllm-metal replay of WildChat conversations |
| `bench/phase2_h1_victim.py` | Whether the LLM pushes another app into compression / swap |
| `bench/phase3_mlx_memory.py` | Whether memory MLX frees returns to macOS |
| `bench/phase3_f3_pressure_events.py` | macOS memory-pressure notification delivery |
| `bench/phase3_f4_kv_compress.py` | How well KV pages compress (offline and live) |
| `bench/diag_gpu_speed.py` | GPU speed drift across boots |

## Layout

```
harness/   measurement core: timing, KV I/O, samplers, memory load generator, preflight, validity rules
bench/     experiment scripts
analysis/  reports, cost-model fits, write accounting, paper figures
tests/     self-tests (no GPU needed for most): uv run python -m tests.<name>
tools/     Swift helper for memory-pressure events
docs/      methodology, experiment designs and run logs
```

## Safety

KV-writing scripts take `--max-write-gb` (default 5) and delete their temp files. The memory load generator stops on critical pressure, battery power, or more than 10 GB of swap writes. Long experiments are meant to be launched by hand, one per fresh boot.

## Docs

- `docs/D1_methodology.md`: timing points and validity rules
- `docs/D1_pressure_design.md`: controlled-pressure experiment
- `docs/D1_remaining_design.md`: other experiments and the results log
