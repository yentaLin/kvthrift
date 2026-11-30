# kvthrift

Pressure-aware KV cache offloading for LLM serving on memory-constrained Apple Silicon Macs (CMU LLM Systems, Group 11).

On a Mac the LLM and every other app share one pool of unified memory. When another app needs memory, an LLM server that keeps its KV cache forces macOS to swap pages it knows nothing about, and one that drops the KV cache must recompute it when the conversation returns. **KVThrift** gives memory back before macOS has to swap, and gets the KV cache back fast when the pressure is gone:

- **Watermark** decides *how much* and *when*: at safe points it releases the MiB shortfall below `free + inactive − (10% of RAM + 1 GiB + the next turn's need)`, in 192 MiB batches.
- **KVThrift scoring** decides *which* KV and *how*: each 256-token column is written to the SSD if `V = p(c − r) − W > 0` (expected recompute saved minus write cost), dropped otherwise.
- **Restore** reads stored KV back layer by layer, overlapped with prefill.

## Results at a glance

Llama-3.1-8B-Instruct (4-bit, MLX) on a 16 GB Mac, six WildChat conversations at a time; another app grows to 2 GiB, holds it for 60 s and closes; two long (~4.1k-token) conversations return after it closes. Seeds 1 and 2.

| | Ours (Watermark + KVThrift) | Store all (LRU) | Drop all | vLLM-Metal | mzCache-style |
|---|---|---|---|---|---|
| Return TTFT of a long conversation | **2.8 s** (read back) | 2.9 s | 34.6 s (recompute) | stopped before return | 2.7–2.8 s (1 seed) |
| Swap written after the app opens | 706 / 0 MiB | 605 / 0 MiB | 911 / 286 MiB | 1852 / 1943 MiB (stopped at 46–52 s) | 1155 (stopped) / 450 MiB |
| Goodput while the app is open (turns/min) | 9.5 / 11.3 | 10.1 / 11.3 | 1.2 / 1.2 | — | 8.7 / 11.3 |
| Recovery after the app closes | 27 / 23 s | 22 / 20 s | 187 / 96 s | — | — / 24 s |
| SSD written by the engine | 2.2 / 4.1 GiB | 3.6 / 4.6 GiB | 0 | 0 | 1.1 / 1.5 GiB |
| TPOT, median | 78 ms | 79 ms | 78 ms | 104 ms | 80 ms |

- **Store vs drop:** returning conversations are 12× faster when their KV is read back from the SSD than when it is recomputed; drop-all spends the pressure window recomputing.
- **Releasing vs keeping:** systems that do not give memory back (vLLM-Metal, no release) reach the 2 GiB swap safety stop before the app closes.
- **KVThrift vs LRU:** 5–37% fewer SSD writes with the same return latency; 97–98% of the KV needed again is read back. Swap and recovery are not better (seed 1: +17% swap here, +27% in the 3 GiB run), so the pre-registered protection criterion was not met.
- **Signal study:** `avail = free + inactive` warned ≥ 2 s before 9 of 28 slowdowns (hand-tuned pressure score 2/28, macOS pressure level 0/28); no signal warned of sudden spikes (0/14).

Details, pre-registered criteria and every run: [`prototype/pressure_score/real.md`](prototype/pressure_score/real.md). Current method and parameters: [`prototype/pressure_score/METHOD.md`](prototype/pressure_score/METHOD.md).

## Repository layout

```
harness/ bench/ analysis/   D1 measurement harness: recompute vs restore, MLX memory, pressure events
prototype/mzmac/            MLX serving engine with paged KV (columns of 256 tokens x all layers), SSD store,
                            restore overlapped with prefill, KVThrift scoring (thrift/policy.py, survival.py)
prototype/pressure_score/   pressure signal study (1a), watermark controller (1b), real-workload experiments
prototype/experiments/      offline replay and policy simulations
results/, prototype/results/, prototype/pressure_score/results/   raw results (meta.json + CSV per run)
docs/                       D1 methodology, experiment designs and run logs
tests/, prototype/tests/    self-tests
```

## Requirements and setup

- Apple Silicon Mac, macOS, on AC power; [uv](https://docs.astral.sh/uv/), Python 3.12
- A `vllm-metal` checkout next to this repo (`../vllm-metal`), used as an editable dependency and as a baseline
- Datasets (git-ignored, under `data/`): WildChat (`allenai/WildChat` parquet shard), L-Eval for the long returning conversations
- Optional, for cold-read experiments: passwordless `sudo -n /usr/sbin/purge`

```bash
uv sync
scripts/preflight.sh --model mlx-community/Llama-3.1-8B-Instruct-4bit
```

## Reproducing the main experiment

Run from `prototype/` with `../.venv/bin/python`, after a reboot, on AC power, with only Terminal open. Each run takes about 10 minutes and writes `pressure_score/results/relief/<UTC>_.../`.

```bash
cd prototype
../.venv/bin/python -m pressure_score.run_real --policy watermark --victim-order value --admission value --seed 1 \
  --think-draw per-turn --app ramp --app-mib 2048 --app-rate-mibps 50 --app-start-s 180 --app-hold-s 60 --app-close \
  --return-convs 2 --return-tokens 4096 --return-build-s 100 --victim idle-return --victim-data random \
  --cold-every-s 20 --think wildchat --window-s 480 --recovery-s 30 --active 6 --max-swapout-mib 2048 \
  --out-root pressure_score/results/relief
```

Other strategies use the same command with a different policy:

| Strategy | Replace `--policy watermark --victim-order value --admission value` with |
|---|---|
| Store all (LRU) | `--policy watermark` |
| Drop all | `--policy watermark --admission never` |
| No release | `--policy none` |
| mzCache-style | `--policy mzcache` |
| vLLM-Metal | `--engine vllm` |

Analysis (reads only the runs' CSVs):

```bash
../.venv/bin/python -m pressure_score.timeline pressure_score/results/relief/<run> [<run> ...]   # timeline, phases.csv, returns.csv
../.venv/bin/python -m pressure_score.relief_summary                                            # the two comparison figures
../.venv/bin/python -m pressure_score.compare_policy pressure_score/results/relief               # paired report
```

## D1 measurement harness

The harness at the repo root measured the costs the policy builds on (on a 16 GB M1 with Llama-3.1-8B, restoring KV from the SSD was 15–87× faster than recomputing it). Run from the repo root; each run writes `results/<timestamp>_<name>/`.

```bash
uv run python -m bench.phase1_recompute_vs_restore --model mlx-community/Llama-3.1-8B-Instruct-4bit --n 256 1024 2048 --reps 5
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

## Where the results are

Result folders are normally git-ignored (`results/` in `.gitignore`); the runs of this project are committed with `git add -f`.

| Experiment | Folder (under `prototype/pressure_score/results/`) |
|---|---|
| Pressure relief, 12 runs (A1–A12) | `relief/` |
| Relief comparison figures | `20261130T193203Z_1b_relief_summary/` |
| Relief timelines | `relief_figs/` |
| Formal round (3 GiB app, no relief) | `20261130T064049Z_1a_policy_compare/`, `policy_1b/`, `20261130T150654Z_1b_paper_figs/` |
| Signal study (1a) | `20261128T172502Z_1a_avail_plus_x/` and the `*_1a_*` control runs |
| First real-workload runs (no release) | `real/` |

## Safety

KV-writing scripts take `--max-write-gb` (default 5) and delete their temporary KV files. Pressure runs stop when 2 GiB of swap has been written, when macOS reaches critical pressure, or when the sampler stops reporting. Runs that start with more than 1 GiB of swap in use are marked invalid. MLX is not thread-safe, so samplers, the other app and the vLLM client run as separate processes. Long experiments are launched by hand, one per fresh boot.

## Limitations

Two seeds and one model; the machine is near the watermark before the other app opens; the 2 GiB swap stop ends the baselines before the relief phase, so their recovery is unmeasured; the return model has no reply gaps over 60 s; the clients are closed-loop, which understates the cost of slow strategies; the watermark does not yet count the KV a returning conversation brings back.

## Docs

- `prototype/pressure_score/METHOD.md`: the current method, its parameters, baselines and extensions tried
- `prototype/pressure_score/real.md`: experiment designs, pre-registered criteria and results (sections 7.1–7.21)
- `prototype/pressure_score/1a_design.md`, `confirm.md`: the signal study
- `docs/D1_methodology.md`, `docs/D1_pressure_design.md`, `docs/D1_remaining_design.md`: the D1 measurement harness
