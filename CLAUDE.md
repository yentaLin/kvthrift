# KV Cache Profiling Harness (LLM System Group 11)

## Context
- Goal: D1 measurement study for pressure-aware KV offloading on vllm-metal (see docs/proposal.pdf).
- Hardware: 16 GB Apple Silicon MacBook. Unified memory; page size 16 KiB.
- Models (mlx-community, 4-bit):
  - Smoke test: Qwen2.5-0.5B-Instruct-4bit (12 KiB/token)
  - Iteration: Llama-3.2-1B-Instruct-4bit (32 KiB/token)
  - KV-pressure experiments: Qwen3-0.6B-4bit or Llama-3.2-3B-Instruct-4bit (112 KiB/token)
  - Final results only: Llama-3.1-8B-Instruct-4bit (128 KiB/token), Qwen2.5-7B-Instruct-4bit (56 KiB/token)
- Assert KV bytes/token against config.json before any benchmark.
- Results from models < 7B are for debugging only; never report them as the cost model.
- Expected KV bytes/token (fp16): 3B=112 KiB, 8B=128 KiB, Qwen7B=56 KiB.

## Hard rules
1. NEVER run sudo yourself. Scripts that I launch may call `sudo -n /usr/sbin/purge`
   (passwordless via /etc/sudoers.d/kvbench). For anything else needing sudo, print the
   exact command and ask me to run it.
2. NEVER run an experiment longer than 2 minutes. Write the script, give me the launch
   command, and I run it myself.
3. SSD protection: every script that writes KV files must accept --max-write-gb
   (default 5) and abort when exceeded. Delete temp KV files after each run.
4. MLX is not thread-safe: no threads touching MLX. Samplers run as separate processes.
5. Check MLX APIs against the installed version (introspect mx.__version__ and dir())
   instead of guessing names.
6. Every run writes results/<timestamp>_<name>/ with meta.json + CSV. No plots without
   raw CSV.
7. Do not change measurement methodology silently. If you deviate from what I asked
   (chunk size, warmup count, timing points), say so explicitly.

## Layout
harness/  (runner, sampler, meta, preflight, validity)   bench/  (phase scripts)
scripts/  (preflight.sh)   tests/  (self-tests)   analysis/ (plots)   results/ (gitignored)
Analysis reads runs_validated.csv and uses only run_class == formal, validity == valid
(forced runs may be reported only when labelled EXPLORATORY).
After every run: `uv run python -m analysis.report results/<run_dir>`; paper figures:
`uv run python -m analysis.paper results/<run_dir>` (paper_figures/, captions.md).
Methodology: docs/D1_methodology.md (keep in sync with harness/measure.py).