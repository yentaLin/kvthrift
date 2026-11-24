#!/usr/bin/env bash
# Agent-replay pilot on Llama-3.1-8B-4bit, with the fixed code of codex/kvthrift-p0.
# Run from prototype/.  About 8-12 minutes.  Everything goes to $OUT_ROOT/<timestamp>_agent_pilot/.
#
#   1. vLLM-Metal: does a prefix-cache reset return KV memory?  (skipped if VLLM_PYTHON is unset)
#   2. exp1 --q8: resident / FP16 SSD / RAM q8 / SSD q8 / two mzCache splits, N = 2048 and 4096
#   3. Record a 6-task lookup agent (3 short prompts, 3 with ~3.2k-token context, tool waits 3-30 s)
#   4. Replay the trace as A0 (resident), B (mzCache fixed step), C (KVThrift), in that order,
#      with scripted critical pressure from 5 s to 40 s (a smoke test: no external allocator)
#   5. Paired report (not --formal: one boot, scripted pressure)
#
# KV writes: exp1 about 1.5 GB, each replay arm well under --max-write-gb 5.  Temp KV files are
# deleted by every step.  Weights stay loaded in every step.
#
#   PYTHON=../../kv-profiling/.venv/bin/python VLLM_PYTHON=.../vllm-metal/.venv-vllm-metal/bin/python \
#   WILDCHAT_PARQUET=.../train-00000-of-00014.parquet OUT_ROOT=.../kv-profiling/results \
#   bash experiments/run_agent_pilot.sh
#
# TRACE=<an earlier run's agent_trace.json> skips steps 1-3 and replays that trace, so a rerun
# after a code change is compared on exactly the same work (about 4 minutes).
# REPLAY_ARGS adds options to every replay arm, e.g. REPLAY_ARGS=--sync-io for the 11-23 mechanism.
set -euo pipefail

PYTHON=${PYTHON:?set PYTHON to the project venv python}
MODEL=mlx-community/Llama-3.1-8B-Instruct-4bit
TS=$(date -u +%Y%m%dT%H%M%SZ)
RUN="${OUT_ROOT:-results}/${TS}_agent_pilot"
mkdir -p "$RUN"
RUN=$(cd "$RUN" && pwd)
export HF_HUB_OFFLINE=1
exec > >(tee -a "$RUN/run.log") 2>&1

step() { echo; echo "=== $1  ($(date +%H:%M:%S))"; }

"$PYTHON" - "$RUN" "$MODEL" <<'PY'
import json, subprocess, sys, time
from mzmac import osmem
run, model = sys.argv[1:]
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
json.dump({"name": "agent_pilot", "model": model, "started_unix": time.time(),
           "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
           "pressure_level": osmem.pressure_level(), "swap_used_bytes": osmem.swap_used(default=None),
           "boot": subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True).stdout.strip()},
          open(f"{run}/meta.json", "w"), indent=2)
PY

if [ -n "${TRACE:-}" ]; then
  step "1-3/5 skipped: replaying $TRACE"
  cp "$TRACE" "$RUN/agent_trace.json"
elif [ -n "${VLLM_PYTHON:-}" ]; then
  step "1/5 vLLM-Metal block release probe"
  "$VLLM_PYTHON" -m experiments.probe_block_release --blocks 128 --out "$RUN/vllm_block_release_128.json" \
    || echo "probe failed (continuing; see the JSON for the error)"
else
  step "1/5 vLLM-Metal probe skipped (VLLM_PYTHON not set)"
fi

if [ -z "${TRACE:-}" ]; then
step "2/5 exp1 q8 restore paths"
"$PYTHON" -m experiments.exp1_restore --model "$MODEL" --q8 --n 2048 4096 --reps 3 \
  --max-write-gb 5 --tag "pilot_$TS"
mv "results/exp1_q8_pilot_$TS.csv" "$RUN/exp1_q8.csv"

step "3/5 record the agent trace"
"$PYTHON" -m experiments.make_agent_tasks --out "$RUN/agent_tasks.json"
"$PYTHON" -m experiments.record_agent_trace --model "$MODEL" --tasks "$RUN/agent_tasks.json" \
  --max-steps 4 --out "$RUN/agent_trace.json"
fi

step "4/5 replay A0, B, C (scripted critical pressure 5-40 s)"
for arm in mlx-resident mlx-mzcache mlx-kvthrift; do
  echo "--- $arm"
  "$PYTHON" -m experiments.agent_replay run --trace "$RUN/agent_trace.json" --policy "$arm" --round 1 \
    --scripted --scripted-level 4 --pressure-start 5 --pressure-end 40 --max-write-gb 5 ${REPLAY_ARGS:-} \
    --out "$RUN/replay-$arm"
done

step "5/5 paired report"
"$PYTHON" -m experiments.agent_replay_report "$RUN"/replay-mlx-resident "$RUN"/replay-mlx-mzcache \
  "$RUN"/replay-mlx-kvthrift --out "$RUN/report"

echo; echo "done: $RUN"
