#!/usr/bin/env bash
# Run every Llama-3.1-8B experiment of the prototype in one go (about 15-20 minutes).
#
#   cd Mac_mzcache && bash experiments/run_8b.sh
#
# Steps: correctness tests, device profile, restore vs recompute (with the overlap and
# weight-unload ablations), 8-bit quality, figures.  Stops at the first failure.
# KV writes: the restore experiment aborts above 5 GB; the profile writes 3 x 128 MiB
# and deletes it; the tests write about 350 MiB.  Everything goes to a temporary directory.
# For clean numbers: reboot, plug in, close other apps, then run this.
set -euo pipefail
cd "$(dirname "$0")/.."

PY=../kv-profiling/.venv/bin/python
MODEL=mlx-community/Llama-3.1-8B-Instruct-4bit
export HF_HUB_OFFLINE=1
LOG="results/run_8b_$(date -u +%Y%m%dT%H%M%SZ).log"
mkdir -p results

state() {
  echo "pressure level $(sysctl -n kern.memorystatus_vm_pressure_level), $(sysctl -n vm.swapusage | sed 's/  */ /g'), load $(sysctl -n vm.loadavg)"
}

if ! pmset -g batt | grep -q "AC Power"; then
  echo "On battery: plug in first." >&2
  exit 1
fi
if [ "$(sysctl -n kern.memorystatus_vm_pressure_level)" -gt 1 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "The machine is already under memory pressure ($(state))." >&2
  echo "Close other apps or reboot; FORCE=1 bash experiments/run_8b.sh runs anyway." >&2
  exit 1
fi
FREE_GB=$(df -g . | awk 'NR==2 {print $4}')
if [ "$FREE_GB" -lt 20 ]; then
  echo "Less than 20 GB free on disk." >&2
  exit 1
fi

step() {
  local name="$1"; shift
  echo "=== $name ($(date '+%H:%M:%S'); $(state))" | tee -a "$LOG"
  local t0=$SECONDS
  "$@" 2>&1 | grep --line-buffered -v "Warning\|warn\|transformers\|Fetching" | tee -a "$LOG"
  echo "--- $name done in $((SECONDS - t0)) s" | tee -a "$LOG"
}

echo "log: $LOG"
step "1/5 correctness tests" $PY -m tests.test_engine --model "$MODEL"
step "2/5 device profile"    $PY -m experiments.make_profile --model "$MODEL" --runs 3
step "3/5 restore vs recompute" $PY -m experiments.exp1_restore --model "$MODEL" \
     --n 512 1024 2048 4096 --reps 3 --tag 8b --max-write-gb 5
step "4/5 8-bit quality"     $PY -m experiments.exp6_q8_quality --model "$MODEL" --tag 8b --samples 40
step "5/5 figures"           $PY -c "from experiments import plots; plots.fig1('8b'); plots.fig6('8b')"
echo "=== all done ($(state)). Results: results/exp1_restore_8b.csv, results/exp6_q8_quality_8b.csv, results/figs/*_8b.png" | tee -a "$LOG"
