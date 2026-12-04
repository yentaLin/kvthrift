#!/usr/bin/env bash
# One entry point for every experiment.
#
#   scripts/run.sh <experiment> [KEY=VALUE ...]
#   scripts/run.sh list
#
# Settings come from scripts/configs/<experiment>.env, then CONFIG=<file>, then KEY=VALUE arguments.
# Examples:
#   scripts/run.sh test
#   scripts/run.sh relief STRATEGY=volatile SEED=2
#   scripts/run.sh relief-all STRATEGIES="kvthrift volatile storeall" SEEDS="1 2 3"
#   scripts/run.sh measure MODEL=mlx-community/Llama-3.2-1B-Instruct-4bit N="256 1024"
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"

usage() {
  cat <<'EOF'
experiments:
  preflight      machine check: swap, pressure, power, model files (harness/preflight.py)
  test           model-free self-tests (< 1 min)
  test-engine    engine correctness on a real model, incl. Volatile (MODEL)
  relief         main experiment, one STRATEGY and SEED (~10 min; reboot first)
  relief-all     every STRATEGIES x SEEDS, seed-major
  relief-report  figures and tables for the runs in RELIEF_ROOT (scripts/figures.sh relief)
  signal         1a pressure-signal study, PLAN = formal | stage0 | confirm (resumable)
  measure        cost measurements: recompute vs restore TTFT (MODEL, N, REPS)
  restore        engine: tests, device profile, restore vs recompute, q8 quality, figures
  agent-pilot    agent-replay pilot: record a trace, replay resident / mzCache / KVThrift
strategies (relief): kvthrift kvthrift_hist lruvalue lruvalue_hist storeall_cons lruvalue_cons fixedcap valueorder volatile storeall dropall none mzcache mzcache_full vllm
EOF
}

exp="${1:-}"; [[ -z "$exp" || "$exp" == list || "$exp" == -h || "$exp" == --help ]] && { usage; exit 0; }
shift
cfg="$ROOT/scripts/configs/${exp%-*}.env"
[[ -f "$ROOT/scripts/configs/$exp.env" ]] && cfg="$ROOT/scripts/configs/$exp.env"
[[ -f "$cfg" ]] && source "$cfg"
[[ -n "${CONFIG:-}" ]] && source "$CONFIG"
for kv in "$@"; do [[ "$kv" == *=* ]] || { echo "not KEY=VALUE: $kv" >&2; exit 2; }; export "${kv?}"; done
EXTRA="${EXTRA:-}"

need_ac() { pmset -g batt | head -1 | grep -q "AC Power" || [[ "${ALLOW_BATTERY:-0}" == 1 ]] || { echo "on battery: plug in (ALLOW_BATTERY=1 to override)" >&2; exit 1; }; }
step() { echo; echo "=== $1 ($(date +%H:%M:%S), pressure level $(sysctl -n kern.memorystatus_vm_pressure_level))"; }

strategy_args() {
  case "$1" in
    kvthrift) echo "--policy watermark --victim-order value --admission value" ;;
    volatile) echo "--policy watermark --victim-order value --admission value --release-to-volatile" ;;
    storeall) echo "--policy watermark" ;;
    dropall)  echo "--policy watermark --admission never" ;;
    none)     echo "--policy none" ;;
    mzcache)  echo "--policy mzcache" ;;
    valueorder) echo "--policy watermark --victim-order value" ;;   # RQ2: KVThrift's victim order, always write
    kvthrift_hist) echo "--policy watermark --victim-order value --admission value --return-history" ;;
    lruvalue_hist) echo "--policy watermark --victim-order lru --admission value --return-history" ;;
    storeall_cons) echo "--policy watermark --avail-signal conservative" ;;   # improvement: conservative available memory
    lruvalue_cons) echo "--policy watermark --victim-order lru --admission value --avail-signal conservative" ;;
    fixedcap) echo "--policy watermark --fixed-kv-mib 2048" ;;   # RQ1: fixed 2 GiB KV budget (vLLM-Metal's pool), LRU, store all
    lruvalue) echo "--policy watermark --victim-order lru --admission value" ;;   # LRU order, write only if V > 0
    mzcache_full) echo "--policy mzcache --compression q8" ;;   # mzCache's order: 8-bit in RAM, then the SSD
    vllm)     echo "--engine vllm" ;;
    *) echo "unknown strategy $1" >&2; exit 2 ;;
  esac
}

relief_one() {  # $1 strategy, $2 seed; console log in results/logs/
  need_ac
  mkdir -p results/logs
  local log="results/logs/relief_$1_s$2_$(date -u +%Y%m%dT%H%M%SZ).log"
  step "relief $1 seed $2 (log: $log)"
  echo "  start state: load $(sysctl -n vm.loadavg | awk '{print $2}'), swap $(sysctl -n vm.swapusage | awk '{print $6}'), up $(uptime | sed 's/.*up \([^,]*\),.*/\1/')" | tee "$log"
  "$PY" -m benchmarks.pressure.run_real $(strategy_args "$1") --seed "$2" --model "$MODEL" \
     --think-draw per-turn --app "${APP_SHAPE:-ramp}" --app-mib "$APP_MIB" --app-rate-mibps "$APP_RATE_MIBPS" \
     --app-start-s "$APP_START_S" --app-hold-s "$APP_HOLD_S" --app-close \
     --return-convs "$RETURN_CONVS" --return-tokens "$RETURN_TOKENS" --return-build-s "$RETURN_BUILD_S" \
     --victim idle-return --victim-data random --cold-every-s 20 --think wildchat \
     --window-s "$WINDOW_S" --recovery-s "$RECOVERY_S" --active "$ACTIVE" \
     --max-swapout-mib "$MAX_SWAPOUT_MIB" --swap-stop-from "$SWAP_STOP_FROM" --max-write-gb "$MAX_WRITE_GB" --min-swap-gib "${MIN_SWAP_GIB:-0}" --valid-swap-gib "${VALID_SWAP_GIB:-1.0}" --out-root "results/runs/$RELIEF_ROOT/$1" ${WRITE_BUDGET_GB:+--write-budget-gb "$WRITE_BUDGET_GB"} $EXTRA 2>&1 | tee -a "$log"
}

case "$exp" in
  preflight)
    exec "$PY" -m benchmarks.measurement.harness.preflight --model "$MODEL" $EXTRA ;;
  test)
    for t in tests/test_*.py; do
      [[ "$t" == tests/test_engine.py ]] && continue
      step "$t"; "$PY" -m "tests.$(basename "$t" .py)" 2>&1 | tail -1
    done ;;
  test-engine)
    "$PY" -m tests.test_engine --model "$MODEL" ;;
  relief)
    relief_one "$STRATEGY" "$SEED" ;;
  relief-all)
    for s in $SEEDS; do for st in $STRATEGIES; do relief_one "$st" "$s"; done; done ;;
  relief-report)
    "$ROOT/scripts/figures.sh" relief "results/runs/$RELIEF_ROOT" ;;
  signal)
    need_ac
    case "$PLAN" in
      formal) "$PY" -m benchmarks.pressure.run_batch $EXTRA && "$PY" -m benchmarks.pressure.analyze results/runs/pressure ;;
      stage0) "$PY" -m benchmarks.pressure.freeze --check && "$PY" -m benchmarks.pressure.run_batch --plan stage0 $EXTRA \
                && "$PY" -m benchmarks.pressure.stage0 ;;
      confirm) "$PY" -m benchmarks.pressure.run_batch --plan confirm $EXTRA && "$PY" -m benchmarks.pressure.confirm ;;
      *) echo "PLAN must be formal, stage0 or confirm" >&2; exit 2 ;;
    esac ;;
  measure)
    need_ac
    "$PY" -m benchmarks.measurement.recompute_vs_restore --model "$MODEL" --n $N --reps "$REPS" $EXTRA
    "$PY" -m benchmarks.measurement.report "$(ls -td results/runs/measurement/*/ | head -1)" ;;
  restore)
    need_ac; tag="${TAG:-$(basename "$MODEL" | cut -d- -f3 | tr 'A-Z' 'a-z')}"
    step "1/5 correctness";        "$PY" -m tests.test_engine --model "$MODEL"
    step "2/5 device profile";     "$PY" -m benchmarks.sim.device_profile --model "$MODEL" --runs 3
    step "3/5 restore vs recompute"; "$PY" -m benchmarks.sim.restore_vs_recompute --model "$MODEL" --n $N --reps "$REPS" \
                                       --tag "$tag" --max-write-gb 5
    step "4/5 8-bit quality";      "$PY" -m benchmarks.sim.q8_quality --model "$MODEL" --tag "$tag" --samples 40
    step "5/5 figures";            "$PY" -c "from benchmarks.sim import figures; figures.fig_restore('$tag'); figures.fig_q8('$tag')" ;;
  agent-pilot)
    need_ac
    run="$(cd "$OUT_ROOT" 2>/dev/null || mkdir -p "$OUT_ROOT"; cd "$OUT_ROOT" && pwd)/$(date -u +%Y%m%dT%H%M%SZ)_agent_pilot"
    mkdir -p "$run"; exec > >(tee -a "$run/run.log") 2>&1
    if [[ -n "${TRACE:-}" ]]; then
      cp "$TRACE" "$run/agent_trace.json"
    else
      step "1/4 q8 restore paths"
      "$PY" -m benchmarks.sim.restore_vs_recompute --model "$MODEL" --q8 --n 2048 4096 --reps 3 --max-write-gb 5 --tag "pilot"
      mv results/runs/sim/restore_vs_recompute_q8_pilot.csv "$run/restore_vs_recompute_q8.csv"
      step "2/4 record the agent trace"
      "$PY" -m benchmarks.sim.agent_tasks --out "$run/agent_tasks.json"
      "$PY" -m benchmarks.sim.agent_record --model "$MODEL" --tasks "$run/agent_tasks.json" --max-steps 4 \
        --out "$run/agent_trace.json"
    fi
    step "3/4 replay (scripted critical pressure 5-40 s)"
    for arm in mlx-resident mlx-mzcache mlx-kvthrift; do
      "$PY" -m benchmarks.sim.agent_replay run --trace "$run/agent_trace.json" --policy "$arm" --round 1 --scripted \
        --scripted-level 4 --pressure-start 5 --pressure-end 40 --max-write-gb 5 $EXTRA --out "$run/replay-$arm"
    done
    step "4/4 paired report"
    "$PY" -m benchmarks.sim.agent_replay_report "$run"/replay-mlx-{resident,mzcache,kvthrift} --out "$run/report"
    echo "done: $run" ;;
  *) usage; exit 2 ;;
esac
