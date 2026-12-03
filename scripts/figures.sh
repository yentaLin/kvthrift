#!/usr/bin/env bash
# Figures and tables from finished runs.  Each call writes one folder, results/figures/<UTC>_<name>/,
# and never touches the runs.
#
#   scripts/figures.sh                        relief comparison: every run under results/pressure/relief
#   scripts/figures.sh relief [ROOT]          the same for another folder of relief runs (ROOT/<strategy>/<run>/)
#   scripts/figures.sh agent RUN_DIR [...]    agent-replay pilot report
#   FIG_FORMAT=pdf scripts/figures.sh         vector PDF for the paper (default: PNG, 300 dpi)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"
export FIG_FORMAT="${FIG_FORMAT:-png}"

what="${1:-relief}"
[[ $# -gt 0 ]] && shift
case "$what" in
  relief) "$PY" -m benchmarks.pressure.figures "${1:-results/pressure/relief}" ;;
  agent)  "$PY" -m benchmarks.pressure.agent_report "$@" ;;
  -h|--help|list) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown figure set: $what (relief | agent)" >&2; exit 2 ;;
esac
