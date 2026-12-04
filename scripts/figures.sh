#!/usr/bin/env bash
# Figures and tables from finished runs; never touches the runs.  Each call writes one report,
# results/reports/<UTC>_<set>/: figures/ (PNG), csv/, tables.md, meta.json.
#
#   scripts/figures.sh                        relief comparison: every run under results/runs/relief
#   scripts/figures.sh relief [ROOT]          the same for another folder of relief runs (ROOT/<strategy>/<run>/)
#     ... [--add RUN_DIR ...] [--name NAME]   also include single runs (strategy = parent folder); report name
#   scripts/figures.sh agent RUN_DIR [...]    agent-replay pilot report
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PY:-$ROOT/.venv/bin/python}"

what="${1:-relief}"
[[ $# -gt 0 ]] && shift
case "$what" in
  relief) "$PY" -m benchmarks.pressure.figures "${1:-results/runs/relief}" "${@:2}" ;;
  agent)  "$PY" -m benchmarks.pressure.agent_report "$@" ;;
  -h|--help|list) sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//' ;;
  *) echo "unknown figure set: $what (relief | agent)" >&2; exit 2 ;;
esac
