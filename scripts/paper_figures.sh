#!/usr/bin/env bash
# Copy the figures used in the final report into results/paper_figures/ (tracked in git), named by
# their number in the paper.  Run after: python -m benchmarks.pressure.poster_figures
#   scripts/paper_figures.sh [FIG2_DIR]   FIG2_DIR = folder with fig2_overview.svg/.png (hand-drawn; fig4_engine_memory is copied by hand too)
set -euo pipefail
cd "$(dirname "$0")/.."
P=$(ls -d results/reports/*_poster 2>/dev/null | sort | tail -1)
[ -n "$P" ] || { echo "no results/reports/*_poster; run benchmarks.pressure.poster_figures first" >&2; exit 1; }
OUT=results/paper_figures
mkdir -p "$OUT"
copy() {  # copy <source name> <paper name>: PNG (300 dpi)
  cp "$P/figures/$1.png" "$OUT/$2.png"
}
copy fig1_swap_over_time      fig1_swap_over_time
copy fig3_return_model        fig3_return_model
copy fig5_below_reserve       fig5_below_reserve
copy fig6_order_where         fig6_order_where
copy fig7_vs_storeall         fig7_vs_storeall
copy figA1a_workload          figA1a_workload
copy figA1b_timeline_seed1    figA1b_timeline_seed1
copy figA2a_released_share    figA2a_released_share
copy figA2b_value             figA2b_value
if [ $# -ge 1 ]; then
  for ext in svg png; do [ -f "$1/fig2_overview.$ext" ] && cp "$1/fig2_overview.$ext" "$OUT/"; done
fi
echo "copied from $P to $OUT"
