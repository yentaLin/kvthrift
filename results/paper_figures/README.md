# Figures in the final report

Each figure as PNG (300 dpi); Figs 2 and 4 also as their SVG source. File names follow the figure numbers in
the paper. The paper itself embeds the vector PDF versions, which `poster_figures.py` writes next to the PNGs.

| Paper | File | What it shows | Made by |
|---|---|---|---|
| Fig 1 | `fig1_swap_over_time` | cumulative macOS swap while another app takes 2 GiB, seed 1 | `poster_figures.py` `fig_swap` |
| Fig 2 | `fig2_overview` (.svg source) | system overview: watermark, release pass, store / drop, read back | hand-written SVG |
| Fig 3 | `fig3_return_model` | return probability p vs idle time (model used; reuse-history variant) | `poster_figures.py` `fig_return_model` |
| Fig 4 | `fig4_engine_memory` (.svg source) | why our own engine: vLLM-Metal's fixed KV pools vs per-conversation KV that is freed | hand-written SVG |
| Fig 5 | `fig5_below_reserve` | RQ1: time below reserve and swap in the first 60 s after app launch | `poster_figures.py` `fig_below_reserve` |
| Fig 6 | `fig6_order_where` | RQ2: (a) long-return TTFT by order and storage, (b) KV released and written for the storing arms | `poster_figures.py` `fig_order_where` |
| Fig 7 | `fig7_vs_storeall` | KVThrift vs Store All (points = seeds): 10 GB and 2 GB write budgets (return TTFT, KV written, swap, share of released-KV turns read from SSD) | `poster_figures.py` `fig_vs_storeall` |
| Fig 8 | `fig8_qwen3_4b` | Qwen3-4B with eight idle 4,096-token conversations: swap, KV written, return TTFT | made outside this repository |
| Fig A1 (a) | `figA1a_workload` | workload of one run: chat turns, long conversations, app ramp / hold / close | `poster_figures.py` `fig_workload` |
| Fig A1 (b) | `figA1b_timeline_seed1` | one run per arm over time: memory, KV location, swap, TTFT | `poster_figures.py` `fig_timeline` |
| Fig A2 (a) | `figA2a_released_share` | share of released KV read back / recomputed / not needed | `poster_figures.py` `fig_released_share` |
| Fig A2 (b) | `figA2b_value` | V = p(c - r) - W for one 32 MiB column, at four write prices | `poster_figures.py` `fig_value` |
| Fig A4 | `figA4_agentic` | agent replay (four SWE-agent trajectories): completion time, time per agent, SSD bytes | made outside this repository |

Data: warm-start runs (`results/runs/relief_warm`, seeds 1-3; Drop All, Fixed KV Cap, vLLM-Metal seeds
1-2; `results/runs/relief_budget2`, seeds 1-2). Tables in the paper come from `benchmarks/pressure/metrics_table.py` and the reports made by
`scripts/figures.sh`.

To regenerate:

```
.venv/bin/python -m benchmarks.pressure.poster_figures      # writes results/reports/<UTC>_poster/
scripts/paper_figures.sh <folder with fig2_overview.*>      # copies them here under the paper's names
```
