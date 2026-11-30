# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

prefill_step=2048, reps=1, warmup=1

Rows: 14 valid, 0 invalid, 0 unknown; 0 failed prep. Reasons: none

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|
| 16 | recompute | 1/1 | 50.65 [50.65] | 64.19 [64.19] | 13.54 | 13.37 | – | – | 64.19 |
| 16 | warm_page_cache | 1/1 | 0.97 [0.97] | 16.61 [16.61] | 15.64 | 13.49 | 0.35 | 0.62 | 16.61 |
| 64 | recompute | 1/1 | 87.45 [87.45] | 103.17 [103.17] | 15.72 | 13.51 | – | – | 103.17 |
| 64 | warm_page_cache | 1/1 | 0.81 [0.81] | 15.87 [15.87] | 15.06 | 13.50 | 0.26 | 0.55 | 15.87 |
| 128 | recompute | 1/1 | 172.11 [172.11] | 190.53 [190.53] | 18.42 | 14.35 | – | – | 190.53 |
| 128 | warm_page_cache | 1/1 | 1.62 [1.62] | 18.38 [18.38] | 16.76 | 14.00 | 0.58 | 1.04 | 18.38 |
| 256 | recompute | 1/1 | 334.85 [334.85] | 353.18 [353.18] | 18.32 | 14.97 | – | – | 353.18 |
| 256 | warm_page_cache | 1/1 | 2.08 [2.08] | 19.59 [19.59] | 17.51 | 14.08 | 0.58 | 1.49 | 19.59 |
| 512 | recompute | 1/1 | 665.95 [665.95] | 686.49 [686.49] | 20.54 | 14.74 | – | – | 686.49 |
| 512 | warm_page_cache | 1/1 | 2.82 [2.82] | 21.32 [21.32] | 18.50 | 14.32 | 0.51 | 2.31 | 21.32 |
| 1024 | recompute | 1/1 | 1339.69 [1339.69] | 1365.29 [1365.29] | 25.60 | 15.30 | – | – | 1365.29 |
| 1024 | warm_page_cache | 1/1 | 4.71 [4.71] | 25.36 [25.36] | 20.65 | 14.63 | 0.52 | 4.20 | 25.36 |
| 2048 | recompute | 1/1 | 2751.21 [2751.21] | 2788.54 [2788.54] | 37.34 | 15.65 | – | – | 2788.54 |
| 2048 | warm_page_cache | 1/1 | 7.30 [7.30] | 31.57 [31.57] | 24.26 | 15.07 | 0.43 | 6.87 | 31.57 |

KV bytes written: 132664992
Assertions: all passed
