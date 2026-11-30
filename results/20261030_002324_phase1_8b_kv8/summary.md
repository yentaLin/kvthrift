# Phase 1 summary — mlx-community/Llama-3.1-8B-Instruct-4bit

> Swap-in rule: **record** — swap-ins in timed regions are covariates (swapins_delta), not violations.

prefill_step=2048, reps=5, warmup=1

Rows: 75 valid, 0 invalid, 0 unknown; 0 failed prep. Reasons: none

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | raw read ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 1971.79 [1971.97] | 2057.72 [2058.95] | 86.48 | 80.88 | – | – | – | 2057.72 |
| 256 | warm_page_cache | 5/5 | 6.23 [7.50] | 85.07 [91.83] | 80.04 | 75.01 | 1.55 | 4.68 | – | 85.07 |
| 256 | cold_after_global_purge | 5/5 | 29.85 [30.98] | 126.03 [126.71] | 95.69 | 79.64 | 5.34 | 24.48 | – | 126.03 |
| 256 | recompute_after_global_purge | 5/5 | 1989.24 [1991.09] | 2077.87 [2079.53] | 88.12 | 79.13 | – | – | – | 2077.87 |
| 256 | recompute_last_logits | 5/5 | 1842.03 [1842.72] | 1928.81 [1931.88] | 86.37 | 80.03 | – | – | – | 1928.81 |
| 1024 | recompute | 5/5 | 7946.50 [7949.45] | 8037.62 [8039.95] | 92.07 | 81.89 | – | – | – | 8037.62 |
| 1024 | warm_page_cache | 5/5 | 11.98 [15.18] | 98.91 [100.62] | 85.38 | 77.85 | 1.45 | 10.56 | – | 98.91 |
| 1024 | cold_after_global_purge | 5/5 | 38.26 [42.81] | 139.60 [151.32] | 101.34 | 80.78 | 5.27 | 33.06 | – | 139.60 |
| 1024 | recompute_after_global_purge | 5/5 | 7959.96 [7963.11] | 8056.52 [8060.11] | 96.55 | 81.11 | – | – | – | 8056.52 |
| 1024 | recompute_last_logits | 5/5 | 7417.05 [7418.59] | 7510.42 [7511.46] | 93.14 | 81.37 | – | – | – | 7510.42 |
| 2048 | recompute | 5/5 | 16161.32 [16162.68] | 16258.65 [16260.03] | 97.27 | 82.91 | – | – | – | 16258.65 |
| 2048 | warm_page_cache | 5/5 | 17.76 [18.40] | 106.85 [111.08] | 89.10 | 79.55 | 1.23 | 16.57 | – | 106.85 |
| 2048 | cold_after_global_purge | 5/5 | 63.75 [67.26] | 173.20 [182.63] | 107.75 | 82.29 | 6.70 | 57.69 | – | 173.20 |
| 2048 | recompute_after_global_purge | 5/5 | 16175.41 [16183.00] | 16277.20 [16283.26] | 101.05 | 83.63 | – | – | – | 16277.20 |
| 2048 | recompute_last_logits | 5/5 | 15089.97 [15102.52] | 15188.43 [15198.07] | 97.67 | 82.43 | – | – | – | 15188.43 |

## Global purge effect on recompute

| N | metric | recompute median ms | after global purge median ms | ratio |
|---|---|---|---|---|
| 256 | kv_ready_ms | 1971.79 | 1989.24 | 1.009 |
| 256 | e2e_first_token_ms | 2057.72 | 2077.87 | 1.010 |
| 1024 | kv_ready_ms | 7946.50 | 7959.96 | 1.002 |
| 1024 | e2e_first_token_ms | 8037.62 | 8056.52 | 1.002 |
| 2048 | kv_ready_ms | 16161.32 | 16175.41 | 1.001 |
| 2048 | e2e_first_token_ms | 16258.65 | 16277.20 | 1.001 |

Mode order: shuffled per rep (meta.mode_orders). Thermal (recorded, not a validity rule): 0 rows above nominal at start or end; max {'thermal_pressure_start': 0, 'thermal_pressure_end': 0, 'thermal_state_start': 0, 'thermal_state_end': 0}

KV bytes written: 231788094
Assertions: all passed
