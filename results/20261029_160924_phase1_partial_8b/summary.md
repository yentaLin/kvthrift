# Phase 1 summary — mlx-community/Llama-3.1-8B-Instruct-4bit

> Swap-in rule: **record** — swap-ins in timed regions are covariates (swapins_delta), not violations.

prefill_step=2048, reps=5, warmup=1

Rows: 105 valid, 0 invalid, 0 unknown; 0 failed prep. Reasons: none

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | raw read ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2362.69 [2366.60] | 2462.63 [2467.65] | 100.95 | 93.14 | – | – | – | 2462.63 |
| 256 | warm_page_cache | 5/5 | 5.92 [7.08] | 101.98 [105.70] | 95.28 | 90.70 | 0.86 | 4.99 | – | 101.98 |
| 256 | cold_after_global_purge | 5/5 | 27.53 [33.52] | 148.12 [153.66] | 120.21 | 93.24 | 7.11 | 20.42 | – | 148.12 |
| 256 | recompute_after_global_purge | 5/5 | 2395.73 [2396.99] | 2496.59 [2500.57] | 103.10 | 90.67 | – | – | – | 2496.59 |
| 256 | partial_25pct_cold | 5/5 | 1826.19 [1833.41] | 1921.11 [1931.04] | 95.38 | 91.97 | 6.70 | 15.56 | – | 1921.11 |
| 256 | partial_50pct_cold | 5/5 | 1226.86 [1238.83] | 1325.83 [1333.64] | 96.43 | 95.06 | 7.25 | 11.50 | – | 1325.83 |
| 256 | partial_75pct_cold | 5/5 | 668.82 [673.62] | 764.29 [769.52] | 97.28 | 95.69 | 7.23 | 21.41 | – | 764.29 |
| 1024 | recompute | 5/5 | 9144.85 [9541.59] | 9241.17 [9650.01] | 96.32 | 82.98 | – | – | – | 9241.17 |
| 1024 | warm_page_cache | 5/5 | 16.77 [17.28] | 109.58 [118.34] | 92.95 | 79.46 | 0.59 | 16.18 | – | 109.58 |
| 1024 | cold_after_global_purge | 5/5 | 62.76 [64.03] | 187.62 [194.43] | 124.85 | 92.09 | 9.44 | 52.63 | – | 187.62 |
| 1024 | recompute_after_global_purge | 5/5 | 8614.32 [9582.47] | 8711.13 [9693.30] | 96.81 | 77.24 | – | – | – | 8711.13 |
| 1024 | partial_25pct_cold | 5/5 | 6721.43 [7261.90] | 6826.54 [7371.97] | 105.11 | 90.25 | 7.63 | 25.45 | – | 6826.54 |
| 1024 | partial_50pct_cold | 5/5 | 4880.37 [4894.23] | 4986.60 [5003.03] | 103.25 | 91.50 | 7.13 | 31.54 | – | 4986.60 |
| 1024 | partial_75pct_cold | 5/5 | 2490.94 [2502.21] | 2588.29 [2609.89] | 99.60 | 84.27 | 6.13 | 45.26 | – | 2588.29 |
| 2048 | recompute | 5/5 | 16227.42 [17026.58] | 16327.64 [17132.40] | 101.08 | 80.23 | – | – | – | 16327.64 |
| 2048 | warm_page_cache | 5/5 | 27.84 [33.22] | 122.22 [159.41] | 94.38 | 77.63 | 0.43 | 27.44 | – | 122.22 |
| 2048 | cold_after_global_purge | 5/5 | 94.68 [97.66] | 219.88 [223.66] | 125.92 | 80.89 | 5.89 | 89.26 | – | 219.88 |
| 2048 | recompute_after_global_purge | 5/5 | 16253.84 [16285.86] | 16353.97 [16386.82] | 102.32 | 79.87 | – | – | – | 16353.97 |
| 2048 | partial_25pct_cold | 5/5 | 12358.58 [12720.30] | 12461.46 [12821.67] | 101.82 | 80.66 | 6.97 | 29.36 | – | 12461.46 |
| 2048 | partial_50pct_cold | 5/5 | 8367.11 [9146.87] | 8472.36 [9253.01] | 102.24 | 79.56 | 6.76 | 47.82 | – | 8472.36 |
| 2048 | partial_75pct_cold | 5/5 | 4292.62 [4297.41] | 4395.28 [4398.89] | 102.44 | 82.06 | 6.66 | 69.59 | – | 4395.28 |

## Global purge effect on recompute

| N | metric | recompute median ms | after global purge median ms | ratio |
|---|---|---|---|---|
| 256 | kv_ready_ms | 2362.69 | 2395.73 | 1.014 |
| 256 | e2e_first_token_ms | 2462.63 | 2496.59 | 1.014 |
| 1024 | kv_ready_ms | 9144.85 | 8614.32 | 0.942 |
| 1024 | e2e_first_token_ms | 9241.17 | 8711.13 | 0.943 |
| 2048 | kv_ready_ms | 16227.42 | 16253.84 | 1.002 |
| 2048 | e2e_first_token_ms | 16327.64 | 16353.97 | 1.002 |

Mode order: shuffled per rep (meta.mode_orders). Thermal (recorded, not a validity rule): 0 rows above nominal at start or end; max {'thermal_pressure_start': 0, 'thermal_pressure_end': 0, 'thermal_state_start': 0, 'thermal_state_end': 0}

KV bytes written: 1090590570
Assertions: all passed
