# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

prefill_step=2048, reps=2, warmup=1

Rows: 21 valid, 3 invalid, 0 unknown; 0 failed prep. Reasons: {'swapin': 3}

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | raw read ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|---|
| 16 | recompute | 2/2 | 54.47 [54.77] | 68.71 [68.86] | 14.24 | 14.36 | – | – | – | 68.71 |
| 16 | warm_page_cache | 2/2 | 1.04 [1.25] | 17.28 [18.04] | 16.24 | 14.18 | 0.32 | 0.72 | – | 17.28 |
| 16 | partial_25pct_warm | 0/0 | – | – | – | – | – | – | – | – |
| 16 | partial_50pct_warm | 0/0 | – | – | – | – | – | – | – | – |
| 16 | partial_75pct_warm | 0/0 | – | – | – | – | – | – | – | – |
| 256 | recompute | 2/2 | 352.97 [353.03] | 373.66 [373.72] | 20.69 | 16.15 | – | – | – | 373.66 |
| 256 | warm_page_cache | 2/2 | 3.42 [3.67] | 20.62 [20.66] | 17.20 | 15.24 | 0.60 | 2.82 | – | 20.62 |
| 256 | partial_25pct_warm | 2/2 | 268.22 [268.44] | 288.32 [288.42] | 20.10 | 15.90 | 0.49 | 1.93 | – | 288.32 |
| 256 | partial_50pct_warm | 2/2 | 186.08 [186.34] | 204.49 [205.40] | 18.41 | 15.83 | 0.52 | 1.77 | – | 204.49 |
| 256 | partial_75pct_warm | 2/2 | 99.38 [99.59] | 114.90 [115.13] | 15.52 | 15.20 | 0.42 | 1.74 | – | 114.90 |
| 1024 | recompute | 1/2 | 1408.11 [1408.11] | 1431.11 [1431.11] | 23.00 | 16.20 | – | – | – | 1432.20 |
| 1024 | warm_page_cache | 2/2 | 5.75 [5.90] | 24.82 [25.14] | 19.07 | 15.42 | 0.46 | 5.29 | – | 24.82 |
| 1024 | partial_25pct_warm | 1/2 | 1069.47 [1069.47] | 1091.67 [1091.67] | 22.20 | 15.98 | 0.49 | 3.06 | – | 1092.46 |
| 1024 | partial_50pct_warm | 2/2 | 725.26 [725.73] | 747.63 [747.70] | 22.37 | 16.00 | 0.60 | 2.88 | – | 747.63 |
| 1024 | partial_75pct_warm | 1/2 | 372.74 [372.74] | 394.63 [394.63] | 21.89 | 16.33 | 0.50 | 4.50 | – | 393.14 |

Mode order: shuffled per rep (meta.mode_orders). Thermal (recorded, not a validity rule): 0 rows above nominal at start or end; max {'thermal_pressure_start': 0, 'thermal_pressure_end': 0, 'thermal_state_start': 0, 'thermal_state_end': 0}

KV bytes written: 105407702
Assertions: all passed
