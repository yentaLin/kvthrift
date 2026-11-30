# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L0: hog 0.0 GiB (idle), wired_limit=max_recommended, settled=True after 6.5 s at pressure 1

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2050.45 [2054.07] | 1966.39 | 84.88 | – | 0 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 87.64 [88.71] | 6.40 | 78.98 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 122.53 [142.06] | 27.73 | 97.77 | 0.000 | 0 | 311 | 1 |
| 256 | restore_after_hold | 5/5 | 87.51 [88.25] | 8.31 | 78.73 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 8018.98 [8020.19] | 7926.80 | 92.49 | – | 32 | 4 | 1 |
| 1024 | warm_page_cache | 5/5 | 100.66 [103.96] | 15.89 | 85.55 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 169.96 [173.17] | 61.84 | 107.34 | 0.000 | 0 | 313 | 1 |
| 1024 | restore_after_hold | 5/5 | 101.50 [103.88] | 16.78 | 85.27 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 16226.63 [16230.60] | 16125.82 | 101.16 | – | 32 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 121.87 [122.91] | 26.54 | 94.06 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 221.54 [222.74] | 98.98 | 120.19 | 0.000 | 0 | 312 | 1 |
| 2048 | restore_after_hold | 5/5 | 122.47 [127.21] | 27.57 | 93.25 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 23.40 | 16.73 | 23.43 |
| 1024 | 79.66 | 47.18 | 79.00 |
| 2048 | 133.14 | 73.25 | 132.49 |

KV bytes written: 872451390
Failures: none
