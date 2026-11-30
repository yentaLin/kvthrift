# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L0: hog 0.0 GiB (idle), wired_limit=0, settled=True after 5.0 s at pressure 1

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2490.82 [2502.57] | 2361.87 | 128.95 | – | 0 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 101.37 [104.91] | 4.56 | 96.81 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 140.03 [144.95] | 28.03 | 112.33 | 0.000 | 0 | 211 | 1 |
| 256 | restore_after_hold | 5/5 | 100.39 [103.25] | 5.00 | 93.64 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 9687.53 [9692.98] | 9542.61 | 140.60 | – | 94 | 4 | 1 |
| 1024 | warm_page_cache | 5/5 | 110.70 [116.87] | 8.94 | 101.76 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 178.03 [179.31] | 59.16 | 120.42 | 0.000 | 0 | 211 | 1 |
| 1024 | restore_after_hold | 5/5 | 114.19 [124.99] | 13.16 | 102.08 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 19535.29 [19559.97] | 19379.67 | 145.34 | – | 40 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 134.76 [138.30] | 18.49 | 116.13 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 223.56 [238.68] | 90.62 | 136.18 | 0.000 | 0 | 204 | 1 |
| 2048 | restore_after_hold | 5/5 | 136.75 [138.51] | 21.43 | 114.92 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 24.57 | 17.79 | 24.81 |
| 1024 | 87.51 | 54.42 | 84.84 |
| 2048 | 144.97 | 87.38 | 142.85 |

KV bytes written: 872451390
Failures: none
