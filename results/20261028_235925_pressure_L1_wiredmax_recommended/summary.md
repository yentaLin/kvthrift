# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L1: hog 2.5 GiB (idle), wired_limit=max_recommended, settled=True after 14.1 s at pressure 2

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2454.74 [2472.94] | 2356.57 | 98.17 | – | 0 | 0 | 2 |
| 256 | warm_page_cache | 5/5 | 100.60 [106.77] | 5.66 | 94.94 | 1.000 | 0 | 0 | 2 |
| 256 | cold_after_global_purge | 5/5 | 131.34 [144.40] | 24.27 | 109.73 | 0.000 | 0 | 216 | 2 |
| 256 | restore_after_hold | 5/5 | 102.52 [103.84] | 7.74 | 94.45 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 9614.68 [9617.69] | 9506.98 | 106.60 | – | 176 | 0 | 2 |
| 1024 | warm_page_cache | 5/5 | 120.60 [123.38] | 16.07 | 102.09 | 1.000 | 0 | 0 | 2 |
| 1024 | cold_after_global_purge | 5/5 | 189.59 [211.44] | 61.98 | 128.13 | 0.000 | 0 | 213 | 2 |
| 1024 | restore_after_hold | 5/5 | 118.40 [128.19] | 15.93 | 100.46 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 19462.25 [19477.92] | 19343.48 | 118.77 | – | 215 | 0 | 2 |
| 2048 | warm_page_cache | 5/5 | 145.82 [147.63] | 28.65 | 115.62 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 229.15 [231.46] | 92.08 | 137.82 | 0.000 | 0 | 205 | 1 |
| 2048 | restore_after_hold | 5/5 | 139.97 [172.07] | 28.67 | 111.30 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 24.40 | 18.69 | 23.94 |
| 1024 | 79.72 | 50.71 | 81.21 |
| 2048 | 133.47 | 84.93 | 139.04 |

KV bytes written: 872451390
Failures: none
