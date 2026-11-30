# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L2: hog 3.5 GiB (idle), wired_limit=max_recommended, settled=True after 6.0 s at pressure 2

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2117.81 [2149.10] | 2031.72 | 86.13 | – | 16 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 91.30 [94.34] | 6.45 | 83.89 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 142.15 [152.33] | 33.27 | 108.88 | 0.000 | 0 | 220 | 1 |
| 256 | restore_after_hold | 5/5 | 91.76 [97.33] | 7.26 | 83.47 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 8297.12 [8407.51] | 8203.61 | 94.73 | – | 296 | 4 | 1 |
| 1024 | warm_page_cache | 5/5 | 107.24 [112.80] | 16.99 | 89.02 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 177.38 [181.41] | 62.22 | 115.26 | 0.000 | 0 | 202 | 1 |
| 1024 | restore_after_hold | 5/5 | 104.55 [107.13] | 14.91 | 89.63 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 16788.66 [16962.38] | 16684.55 | 104.47 | – | 755 | 4 | 1 |
| 2048 | warm_page_cache | 5/5 | 128.68 [131.46] | 28.39 | 99.25 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 231.28 [238.96] | 106.96 | 127.61 | 0.000 | 4 | 202 | 1 |
| 2048 | restore_after_hold | 5/5 | 130.52 [131.37] | 28.86 | 98.02 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 23.20 | 14.90 | 23.08 |
| 1024 | 77.37 | 46.78 | 79.36 |
| 2048 | 130.46 | 72.59 | 128.63 |

KV bytes written: 872451390
Failures: none
