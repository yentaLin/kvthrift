# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L2: hog 3.0 GiB (idle), wired_limit=max_recommended, settled=True after 5.0 s at pressure 2

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2473.51 [2473.87] | 2371.92 | 97.60 | – | 20 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 104.78 [105.49] | 5.89 | 99.28 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 144.55 [156.24] | 33.08 | 113.07 | 0.000 | 0 | 224 | 1 |
| 256 | restore_after_hold | 5/5 | 102.59 [105.68] | 7.26 | 94.91 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 9688.64 [9692.69] | 9580.39 | 107.66 | – | 384 | 0 | 1 |
| 1024 | warm_page_cache | 5/5 | 119.42 [124.69] | 16.73 | 103.19 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 177.89 [185.88] | 56.59 | 126.02 | 0.000 | 0 | 203 | 1 |
| 1024 | restore_after_hold | 5/5 | 120.03 [121.34] | 17.09 | 103.08 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 19612.00 [19618.65] | 19491.98 | 119.05 | – | 707 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 147.08 [148.10] | 29.61 | 117.79 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 235.48 [245.86] | 101.00 | 140.28 | 0.000 | 0 | 204 | 1 |
| 2048 | restore_after_hold | 5/5 | 143.89 [155.62] | 28.58 | 114.79 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 23.61 | 17.11 | 24.11 |
| 1024 | 81.13 | 54.46 | 80.72 |
| 2048 | 133.34 | 83.29 | 136.30 |

KV bytes written: 872451390
Failures: none
