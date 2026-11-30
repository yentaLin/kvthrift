# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L2: hog 4.5 GiB (idle), wired_limit=max_recommended, settled=True after 5.6 s at pressure 2

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2115.59 [2118.04] | 2030.63 | 86.32 | – | 76 | 0 | 2 |
| 256 | warm_page_cache | 5/5 | 86.84 [90.69] | 5.17 | 80.80 | 1.000 | 0 | 0 | 2 |
| 256 | cold_after_global_purge | 5/5 | 137.62 [139.28] | 30.94 | 106.82 | 0.000 | 0 | 210 | 2 |
| 256 | restore_after_hold | 5/5 | 90.49 [93.16] | 7.84 | 82.02 | 1.000 | 0 | 0 | 2 |
| 1024 | recompute | 5/5 | 8292.38 [8294.28] | 8198.56 | 93.26 | – | 384 | 0 | 2 |
| 1024 | warm_page_cache | 5/5 | 104.87 [106.90] | 15.95 | 88.64 | 1.000 | 0 | 0 | 2 |
| 1024 | cold_after_global_purge | 5/5 | 170.35 [187.51] | 57.98 | 116.89 | 0.000 | 0 | 200 | 2 |
| 1024 | restore_after_hold | 5/5 | 105.07 [110.26] | 15.87 | 88.96 | 1.000 | 0 | 0 | 2 |
| 2048 | recompute | 5/5 | 16792.95 [16927.68] | 16689.08 | 104.82 | – | 1352 | 0 | 2 |
| 2048 | warm_page_cache | 5/5 | 128.07 [128.90] | 27.90 | 100.05 | 1.000 | 0 | 0 | 2 |
| 2048 | cold_after_global_purge | 5/5 | 213.09 [229.43] | 93.93 | 124.08 | 0.000 | 0 | 227 | 2 |
| 2048 | restore_after_hold | 5/5 | 125.51 [159.09] | 27.65 | 97.77 | 1.000 | 0 | 0 | 2 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 24.36 | 15.37 | 23.38 |
| 1024 | 79.07 | 48.68 | 78.92 |
| 2048 | 131.12 | 78.81 | 133.80 |

KV bytes written: 872451390
Failures: none
