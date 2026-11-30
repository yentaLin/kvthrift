# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L1: hog 3.0 GiB (idle), wired_limit=max_recommended, settled=True after 5.6 s at pressure 2

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2119.85 [2123.89] | 2033.87 | 86.05 | – | 4 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 87.91 [90.24] | 5.27 | 81.80 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 131.93 [137.70] | 30.74 | 100.88 | 0.000 | 0 | 209 | 1 |
| 256 | restore_after_hold | 5/5 | 90.42 [91.53] | 7.77 | 82.56 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 8305.80 [8311.47] | 8210.44 | 93.89 | – | 112 | 4 | 1 |
| 1024 | warm_page_cache | 5/5 | 106.58 [108.41] | 16.15 | 88.85 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 169.74 [175.48] | 56.73 | 113.04 | 0.000 | 0 | 202 | 1 |
| 1024 | restore_after_hold | 5/5 | 105.82 [107.20] | 16.44 | 89.09 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 16811.20 [16820.19] | 16707.25 | 103.95 | – | 268 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 127.32 [128.30] | 27.55 | 99.32 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 222.08 [225.46] | 95.56 | 121.92 | 0.000 | 0 | 201 | 1 |
| 2048 | restore_after_hold | 5/5 | 126.28 [135.01] | 28.26 | 98.07 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 24.11 | 16.07 | 23.44 |
| 1024 | 77.93 | 48.93 | 78.49 |
| 2048 | 132.04 | 75.70 | 133.12 |

KV bytes written: 872451390
Failures: none
