# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L0: hog 0.0 GiB (idle), wired_limit=0, settled=True after 25.7 s at pressure 2

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2492.25 [2514.23] | 2358.31 | 130.64 | – | 76 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 100.70 [105.21] | 4.33 | 95.02 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 146.63 [148.47] | 30.09 | 115.17 | 0.000 | 0 | 200 | 1 |
| 256 | restore_after_hold | 5/5 | 102.18 [103.76] | 5.08 | 94.81 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 9653.95 [9748.86] | 9511.98 | 140.83 | – | 166 | 4 | 1 |
| 1024 | warm_page_cache | 5/5 | 114.19 [123.04] | 11.28 | 105.36 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 191.44 [201.85] | 57.08 | 125.43 | 0.000 | 0 | 213 | 1 |
| 1024 | restore_after_hold | 5/5 | 118.76 [120.82] | 13.59 | 103.48 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 19174.32 [19605.92] | 19025.91 | 148.41 | – | 1578 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 137.14 [142.06] | 18.26 | 117.17 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 229.84 [240.09] | 90.37 | 141.41 | 0.000 | 0 | 211 | 1 |
| 2048 | restore_after_hold | 5/5 | 136.33 [140.71] | 21.44 | 113.26 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 24.75 | 17.00 | 24.39 |
| 1024 | 84.55 | 50.43 | 81.29 |
| 2048 | 139.81 | 83.42 | 140.65 |

KV bytes written: 872451390
Failures: none
