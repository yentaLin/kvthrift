# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L0: hog 0.0 GiB (idle), wired_limit=max_recommended, settled=True after 7.1 s at pressure 1

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2469.61 [2471.63] | 2368.77 | 99.34 | – | 0 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 104.52 [109.85] | 5.18 | 98.29 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 140.94 [148.66] | 26.98 | 114.43 | 0.000 | 0 | 225 | 1 |
| 256 | restore_after_hold | 5/5 | 102.88 [104.38] | 7.75 | 93.75 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 9657.20 [9670.93] | 9545.81 | 106.65 | – | 0 | 0 | 1 |
| 1024 | warm_page_cache | 5/5 | 121.66 [122.98] | 16.33 | 102.44 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 182.10 [193.28] | 62.26 | 124.18 | 0.000 | 0 | 209 | 1 |
| 1024 | restore_after_hold | 5/5 | 116.20 [129.05] | 15.77 | 101.13 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 19423.33 [19584.72] | 19303.24 | 116.52 | – | 0 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 144.62 [146.04] | 27.87 | 115.08 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 232.17 [243.64] | 97.80 | 136.77 | 0.000 | 0 | 219 | 1 |
| 2048 | restore_after_hold | 5/5 | 142.59 [147.82] | 28.50 | 113.45 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 23.63 | 17.52 | 24.01 |
| 1024 | 79.38 | 53.03 | 83.11 |
| 2048 | 134.30 | 83.66 | 136.21 |

KV bytes written: 872451390
Failures: none
