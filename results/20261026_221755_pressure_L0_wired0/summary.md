# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L0: hog 0.0 GiB (idle), wired_limit=0, settled=True after 6.0 s at pressure 1

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2146.13 [2148.13] | 2029.96 | 115.20 | – | 0 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 85.92 [90.62] | 4.65 | 81.04 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 126.53 [138.66] | 28.59 | 99.87 | 0.000 | 0 | 213 | 1 |
| 256 | restore_after_hold | 5/5 | 87.58 [90.73] | 4.35 | 83.07 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 8333.01 [8335.81] | 8193.39 | 137.85 | – | 0 | 0 | 1 |
| 1024 | warm_page_cache | 5/5 | 99.51 [106.70] | 9.34 | 90.35 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 173.62 [182.58] | 59.98 | 119.25 | 0.000 | 0 | 224 | 1 |
| 1024 | restore_after_hold | 5/5 | 102.36 [102.95] | 12.55 | 89.81 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 16810.77 [16829.92] | 16664.21 | 146.55 | – | 0 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 118.59 [121.94] | 18.31 | 101.20 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 222.11 [224.97] | 94.66 | 127.83 | 0.000 | 0 | 206 | 1 |
| 2048 | restore_after_hold | 5/5 | 119.15 [121.16] | 20.53 | 98.70 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 24.98 | 16.96 | 24.50 |
| 1024 | 83.74 | 47.99 | 81.41 |
| 2048 | 141.75 | 75.69 | 141.09 |

KV bytes written: 872451390
Failures: none
