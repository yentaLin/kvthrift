# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L1: hog 3.0 GiB (idle), wired_limit=0, settled=True after 6.0 s at pressure 2

Rows: 60 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2493.37 [2500.26] | 2361.96 | 128.14 | – | 12 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 104.61 [105.57] | 4.50 | 99.30 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 135.87 [162.78] | 27.89 | 114.26 | 0.000 | 0 | 233 | 1 |
| 256 | restore_after_hold | 5/5 | 98.24 [104.89] | 4.86 | 93.81 | 1.000 | 0 | 0 | 1 |
| 1024 | recompute | 5/5 | 9686.40 [9689.70] | 9542.34 | 142.92 | – | 48 | 0 | 1 |
| 1024 | warm_page_cache | 5/5 | 111.24 [115.59] | 9.72 | 102.24 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 179.50 [196.03] | 56.08 | 123.42 | 0.000 | 0 | 220 | 1 |
| 1024 | restore_after_hold | 5/5 | 116.62 [121.22] | 12.97 | 103.59 | 1.000 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 19563.59 [19579.58] | 19411.42 | 152.18 | – | 158 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 134.97 [137.07] | 17.79 | 116.93 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 5/5 | 228.30 [237.42] | 95.56 | 131.96 | 0.000 | 0 | 207 | 1 |
| 2048 | restore_after_hold | 5/5 | 133.82 [138.25] | 21.36 | 112.54 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 23.83 | 18.35 | 25.38 |
| 1024 | 87.08 | 53.96 | 83.06 |
| 2048 | 144.95 | 85.69 | 146.19 |

KV bytes written: 872451390
Failures: none
