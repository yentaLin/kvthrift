# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L1: hog 0.5 GiB (idle), wired_limit=0, settled=True after 5.5 s at pressure 1

Rows: 46 valid, 0 invalid, 1 unknown. Reasons: {'hog_not_bracketing': 1}

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 4/4 | 2489.15 [2757.38] | 2359.51 | 129.63 | – | 2 | 0 | 2 |
| 256 | warm_page_cache | 3/3 | 103.35 [117.87] | 4.49 | 98.86 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 4/4 | 146.63 [168.73] | 26.17 | 117.34 | 0.000 | 0 | 206 | 2 |
| 256 | restore_after_hold | 4/4 | 102.29 [190.77] | 7.60 | 94.69 | 0.759 | 0 | 0 | 1 |
| 1024 | recompute | 3/4 | 9684.16 [9751.65] | 9539.06 | 145.10 | – | 52 | 0 | 2 |
| 1024 | warm_page_cache | 4/4 | 117.38 [207.23] | 11.14 | 106.24 | 1.000 | 0 | 0 | 2 |
| 1024 | cold_after_global_purge | 4/4 | 185.16 [246.70] | 55.36 | 129.88 | 0.000 | 0 | 200 | 2 |
| 1024 | restore_after_hold | 4/4 | 120.06 [305.29] | 16.47 | 103.83 | 0.940 | 0 | 0 | 2 |
| 2048 | recompute | 4/4 | 19578.14 [34061.94] | 19418.61 | 159.52 | – | 98 | 2 | 4 |
| 2048 | warm_page_cache | 4/4 | 138.56 [142.18] | 19.38 | 119.75 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 4/4 | 230.92 [232.71] | 93.49 | 137.39 | 0.000 | 0 | 200 | 1 |
| 2048 | restore_after_hold | 4/4 | 138.25 [358.71] | 22.88 | 115.88 | 0.970 | 0 | 0 | 4 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 24.08 | 16.98 | 24.33 |
| 1024 | 82.50 | 52.30 | 80.66 |
| 2048 | 141.30 | 84.78 | 141.61 |

KV bytes written: 872451390
Failures: aborted: hog exited mid-run: {'t_ns': 932190741541, 'state': 'release', 'target_bytes': 0, 'allocated_bytes': 0, 'touched_bytes': 0, 'footprint': 79480192, 'pressure_level': 2, 'swap_used': 7208239104, 'swapouts_since_start_bytes': 10247012352, 'compressor_pages': 430299, 'uncompressed_in_compressor_pages': 1160267, 'pid_pageins': 1317, 'touch_pages': None, 'touch_ms': None, 'touch_p50_us': None, 'touch_p99_us': None, 'touch_max_us': None, 'reason': 'swapout'}
