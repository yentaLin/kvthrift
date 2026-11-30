# Pressure run — mlx-community/Llama-3.1-8B-Instruct-4bit

level L2: hog 3.5 GiB (idle), wired_limit=0, settled=True after 5.0 s at pressure 2

Rows: 57 valid, 0 invalid, 1 unknown. Reasons: {'sampler_gap': 1, 'hog_not_bracketing': 1}

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 5/5 | 2511.63 [2513.30] | 2382.71 | 127.90 | – | 172 | 0 | 1 |
| 256 | warm_page_cache | 5/5 | 113.52 [129.74] | 4.86 | 110.62 | 1.000 | 0 | 0 | 1 |
| 256 | cold_after_global_purge | 5/5 | 146.28 [156.91] | 27.84 | 118.29 | 0.000 | 0 | 203 | 1 |
| 256 | restore_after_hold | 5/5 | 101.97 [112.78] | 8.10 | 94.87 | 0.519 | 0 | 0 | 1 |
| 1024 | recompute | 4/5 | 9767.29 [9892.41] | 9625.68 | 141.61 | – | 348 | 2 | 4 |
| 1024 | warm_page_cache | 4/4 | 115.86 [119.91] | 9.48 | 105.83 | 1.000 | 0 | 0 | 1 |
| 1024 | cold_after_global_purge | 5/5 | 188.02 [204.48] | 53.48 | 134.54 | 0.000 | 0 | 191 | 1 |
| 1024 | restore_after_hold | 5/5 | 119.40 [132.16] | 14.87 | 105.83 | 0.880 | 0 | 0 | 1 |
| 2048 | recompute | 5/5 | 19720.25 [19850.85] | 19566.00 | 154.25 | – | 210 | 0 | 1 |
| 2048 | warm_page_cache | 5/5 | 145.49 [153.35] | 21.42 | 121.89 | 1.000 | 0 | 0 | 1 |
| 2048 | cold_after_global_purge | 4/4 | 236.60 [240.82] | 95.42 | 141.76 | 0.000 | 0 | 198 | 1 |
| 2048 | restore_after_hold | 5/5 | 157.59 [186.56] | 27.80 | 118.68 | 0.940 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | cold | restore_natural |
|---|---|---|---|
| 256 | 22.12 | 17.17 | 24.63 |
| 1024 | 84.30 | 51.95 | 81.80 |
| 2048 | 135.54 | 83.35 | 125.14 |

KV bytes written: 872451390
Failures: aborted: hog exited mid-run: {'t_ns': 2154732607833, 'state': 'release', 'target_bytes': 0, 'allocated_bytes': 0, 'touched_bytes': 0, 'footprint': 79381760, 'pressure_level': 2, 'swap_used': 5784600576, 'swapouts_since_start_bytes': 3675848704, 'compressor_pages': 442510, 'uncompressed_in_compressor_pages': 1035288, 'pid_pageins': 922, 'touch_pages': None, 'touch_ms': None, 'touch_p50_us': None, 'touch_p99_us': None, 'touch_max_us': None, 'reason': 'critical'}
