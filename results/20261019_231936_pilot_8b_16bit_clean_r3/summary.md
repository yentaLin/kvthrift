# Phase 1 summary — mlx-community/Llama-3.1-8B-Instruct-4bit

prefill_step=2048, reps=3, warmup=1

Rows: 24 valid, 0 invalid, 0 unknown; 0 failed prep. Reasons: none

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 3/3 | 1975.02 [2001.48] | 2102.00 [2120.27] | 116.86 | 72.91 | – | – | 2102.00 |
| 256 | warm_page_cache | 3/3 | 4.90 [4.91] | 85.39 [86.67] | 80.47 | 74.53 | 0.68 | 4.19 | 85.39 |
| 256 | cold_after_global_purge | 3/3 | 24.34 [25.20] | 124.28 [124.54] | 99.18 | 74.79 | 4.86 | 19.48 | 124.28 |
| 256 | recompute_after_global_purge | 3/3 | 1990.70 [1991.86] | 2108.51 [2120.70] | 122.56 | 73.01 | – | – | 2108.51 |
| 1024 | recompute | 3/3 | 7941.08 [7941.19] | 8072.58 [8075.41] | 131.84 | 73.27 | – | – | 8072.58 |
| 1024 | warm_page_cache | 3/3 | 8.66 [9.38] | 95.20 [95.91] | 86.52 | 73.90 | 0.41 | 8.17 | 95.20 |
| 1024 | cold_after_global_purge | 3/3 | 54.60 [54.72] | 157.60 [160.88] | 102.85 | 77.29 | 4.94 | 47.94 | 157.60 |
| 1024 | recompute_after_global_purge | 3/3 | 7947.68 [7948.73] | 8091.40 [8092.49] | 142.41 | 73.71 | – | – | 8091.40 |

## Global purge effect on recompute

| N | metric | recompute median ms | after global purge median ms | ratio |
|---|---|---|---|---|
| 256 | kv_ready_ms | 1975.02 | 1990.70 | 1.008 |
| 256 | e2e_first_token_ms | 2102.00 | 2108.51 | 1.003 |
| 1024 | kv_ready_ms | 7941.08 | 7947.68 | 1.001 |
| 1024 | e2e_first_token_ms | 8072.58 | 8091.40 | 1.002 |

KV bytes written: 167784135
Assertions: all passed
