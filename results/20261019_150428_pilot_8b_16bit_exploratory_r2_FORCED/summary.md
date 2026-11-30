# Phase 1 summary — mlx-community/Llama-3.1-8B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

prefill_step=2048, reps=3, warmup=1

Rows: 7 valid, 17 invalid, 0 unknown; 0 failed prep. Reasons: {'swapin': 14, 'pressure': 8}

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 0/3 | – | – | – | – | – | – | 2133.48 |
| 256 | warm_page_cache | 3/3 | 4.02 [4.12] | 86.37 [94.88] | 82.55 | 77.96 | 0.55 | 3.48 | 86.37 |
| 256 | cold_after_global_purge | 2/3 | 29.62 [31.63] | 139.59 [139.81] | 109.97 | 84.14 | 7.18 | 22.45 | 139.86 |
| 256 | recompute_after_global_purge | 0/3 | – | – | – | – | – | – | 2128.27 |
| 1024 | recompute | 0/3 | – | – | – | – | – | – | 9570.46 |
| 1024 | warm_page_cache | 1/3 | 9.61 [9.61] | 96.23 [96.23] | 86.62 | 75.88 | 0.48 | 9.13 | 102.59 |
| 1024 | cold_after_global_purge | 1/3 | 54.96 [54.96] | 175.53 [175.53] | 120.57 | 79.56 | 5.51 | 49.45 | 180.81 |
| 1024 | recompute_after_global_purge | 0/3 | – | – | – | – | – | – | 8212.30 |

## Global purge effect on recompute

| N | metric | recompute median ms | after global purge median ms | ratio |
|---|---|---|---|---|
| 256 | kv_ready_ms | – | – | – |
| 256 | e2e_first_token_ms | – | – | – |
| 1024 | kv_ready_ms | – | – | – |
| 1024 | e2e_first_token_ms | – | – | – |

KV bytes written: 167784135
Assertions: all passed
