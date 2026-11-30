# Phase 1 summary — mlx-community/Llama-3.1-8B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

prefill_step=2048, reps=3, warmup=1

Rows: 10 valid, 14 invalid, 0 unknown; 0 failed prep. Reasons: {'swapin': 14, 'pressure': 1}

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 0/3 | – | – | – | – | – | – | 2087.19 |
| 256 | warm_page_cache | 3/3 | 4.91 [5.18] | 84.10 [84.10] | 79.17 | 73.28 | 0.67 | 4.19 | 84.10 |
| 256 | cold_after_global_purge | 3/3 | 21.13 [27.77] | 122.59 [128.16] | 100.12 | 74.66 | 5.39 | 15.43 | 122.59 |
| 256 | recompute_after_global_purge | 0/3 | – | – | – | – | – | – | 2101.43 |
| 1024 | recompute | 0/3 | – | – | – | – | – | – | 8093.55 |
| 1024 | warm_page_cache | 1/3 | 11.25 [11.25] | 95.74 [95.74] | 84.49 | 74.10 | 0.52 | 10.73 | 95.74 |
| 1024 | cold_after_global_purge | 3/3 | 54.83 [57.17] | 157.89 [170.50] | 103.05 | 77.97 | 7.52 | 47.31 | 157.89 |
| 1024 | recompute_after_global_purge | 0/3 | – | – | – | – | – | – | 8101.71 |

## Global purge effect on recompute

| N | metric | recompute median ms | after global purge median ms | ratio |
|---|---|---|---|---|
| 256 | kv_ready_ms | – | – | – |
| 256 | e2e_first_token_ms | – | – | – |
| 1024 | kv_ready_ms | – | – | – |
| 1024 | e2e_first_token_ms | – | – | – |

KV bytes written: 167784135
Assertions: all passed
