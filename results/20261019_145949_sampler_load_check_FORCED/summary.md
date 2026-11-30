# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

prefill_step=2048, reps=2, warmup=1

Rows: 3 valid, 1 invalid, 0 unknown; 0 failed prep. Reasons: {'swapin': 1}

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 1/2 | 337.49 [337.49] | 356.51 [356.51] | 19.02 | 17.49 | – | – | 356.10 |
| 256 | warm_page_cache | 2/2 | 2.19 [2.25] | 19.98 [20.26] | 17.79 | 15.12 | 0.56 | 1.62 | 19.98 |

KV bytes written: 8391478
Assertions: all passed
