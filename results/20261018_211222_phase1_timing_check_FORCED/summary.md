# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

prefill_step=2048, reps=3, warmup=1

Rows: 0 valid, 12 invalid, 0 unknown; 0 failed prep. Reasons: {'pressure': 12, 'swapin': 1}

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 0/3 | – | – | – | – | – | – | 354.22 |
| 256 | warm_page_cache | 0/3 | – | – | – | – | – | – | 19.83 |
| 1024 | recompute | 0/3 | – | – | – | – | – | – | 1364.74 |
| 1024 | warm_page_cache | 0/3 | – | – | – | – | – | – | 25.67 |

KV bytes written: 41948863
Assertions: all passed
