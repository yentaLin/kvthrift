# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

prefill_step=128, reps=2, warmup=1

Rows: 0 valid, 18 invalid, 0 unknown; 0 failed prep. Reasons: {'pressure': 18, 'swapin': 1}

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | raw read ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | recompute | 0/2 | – | – | – | – | – | – | – | 110.61 |
| 64 | warm_page_cache | 0/2 | – | – | – | – | – | – | – | 18.52 |
| 64 | recompute_last_logits | 0/2 | – | – | – | – | – | – | – | 95.16 |
| 128 | recompute | 0/2 | – | – | – | – | – | – | – | 198.55 |
| 128 | warm_page_cache | 0/2 | – | – | – | – | – | – | – | 19.63 |
| 128 | recompute_last_logits | 0/2 | – | – | – | – | – | – | – | 166.66 |
| 256 | recompute | 0/1 | – | – | – | – | – | – | – | 352.62 |
| 256 | warm_page_cache | 0/1 | – | – | – | – | – | – | – | 28.31 |
| 256 | recompute_last_logits | 0/1 | – | – | – | – | – | – | – | 308.13 |
| 512 | recompute | 0/1 | – | – | – | – | – | – | – | 634.18 |
| 512 | warm_page_cache | 0/1 | – | – | – | – | – | – | – | 21.75 |
| 512 | recompute_last_logits | 0/1 | – | – | – | – | – | – | – | 605.69 |

Mode order: shuffled per rep (meta.mode_orders). Thermal (recorded, not a validity rule): 0 rows above nominal at start or end; max {'thermal_pressure_start': 0, 'thermal_pressure_end': 0, 'thermal_state_start': 0, 'thermal_state_end': 0}

KV bytes written: 31468723
Assertions: all passed
