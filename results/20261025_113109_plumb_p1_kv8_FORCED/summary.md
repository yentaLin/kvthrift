# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

prefill_step=2048, reps=2, warmup=1

Rows: 0 valid, 8 invalid, 0 unknown; 0 failed prep. Reasons: {'pressure': 8}

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | raw read ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|---|
| 64 | recompute | 0/2 | – | – | – | – | – | – | – | 112.11 |
| 64 | warm_page_cache | 0/2 | – | – | – | – | – | – | – | 20.19 |
| 256 | recompute | 0/2 | – | – | – | – | – | – | – | 370.24 |
| 256 | warm_page_cache | 0/2 | – | – | – | – | – | – | – | 19.34 |

Mode order: shuffled per rep (meta.mode_orders). Thermal (recorded, not a validity rule): 0 rows above nominal at start or end; max {'thermal_pressure_start': 0, 'thermal_pressure_end': 0, 'thermal_state_start': 0, 'thermal_state_end': 0}

KV bytes written: 5587286
Assertions: all passed
