# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Exploratory only; exclude from all conclusions.

> Swap-in rule: **record** — swap-ins in timed regions are covariates (swapins_delta), not violations.

prefill_step=2048, reps=2, warmup=1

Rows: 4 valid, 0 invalid, 0 unknown; 0 failed prep. Reasons: none

Statistics are over per-row values (valid + prep_ok rows); columns are not additive.

| N | condition | used/total | kv_ready ms med [p90] | e2e first token ms med [p90] | decode1 ms med | decode2 ms med | load_ret ms med | kv_eval ms med | raw read ms med | e2e med, all rows (not for conclusions) |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 2/2 | 350.05 [350.56] | 370.19 [371.45] | 20.14 | 15.40 | – | – | – | 370.19 |
| 256 | warm_page_cache | 2/2 | 2.54 [3.04] | 19.90 [20.47] | 17.36 | 15.76 | 0.53 | 2.01 | – | 19.90 |

Mode order: shuffled per rep (meta.mode_orders). Thermal (recorded, not a validity rule): 0 rows above nominal at start or end; max {'thermal_pressure_start': 0, 'thermal_pressure_end': 0, 'thermal_state_start': 0, 'thermal_state_end': 0}

KV bytes written: 8391478
Assertions: all passed
