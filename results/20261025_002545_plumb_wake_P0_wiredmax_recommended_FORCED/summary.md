# Pressure run — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Exploratory only; exclude from all conclusions.

level P0: hog 0.0 GiB (idle), wired_limit=max_recommended, settled=True after 2.0 s at pressure 1

Rows: 18 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 16 | recompute | 3/3 | 68.95 [69.06] | 54.03 | 14.92 | – | 0 | 0 | 1 |
| 16 | warm_page_cache | 3/3 | 18.72 [18.72] | 1.54 | 17.12 | 1.000 | 0 | 0 | 1 |
| 16 | restore_after_hold | 3/3 | 19.29 [19.86] | 2.01 | 17.28 | 1.000 | 0 | 0 | 1 |
| 64 | recompute | 3/3 | 108.30 [108.84] | 93.02 | 15.31 | – | 0 | 0 | 1 |
| 64 | warm_page_cache | 3/3 | 18.22 [18.37] | 1.41 | 16.86 | 1.000 | 0 | 0 | 1 |
| 64 | restore_after_hold | 3/3 | 18.18 [19.53] | 1.79 | 16.39 | 1.000 | 0 | 0 | 1 |

## recompute / restore (median e2e)

| N | warm | restore_natural |
|---|---|---|
| 16 | 3.68 | 3.57 |
| 64 | 5.94 | 5.96 |

KV bytes written: 5254042
Failures: none
