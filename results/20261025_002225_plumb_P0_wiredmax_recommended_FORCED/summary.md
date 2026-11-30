# Pressure run — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Exploratory only; exclude from all conclusions.

level P0: hog 0.0 GiB (idle), wired_limit=max_recommended, settled=True after 2.0 s at pressure 2

Rows: 12 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 16 | recompute | 2/2 | 69.31 [69.60] | 54.08 | 15.22 | – | 0 | 0 | 2 |
| 16 | warm_page_cache | 2/2 | 18.82 [19.22] | 1.65 | 17.18 | 1.000 | 0 | 0 | 2 |
| 16 | restore_after_hold | 2/2 | 42.94 [51.03] | 2.30 | 40.64 | 1.000 | 0 | 0 | 2 |
| 64 | recompute | 2/2 | 108.50 [108.54] | 92.92 | 15.58 | – | 0 | 0 | 2 |
| 64 | warm_page_cache | 2/2 | 18.40 [19.45] | 1.48 | 16.92 | 1.000 | 0 | 0 | 2 |
| 64 | restore_after_hold | 2/2 | 19.20 [19.57] | 1.81 | 17.39 | 1.000 | 0 | 0 | 2 |

## recompute / restore (median e2e)

| N | warm | restore_natural |
|---|---|---|
| 16 | 3.68 | 1.61 |
| 64 | 5.90 | 5.65 |

KV bytes written: 5254042
Failures: none
