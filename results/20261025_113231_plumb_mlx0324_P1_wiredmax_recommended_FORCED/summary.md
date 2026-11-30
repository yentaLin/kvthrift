# Pressure run — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Exploratory only; exclude from all conclusions.

level P1: hog 1.0 GiB (idle), wired_limit=max_recommended, settled=True after 2.5 s at pressure 2

Rows: 12 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 16 | recompute | 2/2 | 73.68 [77.30] | 57.64 | 16.04 | – | 0 | 0 | 2 |
| 16 | warm_page_cache | 2/2 | 17.35 [17.45] | 1.24 | 16.10 | 1.000 | 0 | 0 | 2 |
| 16 | restore_after_hold | 2/2 | 17.92 [17.92] | 1.04 | 16.88 | 1.000 | 0 | 0 | 2 |
| 64 | recompute | 2/2 | 109.01 [109.09] | 94.02 | 14.99 | – | 0 | 0 | 2 |
| 64 | warm_page_cache | 2/2 | 18.48 [18.93] | 1.35 | 17.13 | 1.000 | 0 | 0 | 2 |
| 64 | restore_after_hold | 2/2 | 18.88 [20.02] | 1.03 | 17.84 | 1.000 | 0 | 0 | 2 |

## recompute / restore (median e2e)

| N | warm | restore_natural |
|---|---|---|
| 16 | 4.25 | 4.11 |
| 64 | 5.90 | 5.77 |

KV bytes written: 5254042
Failures: none
