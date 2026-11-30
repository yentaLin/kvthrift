# Pressure run — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Exploratory only; exclude from all conclusions.

level P0: hog 0.0 GiB (idle), wired_limit=max_recommended, settled=True after 2.0 s at pressure 2

Rows: 12 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 16 | recompute | 2/2 | 68.44 [68.57] | 54.19 | 14.25 | – | 0 | 0 | 2 |
| 16 | warm_page_cache | 2/2 | 18.09 [18.30] | 1.04 | 17.05 | 1.000 | 0 | 0 | 2 |
| 16 | restore_after_hold | 2/2 | 20.70 [21.41] | 1.27 | 19.43 | 1.000 | 0 | 0 | 2 |
| 64 | recompute | 2/2 | 110.93 [111.19] | 95.69 | 15.24 | – | 2 | 0 | 2 |
| 64 | warm_page_cache | 2/2 | 17.75 [18.23] | 1.07 | 16.68 | 1.000 | 0 | 0 | 2 |
| 64 | restore_after_hold | 2/2 | 17.43 [17.80] | 1.15 | 16.28 | 1.000 | 0 | 0 | 2 |

## recompute / restore (median e2e)

| N | warm | restore_natural |
|---|---|---|
| 16 | 3.78 | 3.31 |
| 64 | 6.25 | 6.36 |

KV bytes written: 5254042
Failures: none
