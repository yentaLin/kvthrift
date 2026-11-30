# Pressure run — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Exploratory only; exclude from all conclusions.

level P1: hog 1.0 GiB (idle), wired_limit=max_recommended, settled=True after 2.0 s at pressure 2

Rows: 11 valid, 1 invalid, 0 unknown. Reasons: {'hog_not_holding': 1}

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 16 | recompute | 1/2 | 67.69 [67.69] | 53.38 | 14.32 | – | 0 | 0 | 2 |
| 16 | warm_page_cache | 2/2 | 17.41 [17.64] | 1.10 | 16.31 | 1.000 | 0 | 0 | 2 |
| 16 | restore_after_hold | 2/2 | 29.24 [30.51] | 1.63 | 27.61 | 1.000 | 0 | 0 | 2 |
| 64 | recompute | 2/2 | 107.00 [107.36] | 92.28 | 14.71 | – | 0 | 0 | 2 |
| 64 | warm_page_cache | 2/2 | 18.35 [18.87] | 1.20 | 17.15 | 1.000 | 0 | 0 | 2 |
| 64 | restore_after_hold | 2/2 | 18.40 [19.15] | 1.46 | 16.94 | 1.000 | 0 | 0 | 2 |

## recompute / restore (median e2e)

| N | warm | restore_natural |
|---|---|---|
| 16 | 3.89 | 2.31 |
| 64 | 5.83 | 5.82 |

KV bytes written: 5254042
Failures: none
