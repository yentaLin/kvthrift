# Pressure run — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Exploratory only; exclude from all conclusions.

level P1: hog 1.0 GiB (idle), wired_limit=max_recommended, settled=True after 2.0 s at pressure 2

Rows: 12 valid, 0 invalid, 0 unknown. Reasons: none

Swap-ins and pressure are covariates here, not validity rules. Statistics over valid + prep_ok rows.

| N | condition | used/total | e2e ms med [p90] | kv_ready ms med | decode1 ms med | resident_before med | swapins med | pid pageins med | pressure max |
|---|---|---|---|---|---|---|---|---|---|
| 16 | recompute | 2/2 | 69.21 [69.48] | 54.36 | 14.84 | – | 0 | 0 | 2 |
| 16 | warm_page_cache | 2/2 | 19.12 [19.65] | 1.95 | 17.17 | 1.000 | 0 | 0 | 2 |
| 16 | restore_after_hold | 2/2 | 32.54 [33.34] | 2.24 | 30.30 | 1.000 | 0 | 0 | 2 |
| 64 | recompute | 2/2 | 108.87 [109.52] | 93.28 | 15.59 | – | 0 | 0 | 2 |
| 64 | warm_page_cache | 2/2 | 18.70 [19.87] | 1.78 | 16.92 | 1.000 | 0 | 0 | 2 |
| 64 | restore_after_hold | 2/2 | 19.64 [20.08] | 2.06 | 17.58 | 1.000 | 0 | 0 | 2 |

## recompute / restore (median e2e)

| N | warm | restore_natural |
|---|---|---|
| 16 | 3.62 | 2.13 |
| 64 | 5.82 | 5.54 |

KV bytes written: 5254042
Failures: none
