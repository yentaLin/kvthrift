# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Smoke check only; exclude from all conclusions.

prefill_step=2048, reps=3, warmup=1

Rows: 23 valid, 1 invalid, 0 unknown. Reasons: {'swapin': 1}

| N | mode | valid/total | kv_ready ms median [min, max] (valid) | decode ms median (valid) | kv_ready ms median, all rows (not for conclusions) |
|---|---|---|---|---|---|
| 256 | recompute | 3/3 | 335.55 [334.78, 349.45] | 17.04 | 335.55 |
| 256 | warm | 3/3 | 1.77 [1.18, 1.85] | 17.72 | 1.77 |
| 256 | cold | 3/3 | 19.38 [18.07, 20.34] | 35.28 | 19.38 |
| 256 | recompute_postpurge | 2/3 | 361.28 [356.77, 365.78] | 18.27 | 365.78 |
| 1024 | recompute | 3/3 | 1345.94 [1341.17, 1347.65] | 22.76 | 1345.94 |
| 1024 | warm | 3/3 | 4.67 [2.48, 4.74] | 20.45 | 4.67 |
| 1024 | cold | 3/3 | 24.66 [21.40, 26.02] | 40.06 | 24.66 |
| 1024 | recompute_postpurge | 3/3 | 1369.44 [1361.04, 1370.02] | 26.47 | 1369.44 |

## Purge effect on recompute (weights evicted?)

| N | recompute median ms | after purge median ms | ratio |
|---|---|---|---|
| 256 | 335.55 | 361.28 | 1.077 |
| 1024 | 1345.94 | 1369.44 | 1.017 |

KV bytes written: 41948863
Assertions: all passed
