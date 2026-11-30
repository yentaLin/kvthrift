# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Preflight failed and the run was forced. Smoke check only; exclude from all conclusions.

prefill_step=2048, reps=2, warmup=1

Rows: 0 valid, 8 invalid, 0 unknown. Reasons: {'swapin': 1, 'pressure': 8}

| N | mode | valid/total | kv_ready ms median [min, max] (valid) | decode ms median (valid) | kv_ready ms median, all rows (not for conclusions) |
|---|---|---|---|---|---|
| 64 | recompute | 0/2 | – | – | 87.14 |
| 64 | warm | 0/2 | – | – | 0.72 |
| 256 | recompute | 0/2 | – | – | 332.03 |
| 256 | warm | 0/2 | – | – | 1.28 |

KV bytes written: 10491442
Assertions: all passed
