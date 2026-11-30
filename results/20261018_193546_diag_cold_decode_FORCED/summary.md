# Cold-decode diagnostic — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Diagnostic only; exclude from conclusions.

Rows: {'valid': 12, 'invalid': 0, 'unknown': 0}. Medians over rows with validity == valid and prep_ok (count shown). Fault counts are this process only.

| N | mode | used/total | load_returned_ms | kv_eval_ms | kv_ready_ms | decode1_ms | decode2_ms | e2e_first_token_ms | kv_eval_majflt | decode1_majflt | decode1_minflt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 3/3 | – | – | 337.23 | 18.92 | 15.37 | 356.15 | 1.00 | 0.00 | 6.00 |
| 256 | warm | 3/3 | 0.76 | 1.67 | 2.20 | 18.54 | 15.81 | 21.78 | 0.00 | 0.00 | 2.00 |
| 256 | cold | 3/3 | 4.58 | 16.39 | 20.75 | 31.34 | 14.51 | 54.12 | 17.00 | 105.00 | 177.00 |
| 256 | warm_idle | 3/3 | 0.79 | 1.73 | 2.51 | 20.54 | 15.99 | 23.55 | 0.00 | 0.00 | 5.00 |

Mapping probe: {'lazy_after_load': ['5'], 'after_eval': [], 'after_del': [], 'note': "fd number = open descriptor, 'txt' = memory-mapped, [] = not held"}
Assertions: all passed
