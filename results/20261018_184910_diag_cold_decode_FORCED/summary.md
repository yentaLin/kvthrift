# Cold-decode diagnostic — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Diagnostic only; exclude from conclusions.

Rows: {'valid': 9, 'invalid': 0, 'unknown': 0}. Medians over rows with validity == valid and prep_ok (count shown). Fault counts are this process only.

| N | mode | used/total | load_returned_ms | kv_eval_ms | kv_ready_ms | decode1_ms | decode2_ms | e2e_first_token_ms | kv_eval_majflt | decode1_majflt | decode1_minflt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 3/3 | – | – | 333.93 | 20.27 | 14.57 | 354.76 | 0.00 | 0.00 | 0.00 |
| 256 | warm | 3/3 | 0.58 | 1.54 | 2.12 | 16.62 | 14.03 | 18.73 | 0.00 | 0.00 | 1.00 |
| 256 | warm_idle | 3/3 | 0.88 | 1.53 | 2.37 | 19.47 | 14.64 | 22.37 | 0.00 | 0.00 | 1.00 |

Mapping probe: {'lazy_after_load': ['5'], 'after_eval': [], 'after_del': [], 'note': "fd number = open descriptor, 'txt' = memory-mapped, [] = not held"}
Assertions: all passed
