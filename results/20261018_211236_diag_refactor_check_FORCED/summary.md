# Cold-decode diagnostic — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Diagnostic only; exclude from conclusions.

Rows: {'valid': 0, 'invalid': 6, 'unknown': 0}. Medians over rows with validity == valid and prep_ok (count shown). Fault counts are this process only.

| N | mode | used/total | load_returned_ms | kv_eval_ms | kv_ready_ms | decode1_ms | decode2_ms | e2e_first_token_ms | kv_eval_majflt | decode1_majflt | decode1_minflt |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 256 | recompute | 0/2 | – | – | – | – | – | – | – | – | – |
| 256 | warm | 0/2 | – | – | – | – | – | – | – | – | – |
| 256 | warm_idle | 0/2 | – | – | – | – | – | – | – | – | – |

Mapping probe: {'lazy_after_load': ['5'], 'after_eval': [], 'after_del': [], 'note': "fd number = open descriptor, 'txt' = memory-mapped, [] = not held"}
Assertions: all passed
