# Phase 1 summary — mlx-community/Llama-3.2-1B-Instruct-4bit

prefill_step=2048, reps=5, warmup=1

| N | mode | valid/total | kv_ready ms median [min, max] | decode ms median |
|---|---|---|---|---|
| 256 | recompute | 5/5 | 335.97 [335.24, 337.58] | 19.58 |
| 256 | warm | 5/5 | 1.80 [1.18, 2.36] | 18.28 |
| 1024 | recompute | 5/5 | 1360.33 [1358.16, 1372.55] | 27.09 |
| 1024 | warm | 5/5 | 3.33 [3.22, 4.99] | 23.14 |

KV bytes written: 41948863
Assertions: all passed
