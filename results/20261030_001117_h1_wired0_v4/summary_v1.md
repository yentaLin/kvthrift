# H1 — mlx-community/Llama-3.1-8B-Instruct-4bit, wired 0, victim 4.0 GiB @ 64.0 MiB/s

| phase | s | touch p99 us (median / p90 over ticks) | touch max us | victim footprint min GiB | swapouts | compressions | disk writes MiB | pressure max |
|---|---|---|---|---|---|---|---|---|
| idle | 20.0 | 10.7 / 28.5 | 481.3 | 4.20 | 0 | 1188 | 305 | 1 |
| load | 2.5 | 2.1 / 236.1 | 2259.5 | 4.21 | 0 | 393299 | 38 | 1 |
| infer | 70.2 | 14.2 / 28.6 | 4988.0 | 4.21 | 0 | 158405 | 362 | 2 |
| unloaded | 20.0 | 7.8 / 13.0 | 96.9 | 4.21 | 0 | 0 | 11 | 1 |

H1 criterion: {'rule': 'infer touch p99 (median over ticks) >= 2 x idle, and victim footprint lost >= 10 % of victim size (proxy)', 'p99_ratio': 1.3288042209459774, 'footprint_lost_gib': 0.0, 'footprint_lost_frac': 0.0, 'holds': False}
