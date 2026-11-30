# H1 — mlx-community/Llama-3.2-1B-Instruct-4bit, wired max_recommended, victim 1.0 GiB @ 64.0 MiB/s

| phase | s | touch p99 us (median / p90 over ticks) | touch max us | victim footprint min GiB | swapouts | compressions | pressure max |
|---|---|---|---|---|---|---|---|
| idle | 5.0 | 11.1 / 55.1 | 9854.9 | 1.08 | 0 | 62060 | 2 |
| load | 1.4 | 1.4 / 107.7 | 3822.5 | 1.08 | 1208 | 218413 | 2 |
| infer | 15.3 | 25.6 / 115.5 | 9168.2 | 1.08 | 58264 | 252112 | 2 |
| unloaded | 5.0 | 25.1 / 62.6 | 2341.4 | 1.08 | 4164 | 6869 | 2 |

H1 criterion: {'rule': 'infer touch p99 (median over ticks) >= 2 x idle, and victim footprint lost >= 10 % of victim size (proxy)', 'p99_ratio': 2.303370786516854, 'footprint_lost_gib': 0.0, 'footprint_lost_frac': 0.0, 'holds': False}
