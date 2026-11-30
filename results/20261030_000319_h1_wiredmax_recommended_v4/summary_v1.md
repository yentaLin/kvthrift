# H1 — mlx-community/Llama-3.1-8B-Instruct-4bit, wired max_recommended, victim 4.0 GiB @ 64.0 MiB/s

| phase | s | touch p99 us (median / p90 over ticks) | touch max us | victim footprint min GiB | swapouts | compressions | disk writes MiB | pressure max |
|---|---|---|---|---|---|---|---|---|
| idle | 20.0 | 1.6 / 19.4 | 659.1 | 4.21 | 0 | 15236 | 157 | 1 |
| load | 2.3 | 9.5 / 772.3 | 3205.5 | 4.21 | 0 | 314021 | 8 | 1 |
| infer | 70.5 | 22.4 / 39.1 | 6846.2 | 4.21 | 0 | 359976 | 208 | 2 |
| unloaded | 20.0 | 27.9 / 37.3 | 5816.8 | 4.21 | 0 | 10890 | 18 | 1 |

H1 criterion: {'rule': 'infer touch p99 (median over ticks) >= 2 x idle, and victim footprint lost >= 10 % of victim size (proxy)', 'p99_ratio': 14.152146464646465, 'footprint_lost_gib': 1.52587890625e-05, 'footprint_lost_frac': 3.814697265625e-06, 'holds': False}
