# H1 — mlx-community/Llama-3.1-8B-Instruct-4bit, wired max_recommended, victim 4.0 GiB @ 64.0 MiB/s

| phase | s | touch p50 us | touch p99 us (median / p90) | touch max us | victim compressed max GiB | victim footprint min GiB | swapouts | decompressions/s | disk writes MiB | pressure max |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | 20.0 | 1.12 | 24.0 / 40.7 | 209.0 | 0.66 | 4.21 | 0 | 1993 | 24 | 1 |
| load | 2.6 | 0.58 | 8.7 / 36.7 | 2549.0 | 2.21 | 4.21 | 0 | 2454 | 11 | 1 |
| infer | 70.1 | 9.21 | 18.4 / 28.9 | 3997.1 | 2.71 | 4.21 | 0 | 3683 | 39 | 1 |
| unloaded | 20.0 | 1.04 | 9.8 / 13.1 | 47.4 | 0.20 | 4.21 | 0 | 131 | 3 | 1 |

H1 criterion: {'rule': 'infer touch p99 (median over ticks) >= 2 x idle, and victim evicted (compressed + swapped) during infer >= 10 % of victim size', 'p99_ratio': 0.7662955085699987, 'swapped_gib': 0.0, 'p50_ratio': 8.184888888888889, 'p50_ratio_unloaded': 0.9262222222222223, 'decompression_rate_ratio': 1.8481957326577725, 'compressed_gib': 2.55108642578125, 'evicted_gib': 2.55108642578125, 'evicted_frac': 0.6377716064453125, 'holds': False}
