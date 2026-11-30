# H1 — mlx-community/Llama-3.1-8B-Instruct-4bit, wired 0, victim 4.0 GiB @ 64.0 MiB/s

| phase | s | touch p50 us | touch p99 us (median / p90) | touch max us | victim compressed max GiB | victim footprint min GiB | swapouts | decompressions/s | disk writes MiB | pressure max |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | 20.0 | 0.46 | 1.8 / 24.3 | 578.3 | 0.32 | 4.21 | 0 | 1878 | 265 | 1 |
| load | 3.1 | 1.31 | 10.1 / 580.3 | 56223.5 | 2.83 | 4.21 | 0 | 8455 | 39 | 2 |
| infer | 75.2 | 8.88 | 28.4 / 79.0 | 49110.5 | 3.69 | 4.21 | 36240 | 19244 | 1761 | 2 |
| unloaded | 20.0 | 13.46 | 30.7 / 38.1 | 224.0 | 1.75 | 4.21 | 0 | 4110 | 8 | 1 |

H1 criterion: {'rule': 'infer touch p99 (median over ticks) >= 2 x idle, and victim evicted (compressed + swapped) during infer >= 10 % of victim size', 'p99_ratio': 16.214285714285715, 'swapped_gib': 1.52587890625e-05, 'p50_ratio': 19.37772925764192, 'p50_ratio_unloaded': 29.38646288209607, 'decompression_rate_ratio': 10.248602344341098, 'compressed_gib': 3.59375, 'evicted_gib': 3.5937652587890625, 'evicted_frac': 0.8984413146972656, 'holds': True}
