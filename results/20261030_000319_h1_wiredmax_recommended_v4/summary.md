# H1 — mlx-community/Llama-3.1-8B-Instruct-4bit, wired max_recommended, victim 4.0 GiB @ 64.0 MiB/s (reanalyzed)

| phase | s | touch p50 us | touch p99 us (median / p90) | touch max us | victim compressed max GiB | victim footprint min GiB | swapouts | decompressions/s | disk writes MiB | pressure max |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | 20.0 | 0.62 | 1.6 / 19.4 | 659.1 | – | 4.21 | 0 | 1363 | 157 | 1 |
| load | 2.3 | 1.08 | 9.5 / 772.3 | 3205.5 | – | 4.21 | 0 | 3475 | 8 | 1 |
| infer | 70.5 | 11.06 | 22.4 / 39.1 | 6846.2 | – | 4.21 | 0 | 5635 | 208 | 2 |
| unloaded | 20.0 | 13.21 | 27.9 / 37.3 | 5816.8 | – | 4.21 | 0 | 3961 | 18 | 1 |

H1 criterion: {'rule': 'infer touch p99 (median over ticks) >= 2 x idle, and victim evicted (compressed + swapped) during infer >= 10 % of victim size', 'p99_ratio': 14.152146464646465, 'swapped_gib': 1.52587890625e-05, 'p50_ratio': 17.7, 'p50_ratio_unloaded': 21.1344, 'decompression_rate_ratio': 4.135243119371297, 'evicted_gib': None, 'evicted_frac': None, 'holds': None, 'note': 'victim compressed bytes not recorded (run predates 2026-10-30): eviction not measured, criterion not evaluable'}
