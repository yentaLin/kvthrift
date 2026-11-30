# H1 — mlx-community/Llama-3.1-8B-Instruct-4bit, wired 0, victim 4.0 GiB @ 64.0 MiB/s (reanalyzed)

| phase | s | touch p50 us | touch p99 us (median / p90) | touch max us | victim compressed max GiB | victim footprint min GiB | swapouts | decompressions/s | disk writes MiB | pressure max |
|---|---|---|---|---|---|---|---|---|---|---|
| idle | 20.0 | 1.08 | 10.7 / 28.5 | 481.3 | – | 4.20 | 0 | 1487 | 305 | 1 |
| load | 2.5 | 0.25 | 2.1 / 236.1 | 2259.5 | – | 4.21 | 0 | 1423 | 38 | 1 |
| infer | 70.2 | 6.19 | 14.2 / 28.6 | 4988.0 | – | 4.21 | 0 | 6034 | 362 | 2 |
| unloaded | 20.0 | 1.04 | 7.8 / 13.0 | 96.9 | – | 4.21 | 0 | 106 | 11 | 1 |

H1 criterion: {'rule': 'infer touch p99 (median over ticks) >= 2 x idle, and victim evicted (compressed + swapped) during infer >= 10 % of victim size', 'p99_ratio': 1.3288042209459774, 'swapped_gib': 0.0, 'p50_ratio': 5.713758079409049, 'p50_ratio_unloaded': 0.9616805170821793, 'decompression_rate_ratio': 4.057967876461183, 'evicted_gib': None, 'evicted_frac': None, 'holds': None, 'note': 'victim compressed bytes not recorded (run predates 2026-10-30): eviction not measured, criterion not evaluable'}
