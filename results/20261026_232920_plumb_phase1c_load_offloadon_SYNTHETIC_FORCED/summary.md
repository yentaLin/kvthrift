# Phase 1c load — offload on (SYNTHETIC, plumbing only)

model mlx-community/Llama-3.1-8B-Instruct-4bit; SLO TTFT <= 2000 ms, TPOT <= 200 ms

| sessions/s | requests | errors | TTFT p50 / p90 / p99 ms | TPOT p50 / p99 ms | req/s | out tok/s | goodput |
|---|---|---|---|---|---|---|---|
| 5.0 | 7 | 0 | 26.0 / 28.7 / 29.1 | 12.6 / 13.1 | 4.356 | 13.1 | 1.000 |
| 10.0 | 44 | 0 | 27.1 / 28.8 / 29.8 | 12.2 / 13.0 | 27.715 | 83.1 | 1.000 |
