# Phase 1c load — offload on

model mlx-community/Llama-3.1-8B-Instruct-4bit; SLO TTFT <= 2000 ms, TPOT <= 200 ms

| sessions/s | requests | errors | TTFT p50 / p90 / p99 ms | TPOT p50 / p99 ms | req/s | out tok/s | goodput |
|---|---|---|---|---|---|---|---|
| 0.05 | 18 | 0 | 3733.2 / 11415.1 / 12108.4 | 131.9 / 252.8 | 0.071 | 4.3 | 0.389 |
| 0.1 | 25 | 0 | 3915.7 / 17668.0 / 21939.4 | 192.9 / 515.5 | 0.128 | 7.5 | 0.240 |
| 0.2 | 74 | 0 | 6475.1 / 19957.0 / 27901.7 | 676.6 / 1985.4 | 0.214 | 13.2 | 0.122 |
