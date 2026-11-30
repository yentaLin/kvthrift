# Phase 1c load — offload off

model mlx-community/Llama-3.1-8B-Instruct-4bit; SLO TTFT <= 2000 ms, TPOT <= 200 ms

| sessions/s | requests | errors | TTFT p50 / p90 / p99 ms | TPOT p50 / p99 ms | req/s | out tok/s | goodput |
|---|---|---|---|---|---|---|---|
| 0.05 | 18 | 0 | 3573.2 / 10194.3 / 17534.6 | 112.8 / 160.1 | 0.073 | 4.5 | 0.389 |
| 0.1 | 25 | 0 | 4044.6 / 20132.0 / 24348.3 | 167.0 / 383.5 | 0.129 | 7.6 | 0.240 |
| 0.2 | 74 | 0 | 7121.5 / 20755.9 / 28691.5 | 703.5 / 1509.1 | 0.214 | 13.1 | 0.095 |
