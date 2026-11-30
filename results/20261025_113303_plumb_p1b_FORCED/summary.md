# Phase 1b summary — mlx-community/Llama-3.2-1B-Instruct-4bit

> **RUN CLASS: FORCED.** Exploratory only.

block_tokens=16, reps=2. Rows: 0 valid, 80 invalid, 0 unknown.

## Writes (one per row)

| N | layout | blocks/chunk | write mode | files | MB | write ms | diskio written MB | resident after |
|---|---|---|---|---|---|---|---|---|
| 256 | single | 1 | buffered | 1 | 8.4 | 4.80 | 8.4 | 1.000 |
| 256 | single | 1 | nocache_fsync | 1 | 8.4 | 21.51 | 8.4 | 0.000 |
| 256 | single | 16 | buffered | 1 | 8.4 | 2.53 | 8.4 | 1.000 |
| 256 | single | 16 | nocache_fsync | 1 | 8.4 | 16.70 | 8.4 | 0.000 |
| 256 | per_chunk | 1 | buffered | 16 | 8.4 | 13.75 | 8.4 | 1.000 |
| 256 | per_chunk | 1 | nocache_fsync | 16 | 8.4 | 108.09 | 8.4 | 0.000 |
| 256 | per_chunk | 16 | buffered | 1 | 8.4 | 1.94 | 8.4 | 1.000 |
| 256 | per_chunk | 16 | nocache_fsync | 1 | 8.4 | 13.58 | 8.4 | 0.000 |
| 1024 | single | 1 | buffered | 1 | 33.6 | 26.29 | 33.6 | 1.000 |
| 1024 | single | 1 | nocache_fsync | 1 | 33.6 | 61.04 | 33.6 | 0.000 |
| 1024 | single | 16 | buffered | 1 | 33.6 | 17.41 | 33.6 | 1.000 |
| 1024 | single | 16 | nocache_fsync | 1 | 33.6 | 39.04 | 33.6 | 0.000 |
| 1024 | per_chunk | 1 | buffered | 64 | 33.6 | 33.87 | 33.6 | 1.000 |
| 1024 | per_chunk | 1 | nocache_fsync | 64 | 33.6 | 447.80 | 33.6 | 0.000 |
| 1024 | per_chunk | 16 | buffered | 4 | 33.6 | 8.32 | 33.6 | 1.000 |
| 1024 | per_chunk | 16 | nocache_fsync | 4 | 33.6 | 47.37 | 33.6 | 0.000 |

## Reads (valid + prep_ok rows)

| N | layout | blocks/chunk | state | threads | order | used/total | io ms med | assemble ms med | kv_ready ms med | e2e ms med [p90] |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | per_chunk | 1 | paged_warm | 1 | seq | 0/2 | – | – | – | – |
| 256 | per_chunk | 1 | paged_warm | 1 | shuffled | 0/2 | – | – | – | – |
| 256 | per_chunk | 1 | paged_warm | 4 | seq | 0/2 | – | – | – | – |
| 256 | per_chunk | 1 | paged_warm | 4 | shuffled | 0/2 | – | – | – | – |
| 256 | per_chunk | 16 | paged_warm | 1 | seq | 0/2 | – | – | – | – |
| 256 | per_chunk | 16 | paged_warm | 1 | shuffled | 0/2 | – | – | – | – |
| 256 | per_chunk | 16 | paged_warm | 4 | seq | 0/2 | – | – | – | – |
| 256 | per_chunk | 16 | paged_warm | 4 | shuffled | 0/2 | – | – | – | – |
| 256 | single | 1 | paged_warm | 1 | seq | 0/2 | – | – | – | – |
| 256 | single | 1 | paged_warm | 1 | shuffled | 0/2 | – | – | – | – |
| 256 | single | 1 | paged_warm | 4 | seq | 0/2 | – | – | – | – |
| 256 | single | 1 | paged_warm | 4 | shuffled | 0/2 | – | – | – | – |
| 256 | single | 16 | paged_warm | 1 | seq | 0/2 | – | – | – | – |
| 256 | single | 16 | paged_warm | 1 | shuffled | 0/2 | – | – | – | – |
| 256 | single | 16 | paged_warm | 4 | seq | 0/2 | – | – | – | – |
| 256 | single | 16 | paged_warm | 4 | shuffled | 0/2 | – | – | – | – |
| 1024 | per_chunk | 1 | paged_warm | 1 | seq | 0/2 | – | – | – | – |
| 1024 | per_chunk | 1 | paged_warm | 1 | shuffled | 0/2 | – | – | – | – |
| 1024 | per_chunk | 1 | paged_warm | 4 | seq | 0/2 | – | – | – | – |
| 1024 | per_chunk | 1 | paged_warm | 4 | shuffled | 0/2 | – | – | – | – |
| 1024 | per_chunk | 16 | paged_warm | 1 | seq | 0/2 | – | – | – | – |
| 1024 | per_chunk | 16 | paged_warm | 1 | shuffled | 0/2 | – | – | – | – |
| 1024 | per_chunk | 16 | paged_warm | 4 | seq | 0/2 | – | – | – | – |
| 1024 | per_chunk | 16 | paged_warm | 4 | shuffled | 0/2 | – | – | – | – |
| 1024 | single | 1 | paged_warm | 1 | seq | 0/2 | – | – | – | – |
| 1024 | single | 1 | paged_warm | 1 | shuffled | 0/2 | – | – | – | – |
| 1024 | single | 1 | paged_warm | 4 | seq | 0/2 | – | – | – | – |
| 1024 | single | 1 | paged_warm | 4 | shuffled | 0/2 | – | – | – | – |
| 1024 | single | 16 | paged_warm | 1 | seq | 0/2 | – | – | – | – |
| 1024 | single | 16 | paged_warm | 1 | shuffled | 0/2 | – | – | – | – |
| 1024 | single | 16 | paged_warm | 4 | seq | 0/2 | – | – | – | – |
| 1024 | single | 16 | paged_warm | 4 | shuffled | 0/2 | – | – | – | – |

KV bytes written: 335544320
Assertions: all passed
