# F4 — KV pages and the macOS compressor (mlx-community/Llama-3.1-8B-Instruct-4bit, N = 2048)

## Offline, per 16 KiB page (libcompression)

| payload | algorithm | ratio | saved | incompressible pages | pages ≤ half |
|---|---|---|---|---|---|
| kv_fp16 | lz4 | 1.001 | 0.1% | 98.2% | 0.0% |
| kv_fp16 | lzfse | 1.064 | 6.0% | 0.0% | 0.0% |
| kv_fp16 | zlib | 1.079 | 7.3% | 0.0% | 0.0% |
| kv_q8 | lz4 | 1.005 | 0.5% | 96.9% | 0.0% |
| kv_q8 | lzfse | 1.058 | 5.5% | 0.0% | 0.0% |
| kv_q8 | zlib | 1.077 | 7.1% | 0.0% | 0.0% |
| random | lz4 | 1.000 | 0.0% | 100.0% | 0.0% |
| random | lzfse | 1.000 | 0.0% | 100.0% | 0.0% |
| random | zlib | 1.000 | 0.0% | 100.0% | 0.0% |

## Live, holder 2.0 GiB under a staircase to warning

| payload | live ratio | compressor pages + | swapout MiB | device writes MiB | holder footprint before → after GiB | pressure max | exit |
|---|---|---|---|---|---|---|---|
| kv_fp16 | 1.30 | 235251 | 29 | 51 | 2.26 → 2.26 | 2 | 0  |
| kv_q8 | 3.06 | 13896 | 589 | 601 | 2.15 → 2.15 | 2 | 0  |
| random | 1.72 | 62065 | 785 | 791 | 2.26 → 2.26 | 2 | 0  |

Live deltas are system-wide; compare each KV payload with the random control from the same run.
