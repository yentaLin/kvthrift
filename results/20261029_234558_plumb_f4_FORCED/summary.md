# F4 — KV pages and the macOS compressor (mlx-community/Llama-3.2-1B-Instruct-4bit, N = 256)

## Offline, per 16 KiB page (libcompression)

| payload | algorithm | ratio | saved | incompressible pages | pages ≤ half |
|---|---|---|---|---|---|
| kv_fp16 | lz4 | 1.004 | 0.4% | 94.9% | 0.0% |
| kv_fp16 | lzfse | 1.067 | 6.3% | 0.0% | 0.0% |
| kv_fp16 | zlib | 1.082 | 7.6% | 0.0% | 0.0% |
| kv_q8 | lz4 | 1.013 | 1.3% | 93.8% | 0.0% |
| kv_q8 | lzfse | 1.068 | 6.4% | 0.0% | 0.0% |
| kv_q8 | zlib | 1.087 | 8.0% | 0.0% | 0.0% |
| random | lz4 | 1.000 | 0.0% | 100.0% | 0.0% |
| random | lzfse | 1.000 | 0.0% | 100.0% | 0.0% |
| random | zlib | 1.000 | 0.0% | 100.0% | 0.0% |

## Live, holder 0.1 GiB under a staircase to warning

| payload | live ratio | compressor pages + | swapout MiB | device writes MiB | holder footprint before → after GiB | pressure max | exit |
|---|---|---|---|---|---|---|---|
| kv_fp16 | – | -2485 | 0 | 0 | 0.12 → 0.12 | 2 | 0  |
| kv_q8 | – | -1851 | 0 | 0 | 0.12 → 0.12 | 2 | 0  |
| random | – | -3860 | 0 | 5 | 0.12 → 0.12 | 2 | 0  |

Live deltas are system-wide; compare each KV payload with the random control from the same run.
