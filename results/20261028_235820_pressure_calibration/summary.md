# Pressure calibration — mlx-community/Llama-3.1-8B-Instruct-4bit

wired_limit=max_recommended, staircase step 0.5 GiB, dwell 5.0 s, max 12.0 GiB; hog exit 0 ()

| hog GiB | pressure min/max | compressor growth MiB | swapout MiB/s | compression ratio |
|---|---|---|---|---|
| 0.50 | 1/1 | 103 | 0.00 | 1.94 |
| 1.00 | 1/1 | 3096 | 0.00 | 1.51 |
| 1.50 | 1/1 | 3093 | 0.00 | 1.51 |
| 2.00 | 1/1 | 3090 | 0.00 | 1.51 |
| 2.50 | 1/1 | 3088 | 0.00 | 1.51 |
| 3.00 | 2/2 | 4341 | 0.00 | 1.45 |
| 3.50 | 2/2 | 5053 | 0.00 | 1.47 |

Suggested: L1 = 2.5 GiB, L2 = 3.0 GiB (L1 = largest step at pressure 1, swapout below the settle limit, compressor +256 MiB; L2 = smallest step held at pressure 2)
