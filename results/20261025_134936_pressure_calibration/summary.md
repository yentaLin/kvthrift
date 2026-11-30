# Pressure calibration — mlx-community/Llama-3.1-8B-Instruct-4bit

wired_limit=max_recommended, staircase step 0.5 GiB, dwell 5.0 s, max 12.0 GiB; hog exit 0 ()

| hog GiB | pressure min/max | compressor growth MiB | swapout MiB/s | compression ratio |
|---|---|---|---|---|
| 0.50 | 1/1 | 541 | 0.00 | 5.14 |
| 1.00 | 1/1 | 3937 | 0.00 | 2.27 |
| 1.50 | 1/1 | 3936 | 0.00 | 2.27 |
| 2.00 | 1/1 | 3937 | 0.00 | 2.27 |
| 2.50 | 1/1 | 3936 | 0.00 | 2.25 |
| 3.00 | 1/1 | 3936 | 0.00 | 2.25 |
| 3.50 | 1/1 | 4621 | 0.00 | 2.10 |
| 4.00 | 1/2 | 6920 | 0.00 | 1.83 |
| 4.50 | 2/2 | 7300 | 0.00 | 1.85 |
| 5.00 | 2/2 | 7451 | 1.16 | 1.89 |

Suggested: L1 = 3.5 GiB, L2 = 4.5 GiB (L1 = largest step at pressure 1, swapout below the settle limit, compressor +256 MiB; L2 = smallest step held at pressure 2)
