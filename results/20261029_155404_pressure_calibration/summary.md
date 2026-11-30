# Pressure calibration — mlx-community/Llama-3.1-8B-Instruct-4bit

wired_limit=0, staircase step 0.5 GiB, dwell 5.0 s, max 12.0 GiB; hog exit 0 ()

| hog GiB | pressure min/max | compressor growth MiB | swapout MiB/s | compression ratio |
|---|---|---|---|---|
| 0.50 | 1/1 | 745 | 0.00 | 1.55 |
| 1.00 | 2/2 | 1101 | 0.00 | 1.52 |
| 1.50 | 2/2 | 1017 | 0.00 | 1.51 |

Suggested: L1 = 0.5 GiB, L2 = 1.0 GiB (L1 = largest step at pressure 1, swapout below the settle limit, compressor +256 MiB; L2 = smallest step held at pressure 2)
