# Pressure calibration — mlx-community/Llama-3.2-1B-Instruct-4bit

wired_limit=max_recommended, staircase step 0.25 GiB, dwell 1.0 s, max 0.5 GiB; hog exit 0 ()

| hog GiB | pressure min/max | compressor growth MiB | swapout MiB/s | compression ratio |
|---|---|---|---|---|
| 0.25 | 2/2 | 94 | 0.00 | 3.56 |
| 0.50 | 2/2 | 211 | 0.00 | 3.52 |

Suggested: L1 = None GiB, L2 = 0.25 GiB (L1 = largest step at pressure 1, swapout below the settle limit, compressor +256 MiB; L2 = smallest step held at pressure 2)
