# Pressure calibration — mlx-community/Llama-3.1-8B-Instruct-4bit

wired_limit=max_recommended, staircase step 0.5 GiB, dwell 5.0 s, max 12.0 GiB; hog exit 0 ()

| hog GiB | pressure min/max | compressor growth MiB | swapout MiB/s | compression ratio |
|---|---|---|---|---|
| 0.50 | 1/1 | 29 | 0.00 | 2.27 |
| 1.00 | 1/1 | 1950 | 0.00 | 1.76 |
| 1.50 | 1/1 | 1945 | 0.00 | 1.75 |
| 2.00 | 1/1 | 1932 | 0.00 | 1.75 |
| 2.50 | 1/1 | 1929 | 0.00 | 1.75 |
| 3.00 | 1/1 | 3999 | 0.00 | 1.51 |
| 3.50 | 2/2 | 5655 | 3.54 | 1.46 |
| 4.00 | 2/2 | 5727 | 0.00 | 1.50 |

Suggested: L1 = 3.0 GiB, L2 = 3.5 GiB (L1 = largest step at pressure 1, swapout below the settle limit, compressor +256 MiB; L2 = smallest step held at pressure 2)
