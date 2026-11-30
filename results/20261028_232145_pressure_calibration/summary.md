# Pressure calibration — mlx-community/Llama-3.1-8B-Instruct-4bit

wired_limit=0, staircase step 0.5 GiB, dwell 5.0 s, max 12.0 GiB; hog exit 0 ()

| hog GiB | pressure min/max | compressor growth MiB | swapout MiB/s | compression ratio |
|---|---|---|---|---|
| 0.50 | 1/1 | 1861 | 0.00 | 1.70 |
| 1.00 | 1/1 | 2822 | 0.00 | 1.59 |
| 1.50 | 1/1 | 2818 | 0.00 | 1.59 |
| 2.00 | 1/1 | 2818 | 0.00 | 1.59 |
| 2.50 | 1/1 | 2818 | 0.00 | 1.59 |
| 3.00 | 1/1 | 3076 | 0.00 | 1.60 |
| 3.50 | 2/2 | 4814 | 0.00 | 1.51 |
| 4.00 | 2/2 | 5024 | 0.00 | 1.56 |

Suggested: L1 = 3.0 GiB, L2 = 3.5 GiB (L1 = largest step at pressure 1, swapout below the settle limit, compressor +256 MiB; L2 = smallest step held at pressure 2)
