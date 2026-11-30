# Pressure calibration — mlx-community/Llama-3.1-8B-Instruct-4bit

wired_limit=max_recommended, staircase step 0.5 GiB, dwell 5.0 s, max 12.0 GiB; hog exit 0 ()

| hog GiB | pressure min/max | compressor growth MiB | swapout MiB/s | compression ratio |
|---|---|---|---|---|
| 0.50 | 1/2 | -3101 | 17.50 | 2.81 |
| 1.00 | 1/2 | -2264 | 31.34 | 2.54 |
| 1.50 | 1/1 | -2246 | 0.00 | 2.49 |
| 2.00 | 1/1 | -2004 | 0.00 | 2.26 |
| 2.50 | 1/1 | -2009 | 0.00 | 2.26 |
| 3.00 | 1/1 | -2010 | 0.00 | 2.23 |
| 3.50 | 1/1 | -2018 | 0.00 | 2.23 |
| 4.00 | 1/1 | -2097 | 0.00 | 2.26 |
| 4.50 | 1/1 | -2099 | 0.00 | 2.26 |
| 5.00 | 1/1 | -2107 | 0.00 | 2.26 |
| 5.50 | 2/2 | 1176 | 74.45 | 1.79 |
| 6.00 | 2/2 | 1150 | 0.00 | 1.86 |

Suggested: L1 = None GiB, L2 = 5.5 GiB (L1 = largest step at pressure 1, swapout below the settle limit, compressor +256 MiB; L2 = smallest step held at pressure 2)
