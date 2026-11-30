# Controlled-pressure analysis

Inputs: `20261025_132532_pressure_L0_wiredmax_recommended`, `20261026_224919_pressure_L1_wiredmax_recommended`, `20261026_225845_pressure_L2_wiredmax_recommended`, `20261026_223344_pressure_L2_wiredmax_recommended`, `20261025_134128_pressure_L0_wired0`, `20261026_221755_pressure_L0_wired0`

Models: mlx-community/Llama-3.1-8B-Instruct-4bit. Unsettled runs: none

Statistics over rows with validity == valid and prep_ok. Swap-ins and pressure are covariates in these runs; system counters are not attributed to a process.

## Per condition

| wired | hog GiB | level | N | mode | used/total | e2e med ms | kv_ready med ms | decode1 med ms | resident_before med | swapins med (system) | pageins med (process) | pressure max |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.0 | L0 | 256 | cold | 10/10 | 135.16 | 29.64 | 105.92 | 0.00 | 0.00 | 210.50 | 1 |
| 0 | 0.0 | L0 | 256 | recompute | 10/10 | 2146.45 | 2030.02 | 115.95 | – | 0.00 | 0.00 | 1 |
| 0 | 0.0 | L0 | 256 | restore_natural | 10/10 | 87.63 | 4.85 | 83.26 | 1.00 | 0.00 | 0.00 | 1 |
| 0 | 0.0 | L0 | 256 | warm | 10/10 | 87.73 | 4.49 | 82.90 | 1.00 | 0.00 | 0.00 | 1 |
| 0 | 0.0 | L0 | 1024 | cold | 10/10 | 177.78 | 58.53 | 120.30 | 0.00 | 0.00 | 219.00 | 1 |
| 0 | 0.0 | L0 | 1024 | recompute | 10/10 | 8333.73 | 8195.94 | 138.52 | – | 16.00 | 2.00 | 1 |
| 0 | 0.0 | L0 | 1024 | restore_natural | 10/10 | 102.56 | 12.91 | 89.85 | 1.00 | 0.00 | 0.00 | 1 |
| 0 | 0.0 | L0 | 1024 | warm | 10/10 | 100.37 | 10.01 | 91.12 | 1.00 | 0.00 | 0.00 | 1 |
| 0 | 0.0 | L0 | 2048 | cold | 10/10 | 226.34 | 91.92 | 132.25 | 0.00 | 0.00 | 206.00 | 1 |
| 0 | 0.0 | L0 | 2048 | recompute | 10/10 | 16819.18 | 16671.55 | 146.81 | – | 24.00 | 0.00 | 1 |
| 0 | 0.0 | L0 | 2048 | restore_natural | 10/10 | 119.78 | 21.20 | 98.83 | 1.00 | 0.00 | 0.00 | 1 |
| 0 | 0.0 | L0 | 2048 | warm | 10/10 | 121.69 | 18.29 | 102.41 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 0.0 | L0 | 256 | cold | 5/5 | 122.53 | 27.73 | 97.77 | 0.00 | 0.00 | 311.00 | 1 |
| max_recommended | 0.0 | L0 | 256 | recompute | 5/5 | 2050.45 | 1966.39 | 84.88 | – | 0.00 | 0.00 | 1 |
| max_recommended | 0.0 | L0 | 256 | restore_natural | 5/5 | 87.51 | 8.31 | 78.73 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 0.0 | L0 | 256 | warm | 5/5 | 87.64 | 6.40 | 78.98 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 0.0 | L0 | 1024 | cold | 5/5 | 169.96 | 61.84 | 107.34 | 0.00 | 0.00 | 313.00 | 1 |
| max_recommended | 0.0 | L0 | 1024 | recompute | 5/5 | 8018.98 | 7926.80 | 92.49 | – | 32.00 | 4.00 | 1 |
| max_recommended | 0.0 | L0 | 1024 | restore_natural | 5/5 | 101.50 | 16.78 | 85.27 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 0.0 | L0 | 1024 | warm | 5/5 | 100.66 | 15.89 | 85.55 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 0.0 | L0 | 2048 | cold | 5/5 | 221.54 | 98.98 | 120.19 | 0.00 | 0.00 | 312.00 | 1 |
| max_recommended | 0.0 | L0 | 2048 | recompute | 5/5 | 16226.63 | 16125.82 | 101.16 | – | 32.00 | 0.00 | 1 |
| max_recommended | 0.0 | L0 | 2048 | restore_natural | 5/5 | 122.47 | 27.57 | 93.25 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 0.0 | L0 | 2048 | warm | 5/5 | 121.87 | 26.54 | 94.06 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.0 | L1 | 256 | cold | 5/5 | 131.93 | 30.74 | 100.88 | 0.00 | 0.00 | 209.00 | 1 |
| max_recommended | 3.0 | L1 | 256 | recompute | 5/5 | 2119.85 | 2033.87 | 86.05 | – | 4.00 | 0.00 | 1 |
| max_recommended | 3.0 | L1 | 256 | restore_natural | 5/5 | 90.42 | 7.77 | 82.56 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.0 | L1 | 256 | warm | 5/5 | 87.91 | 5.27 | 81.80 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.0 | L1 | 1024 | cold | 5/5 | 169.74 | 56.73 | 113.04 | 0.00 | 0.00 | 202.00 | 1 |
| max_recommended | 3.0 | L1 | 1024 | recompute | 5/5 | 8305.80 | 8210.44 | 93.89 | – | 112.00 | 4.00 | 1 |
| max_recommended | 3.0 | L1 | 1024 | restore_natural | 5/5 | 105.82 | 16.44 | 89.09 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.0 | L1 | 1024 | warm | 5/5 | 106.58 | 16.15 | 88.85 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.0 | L1 | 2048 | cold | 5/5 | 222.08 | 95.56 | 121.92 | 0.00 | 0.00 | 201.00 | 1 |
| max_recommended | 3.0 | L1 | 2048 | recompute | 5/5 | 16811.20 | 16707.25 | 103.95 | – | 268.00 | 0.00 | 1 |
| max_recommended | 3.0 | L1 | 2048 | restore_natural | 5/5 | 126.28 | 28.26 | 98.07 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.0 | L1 | 2048 | warm | 5/5 | 127.32 | 27.55 | 99.32 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.5 | L2 | 256 | cold | 5/5 | 142.15 | 33.27 | 108.88 | 0.00 | 0.00 | 220.00 | 1 |
| max_recommended | 3.5 | L2 | 256 | recompute | 5/5 | 2117.81 | 2031.72 | 86.13 | – | 16.00 | 0.00 | 1 |
| max_recommended | 3.5 | L2 | 256 | restore_natural | 5/5 | 91.76 | 7.26 | 83.47 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.5 | L2 | 256 | warm | 5/5 | 91.30 | 6.45 | 83.89 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.5 | L2 | 1024 | cold | 5/5 | 177.38 | 62.22 | 115.26 | 0.00 | 0.00 | 202.00 | 1 |
| max_recommended | 3.5 | L2 | 1024 | recompute | 5/5 | 8297.12 | 8203.61 | 94.73 | – | 296.00 | 4.00 | 1 |
| max_recommended | 3.5 | L2 | 1024 | restore_natural | 5/5 | 104.55 | 14.91 | 89.63 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.5 | L2 | 1024 | warm | 5/5 | 107.24 | 16.99 | 89.02 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.5 | L2 | 2048 | cold | 5/5 | 231.28 | 106.96 | 127.61 | 0.00 | 4.00 | 202.00 | 1 |
| max_recommended | 3.5 | L2 | 2048 | recompute | 5/5 | 16788.66 | 16684.55 | 104.47 | – | 755.00 | 4.00 | 1 |
| max_recommended | 3.5 | L2 | 2048 | restore_natural | 5/5 | 130.52 | 28.86 | 98.02 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 3.5 | L2 | 2048 | warm | 5/5 | 128.68 | 28.39 | 99.25 | 1.00 | 0.00 | 0.00 | 1 |
| max_recommended | 4.5 | L2 | 256 | cold | 5/5 | 137.62 | 30.94 | 106.82 | 0.00 | 0.00 | 210.00 | 2 |
| max_recommended | 4.5 | L2 | 256 | recompute | 5/5 | 2115.59 | 2030.63 | 86.32 | – | 76.00 | 0.00 | 2 |
| max_recommended | 4.5 | L2 | 256 | restore_natural | 5/5 | 90.49 | 7.84 | 82.02 | 1.00 | 0.00 | 0.00 | 2 |
| max_recommended | 4.5 | L2 | 256 | warm | 5/5 | 86.84 | 5.17 | 80.80 | 1.00 | 0.00 | 0.00 | 2 |
| max_recommended | 4.5 | L2 | 1024 | cold | 5/5 | 170.35 | 57.98 | 116.89 | 0.00 | 0.00 | 200.00 | 2 |
| max_recommended | 4.5 | L2 | 1024 | recompute | 5/5 | 8292.38 | 8198.56 | 93.26 | – | 384.00 | 0.00 | 2 |
| max_recommended | 4.5 | L2 | 1024 | restore_natural | 5/5 | 105.07 | 15.87 | 88.96 | 1.00 | 0.00 | 0.00 | 2 |
| max_recommended | 4.5 | L2 | 1024 | warm | 5/5 | 104.87 | 15.95 | 88.64 | 1.00 | 0.00 | 0.00 | 2 |
| max_recommended | 4.5 | L2 | 2048 | cold | 5/5 | 213.09 | 93.93 | 124.08 | 0.00 | 0.00 | 227.00 | 2 |
| max_recommended | 4.5 | L2 | 2048 | recompute | 5/5 | 16792.95 | 16689.08 | 104.82 | – | 1352.00 | 0.00 | 2 |
| max_recommended | 4.5 | L2 | 2048 | restore_natural | 5/5 | 125.51 | 27.65 | 97.77 | 1.00 | 0.00 | 0.00 | 2 |
| max_recommended | 4.5 | L2 | 2048 | warm | 5/5 | 128.07 | 27.90 | 100.05 | 1.00 | 0.00 | 0.00 | 2 |

## recompute / restore (median e2e)

| wired | hog GiB | N | recompute / warm | recompute / cold | recompute / restore_natural |
|---|---|---|---|---|---|
| 0 | 0.0 | 256 | 24.47 | 15.88 | 24.50 |
| 0 | 0.0 | 1024 | 83.03 | 46.88 | 81.25 |
| 0 | 0.0 | 2048 | 138.22 | 74.31 | 140.41 |
| max_recommended | 0.0 | 256 | 23.40 | 16.73 | 23.43 |
| max_recommended | 0.0 | 1024 | 79.66 | 47.18 | 79.00 |
| max_recommended | 0.0 | 2048 | 133.14 | 73.25 | 132.49 |
| max_recommended | 3.0 | 256 | 24.11 | 16.07 | 23.44 |
| max_recommended | 3.0 | 1024 | 77.93 | 48.93 | 78.49 |
| max_recommended | 3.0 | 2048 | 132.04 | 75.70 | 133.12 |
| max_recommended | 3.5 | 256 | 23.20 | 14.90 | 23.08 |
| max_recommended | 3.5 | 1024 | 77.37 | 46.78 | 79.36 |
| max_recommended | 3.5 | 2048 | 130.46 | 72.59 | 128.63 |
| max_recommended | 4.5 | 256 | 24.36 | 15.37 | 23.38 |
| max_recommended | 4.5 | 1024 | 79.07 | 48.68 | 78.92 |
| max_recommended | 4.5 | 2048 | 131.12 | 78.81 | 133.80 |

## Figures

![P1](figures/P1_e2e_vs_load.png)

![P2](figures/P2_e2e_vs_swapins.png)

![P3](figures/P3_residency.png)
