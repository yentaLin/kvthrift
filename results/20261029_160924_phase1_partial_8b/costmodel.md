# Phase 1 cost model — 20261029_160924_phase1_partial_8b

Model `mlx-community/Llama-3.1-8B-Instruct-4bit`, snapshot `90215b22ec18e72f623dde2ea7af4097025160e2`, KV dtype ['mlx.core.float16'], mlx 0.32.4, mlx_lm 0.32.0, git 3adcff87.

Fit: OLS on individual rows with validity == valid and prep_ok. Excluded rows (not valid or prep failed): 0. Measured N: [256, 1024, 2048].

## Usable rows per N (used/total)

| condition | 256 | 1024 | 2048 |
|---|---|---|---|
| recompute | 5/5 | 5/5 | 5/5 |
| recompute_after_global_purge | 5/5 | 5/5 | 5/5 |
| warm_page_cache | 5/5 | 5/5 | 5/5 |
| cold_after_global_purge | 5/5 | 5/5 | 5/5 |

## Fits

| condition | metric | coefficients (± SE) | R² | MAE ms | reliable | flags |
|---|---|---|---|---|---|---|
| recompute | kv_ready_ms | – | – | – | – | 3 distinct N; need >= 4 for a quadratic fit with residual degrees of freedom |
| recompute | e2e_first_token_ms | – | – | – | – | 3 distinct N; need >= 4 for a quadratic fit with residual degrees of freedom |
| recompute_after_global_purge | kv_ready_ms | – | – | – | – | 3 distinct N; need >= 4 for a quadratic fit with residual degrees of freedom |
| recompute_after_global_purge | e2e_first_token_ms | – | – | – | – | 3 distinct N; need >= 4 for a quadratic fit with residual degrees of freedom |
| warm_page_cache | kv_ready_ms | d=2.607±1.1 ms, e=0.01316±0.00086 ms/token | 0.9472 | 1.66 | yes | note: R^2 0.9472 < 0.98 (expected when the slope is small relative to row scatter; judge by per-N residuals) |
| warm_page_cache | e2e_first_token_ms | d=95.85±6.9 ms, e=0.01794±0.0052 ms/token | 0.4795 | 8.85 | yes | note: R^2 0.4795 < 0.98 (expected when the slope is small relative to row scatter; judge by per-N residuals) |
| cold_after_global_purge | kv_ready_ms | d=20.06±2.1 ms, e=0.03698±0.0016 ms/token | 0.9765 | 3.64 | yes | note: R^2 0.9765 < 0.98 (expected when the slope is small relative to row scatter; judge by per-N residuals) |
| cold_after_global_purge | e2e_first_token_ms | d=141.4±5.1 ms, e=0.03701±0.0039 ms/token | 0.8763 | 8.51 | yes | note: R^2 0.8763 < 0.98 (expected when the slope is small relative to row scatter; judge by per-N residuals) |

## Restore vs recompute crossover

Observed = per-N medians of usable rows. Fitted = roots of the two fits, reported only inside the measured range (interpolation, not evidence). No extrapolation.

| comparison | observed | fitted (interpolation only) |
|---|---|---|
| kv_ready_ms:recompute_vs_warm | restore faster at every measured N with data | not available (missing fit) |
| kv_ready_ms:recompute_vs_cold | restore faster at every measured N with data | not available (missing fit) |
| kv_ready_ms:recompute_postpurge_vs_warm | restore faster at every measured N with data | not available (missing fit) |
| kv_ready_ms:recompute_postpurge_vs_cold | restore faster at every measured N with data | not available (missing fit) |
| e2e_first_token_ms:recompute_vs_warm | restore faster at every measured N with data | not available (missing fit) |
| e2e_first_token_ms:recompute_vs_cold | restore faster at every measured N with data | not available (missing fit) |
| e2e_first_token_ms:recompute_postpurge_vs_warm | restore faster at every measured N with data | not available (missing fit) |
| e2e_first_token_ms:recompute_postpurge_vs_cold | restore faster at every measured N with data | not available (missing fit) |

## Caveats

- cold_after_global_purge: purge drops the whole unified buffer cache, not only the KV file; stricter than a cache where only the KV file is cold.
- KV write cost (reference pass, F_NOCACHE + F_FULLFSYNC) is excluded from the restore latencies; kv_write_ms_reference_pass is listed for information only.
- Prefill computes lm_head logits for all N positions (meta.logits_policy). The model describes this mlx_lm implementation; serving-engine validation pending.
- Restore at N not a multiple of KVCache.step pays a cache expansion copy in decode1 (in e2e_first_token_ms, not in kv_ready_ms); recompute pays its padding inside kv_ready_ms.

KV write time in the reference pass (excluded from return latency), ms: {256: 46.168375, 1024: 153.704833, 2048: 208.337542}

![D](figures/D_costmodel_kv_ready.png)
![E](figures/E_costmodel_e2e.png)
![F](figures/F_costmodel_residuals.png)
