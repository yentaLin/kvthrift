# Phase 1 cost model — 20261025_113130_plumb_p1_long_FORCED

> **EXPLORATORY run.** Fits below are not a cost model.

> **DEBUG MODEL (< 7B).** Never report these fits as the cost model.

Model `mlx-community/Llama-3.2-1B-Instruct-4bit`, snapshot `08231374eeacb049a0eade7922910865b8fce912`, KV dtype ['mlx.core.float16'], mlx 0.32.4, mlx_lm 0.32.0, git a7332357.

Fit: OLS on individual rows with validity == valid and prep_ok. Excluded rows (not valid or prep failed): 12. Measured N: [64, 128].

## Usable rows per N (used/total)

| condition | 64 | 128 |
|---|---|---|
| recompute | 0/2 | 0/2 |
| warm_page_cache | 0/2 | 0/2 |
| recompute_last_logits | 0/2 | 0/2 |

## Fits

| condition | metric | coefficients (± SE) | R² | MAE ms | reliable | flags |
|---|---|---|---|---|---|---|
| recompute | kv_ready_ms | – | – | – | – | 0 distinct N; need >= 4 for a quadratic fit with residual degrees of freedom |
| recompute | e2e_first_token_ms | – | – | – | – | 0 distinct N; need >= 4 for a quadratic fit with residual degrees of freedom |
| warm_page_cache | kv_ready_ms | – | – | – | – | 0 distinct N; need >= 3 for a linear fit with residual degrees of freedom |
| warm_page_cache | e2e_first_token_ms | – | – | – | – | 0 distinct N; need >= 3 for a linear fit with residual degrees of freedom |
| recompute_last_logits | kv_ready_ms | – | – | – | – | 0 distinct N; need >= 4 for a quadratic fit with residual degrees of freedom |
| recompute_last_logits | e2e_first_token_ms | – | – | – | – | 0 distinct N; need >= 4 for a quadratic fit with residual degrees of freedom |

## Restore vs recompute crossover

Observed = per-N medians of usable rows. Fitted = roots of the two fits, reported only inside the measured range (interpolation, not evidence). No extrapolation.

| comparison | observed | fitted (interpolation only) |
|---|---|---|
| kv_ready_ms:recompute_vs_warm | no paired data | not available (missing fit) |
| kv_ready_ms:recompute_last_vs_warm | no paired data | not available (missing fit) |
| e2e_first_token_ms:recompute_vs_warm | no paired data | not available (missing fit) |
| e2e_first_token_ms:recompute_last_vs_warm | no paired data | not available (missing fit) |

## Caveats

- cold_after_global_purge: purge drops the whole unified buffer cache, not only the KV file; stricter than a cache where only the KV file is cold.
- KV write cost (reference pass, F_NOCACHE + F_FULLFSYNC) is excluded from the restore latencies; kv_write_ms_reference_pass is listed for information only.
- Prefill computes lm_head logits for all N positions (meta.logits_policy). The model describes this mlx_lm implementation; serving-engine validation pending.
- Restore at N not a multiple of KVCache.step pays a cache expansion copy in decode1 (in e2e_first_token_ms, not in kv_ready_ms); recompute pays its padding inside kv_ready_ms.

KV write time in the reference pass (excluded from return latency), ms: {64: 16.012458, 128: 11.68525, 256: 19.813042, 512: 40.62575}

![D](figures/D_costmodel_kv_ready.png)
![E](figures/E_costmodel_e2e.png)
![F](figures/F_costmodel_residuals.png)
