# Figure captions — 20261019_231936_pilot_8b_16bit_clean_r3

Files in `paper_figures/`: latency_double_linear, latency_double_log, latency_single_linear, latency_single_log, memory_double, memory_single (each as .pdf and .png).

## Latency figure (latency_*)

Time to first generated token versus prefix length. The metric is `e2e_first_token_ms`: from the start of KV restore or recompute until the first new token is available on the host, with the same two continuation tokens in every condition. Hollow markers: individual repetitions; filled markers: medians; only repetitions that passed validity checks are shown, and missing data is omitted rather than drawn as zero. *Warm restore* reads a KV file that is fully resident in the OS page cache (verified with mincore). *Restore after global purge* and *Recompute after global purge* run after `purge`, which drops the whole unified buffer cache, so resources other than the KV file (e.g. other file-backed pages) may also be cold. Latencies exclude the earlier cost of writing the KV file. No fitted curves: 2 measured prefix length(s) (256, 1024) are too few for a fit; the figure compares observations only and does not locate a restore/recompute crossover. Setup: mlx-community/Llama-3.1-8B-Instruct-4bit (snapshot 90215b22), 4-bit weights (group size 64), float16 KV cache; Apple M1, 16 GB unified memory, macOS 26.6.2; MLX 0.32.1, mlx_lm 0.32.0; 3 timed repetitions per condition and length after 1 warmup, conditions interleaved within each repetition.

## Memory timeline (memory_*)

Top: measured operations per condition (short operations drawn at a minimum visible width). Process: footprint of the benchmark process (phys_footprint, includes MLX/Metal buffers) sampled at 10 Hz; short horizontal marks are the MLX allocator peak of each measured row (one value per row, not a continuous signal, not added to the footprint). Compressor: system-wide memory held by the macOS compressor. Pressure: kern.memorystatus_vm_pressure_level. Shaded: model load. Gaps between operations are untimed work: the reference pass and warmup before the first operation, and purge, warm-up reads and residency checks between operations. System swap-in and swap-out counters stayed at zero for the whole run (swap used 0–0 MiB). System metrics are system-wide and are not attributed to any process; this figure does not show that other applications were harmed. Setup: mlx-community/Llama-3.1-8B-Instruct-4bit (snapshot 90215b22), 4-bit weights (group size 64), float16 KV cache; Apple M1, 16 GB unified memory, macOS 26.6.2; MLX 0.32.1, mlx_lm 0.32.0; 3 timed repetitions per condition and length after 1 warmup, conditions interleaved within each repetition.

## Valid samples (used / total) per prefix length

| Condition | N=256 | N=1024 |
|---|---|---|
| Recompute | 3/3 | 3/3 |
| Recompute after global purge | 3/3 | 3/3 |
| Warm restore | 3/3 | 3/3 |
| Restore after global purge | 3/3 | 3/3 |

Excluded rows: 0 of 24.
Exclusion rules: swap-in during the timed region, memory pressure not normal, battery power, incomplete monitoring coverage, or failed preparation (warm file not fully cached; cold file not fully evicted or purge failed).

With 3 repetitions per point, tail latency (p90/p99) is not reported. Run class: formal; run directory `20261019_231936_pilot_8b_16bit_clean_r3`.
