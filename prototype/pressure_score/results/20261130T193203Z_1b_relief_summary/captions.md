# Pressure relief: two comparisons (8B, real.md 7.21)

Workload: Llama-3.1-8B-Instruct-4bit on a 16 GB M-series Mac; six WildChat conversations at a time with
think times from WildChat reply gaps (x0.1, 2-60 s); two long L-Eval conversations (about 4,100
tokens) built at t = 100 s and idle afterwards; another application ramps to 2 GiB of incompressible
memory at 50 MiB/s from t = 180 s, holds it 60 s and closes (shaded); 5 s after it frees its memory
the two long conversations return with a follow-up of 23-41 tokens. Runs stop when 2 GiB of swap
have been written. Seeds 1 and 2. Markers: one per seed (one per returning conversation in the
return TTFT panel); a cross is a run stopped by the swap limit; bars are means.

Normalized TTFT = TTFT / (alpha x new tokens + 0.5 s), alpha = 7.84 ms/token measured on this
machine: 1 is the cost of prefilling the turn's new tokens, 2 (dashed) is the SLO. Lines: rolling
median over 5 turns, WildChat turns only.

**baselines.pdf.** Ours (Watermark + KVThrift) against vLLM-Metal (fixed 2 GiB paged KV pool, no
offloading) and the mzCache-style policy (release 15% / 25% of the KV at warning / critical macOS
pressure, LRU, FP16 to SSD). Dotted line: end of the window (300 s after the app opens).

**ablation.pdf.** Ours against the same watermark amounts with every released block stored to the
SSD (store all, LRU) or dropped (drop all, recomputed on return).
