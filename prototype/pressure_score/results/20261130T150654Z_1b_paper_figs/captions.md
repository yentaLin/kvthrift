# Figure captions (paper text; the figures themselves carry none)

Setting for all four: Llama-3.1-8B-Instruct (4-bit) on a 16 GB M-series Mac; six interleaved WildChat
conversations with think times drawn from WildChat reply gaps (x0.1, clipped to 2-60 s); an idle-return
victim (64 MiB hot, 1 GiB cold, incompressible, revisited every 20 s); a second application that
ramps to 3 GiB of incompressible memory at 50 MiB/s from t = 180 s (dotted line). Seeds 1 and 2,
each after a reboot. vLLM-Metal: `vllm serve` with a fixed paged KV pool of 16,384 tokens (2 GiB),
no offloading. mzCache-style: release 15% / 25% of the KV when macOS pressure rises to warning /
critical, LRU, FP16 to SSD, weights resident. Watermark (ours): release in 192 MiB batches whenever
free + inactive memory falls below a floor (10% of RAM) + 1 GiB reserve + the next turn's need,
LRU, FP16 to SSD. Watermark + KVThrift: the same amounts, with the victim block and the action
(store to SSD or drop) chosen by KVThrift's block value V = p(c - r) - W.

**stop.pdf.** Time each run lasted before a safety stop (2 GiB swap written, or the 5 GB SSD write cap
of the run), one marker per seed; marker shape is the cause.

**memory.pdf.** Available memory (free + inactive; top) and cumulative swap written (bottom) over the
run, seed 1 (left) and seed 2 (right). Dashed lines: floor + reserve (top) and the 2 GiB swap stop
(bottom); x marks where a run stopped.

**serving.pdf.** LLM serving metrics over each run: median TTFT (from the turn's start, including any
release before it), median TPOT, throughput, and goodput (turns per minute meeting
TTFT <= 2 x (7.84 ms x new prompt tokens + 0.5 s) and TPOT <= 160 ms). Bars: mean of two seeds;
error bars: the two seeds. vLLM-Metal is timed at the client (HTTP included).

**cdf.pdf.** Distribution of TTFT (log scale) and TPOT over every served turn of both seeds.
