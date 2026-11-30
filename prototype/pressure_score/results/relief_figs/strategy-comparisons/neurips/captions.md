# Figure captions

**Figure 1. Service duration under memory pressure.** The same 8B WildChat workload was run with two seeds on a 16 GiB Mac. Time is measured from app launch. Filled markers indicate the 2 GiB cumulative OS swap-out safety stop. Open markers at approximately 300 s indicate completion of the scheduled window. The app released its allocation about 101 s after launch in completed runs.

**Figure 2. Time to first token on long-conversation returns.** Each marker is one follow-up (two conversations per seed), with circles for seed 1 and squares for seed 2. Horizontal lines span the observed range, and vertical ticks show medians. The horizontal axis is logarithmic. Watermark + KVThrift, Watermark + SSD, and Watermark + Drop had median return TTFTs of 2.84, 2.86, and 34.57 s, respectively.

**Figure 3. Normalized TTFT timeline for seed 2.** Points show medians of ordinary WildChat requests in 20 s bins, plotted at bin centers. Empty bins are left blank. The shaded interval marks the external app's allocation window. The denominator is the common reference of 7.84 ms per estimated added prompt token plus 0.5 s. The dashed horizontal line denotes a ratio of 1. The gap around 100–175 s corresponds to the dedicated long-context setup. This normalization adjusts for prompt growth.
