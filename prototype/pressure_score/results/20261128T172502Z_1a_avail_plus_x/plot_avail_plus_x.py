"""Scatter of early recall vs held-out false alarm for the avail + X table (CSV next to it)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out = sys.argv[1]
INK, MUTED, GRID, ACCENT, OTHER = "#1B2430", "#5F6B78", "#E3E0D8", "#2B63C9", "#A7AFB9"
HIGHLIGHT = {"avail": "avail (baseline)", "avail+free": "+ free", "avail+compressor": "+ compressor",
             "avail+swap_used": "+ swap_used", "avail+free+swap_used": "+ free + swap_used"}

# label offsets (dx, dy, ha) where the default would collide
OFFSETS = {
    "all": {"avail": (-8, -16, "right"), "avail+swap_used": (8, -16, "left"),
            "avail+swap_used+free+swapout": (8, -16, "left"), "avail+comp_ratio": (-8, 4, "right"),
            "avail+free+swap_used": (8, 12, "left"), "avail+level": (-8, 6, "right"),
            "avail+swapout": (-8, -12, "right")},
    "swap_le_1g": {"avail+swap_used+free+swapout": (8, -16, "left"), "avail+comp_ratio": (8, -16, "left")},
}

for name, title in [("all", "All 40 runs (28 onsets)"), ("swap_le_1g", "14 runs starting with swap ≤ 1 GiB (only 6 onsets)")]:
    df = pd.read_csv(os.path.join(out, f"avail_plus_x_{name}.csv"))
    zero = df[(df["early_recall"] == 0) & ~df["signals"].isin(list(HIGHLIGHT))]
    if len(zero) > 1:
        names = ", ".join(s.replace("avail+", "") for s in zero["signals"])
        ax_note = f"0% early recall: + {names}"
    else:
        zero, ax_note = zero.iloc[0:0], None
    fig, ax = plt.subplots(figsize=(8.5, 6), dpi=150)
    ax.plot([0, 0.35], [0, 0.35], color=MUTED, lw=1, ls=":", zorder=1)
    ax.text(0.345, 0.24, "random alarms\n(recall = false alarm)", color=MUTED, fontsize=9, ha="right", va="top")
    ax.axvline(0.05, color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(0.052, 0.72, "5% false-alarm target", color=MUTED, fontsize=9)
    for _, r in df.iterrows():
        hi = r["signals"] in HIGHLIGHT
        ax.scatter(r["false_alarm"], r["early_recall"], s=90 if hi else 50, color=ACCENT if hi else OTHER,
                   edgecolor="white", linewidth=1.5, zorder=3 if hi else 2)
        if r["signals"] in set(zero["signals"]):
            continue
        label = HIGHLIGHT.get(r["signals"], "+ " + r["signals"].replace("avail+", "").replace("+", " + "))
        dx, dy, ha = OFFSETS[name].get(r["signals"], (7, 4, "left"))
        ax.annotate(label, (r["false_alarm"], r["early_recall"]), xytext=(dx, dy), textcoords="offset points",
                    ha=ha, fontsize=10 if hi else 8, color=INK if hi else MUTED, fontweight="bold" if hi else "normal")
    if ax_note:
        ax.text(0.06, 0.02, ax_note, color=MUTED, fontsize=8)
    ax.set_xlim(0, 0.35)
    ax.set_ylim(-0.03, 0.75)
    ax.set_xlabel("false alarm rate on the held-out shape (lower is better)", color=INK)
    ax.set_ylabel("early recall, 2 s before onset (higher is better)", color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(color=GRID, lw=0.8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.set_title(f"avail + X: which signal adds the most to avail?\n{title}", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_avail_plus_x_{name}.png"))
    print("wrote", f"fig_avail_plus_x_{name}.png")
