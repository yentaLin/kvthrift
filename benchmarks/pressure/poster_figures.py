"""Poster-style figures (KVTHRIFT V7 poster: same panels, colours, metrics) from this Mac's runs.

    python -m benchmarks.pressure.poster_figures [results/runs/relief_warm] [--restart results/runs/restart]

Panels, as on the poster:
  s1_ssd_ablation   1. Storing KV avoids long return delays: return TTFT, app-open goodput, mean KV written
                    for Store All, KVThrift, Drop All; bar = mean, dots = seeds
                    (return TTFT: one dot per long return)
  fig5_below_reserve  First 60 s after the app launches: time below reserve (%) and swap written (GiB),
                    bar = mean of seeds, points = seeds (x = stopped by the 2 GiB swap stop):
                    Store All, KVThrift, mzCache* Trigger, No Release
  fig1_swap_over_time Cumulative macOS swap written, seed 1: vLLM-Metal, mzCache* Trigger,
                    KVThrift (not on the poster's panel);
                    x marks where a run stopped (2 GiB swap stop)
  fig3_return_model return probability p vs idle time (the model the relief runs use; with reuse history dashed)
  figA1b_timeline_seed1  appendix: seed 1 of KVThrift, Store All, Drop All, mzCache* Trigger, No Release over time
                    (memory, where the KV is, cumulative macOS swap, TTFT)
  fig7_vs_storeall  KVThrift vs Store All seed by seed: 10 GB write cap (return TTFT, KV written, swap) and
                    2 GB write budget (share of released-KV turns read from SSD, KV written, swap)
  w4_restart        first turn after an engine restart: KV in RAM / read back from the SSD / recomputed
Writes results/reports/<UTC>_poster/: figures/ (PNG 300 dpi and PDF), numbers.csv, meta.json.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from benchmarks.paths import REPORTS, RUNS
from . import timeline
from .figures import find_runs, summarize

# colours sampled from the poster PDF
TEAL, SALMON, BLUE, MID, LIGHT = "#26a095", "#ed9879", "#799ed2", "#9cbee4", "#c3e0f2"
# arm names: dev_notes/2026-12-03_release_decisions.md section 3
ARM = {"storeall": ("Store All", TEAL), "kvthrift": ("KVThrift", SALMON),
       "dropall": ("Drop All", BLUE), "mzcache": ("mzCache$^*$ Trigger", MID), "none": ("No Release", LIGHT), "vllm": ("vLLM-Metal", BLUE),
       "valueorder": ("Value Order", "#f6c4ac"), "lruvalue": ("Value Admission", "#8fd0c8")}   # value order: oranges, LRU: greens
# arms loaded only for the trigger comparison (Fig 5), kept out of `rows` so other figures are unchanged
EXTRA = {"fixedcap": ("Fixed KV Cap", "#b5b5b5")}
GRID, AXIS, TEXT = "#e6e6e6", "#333333", "#222222"


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
        "axes.labelcolor": TEXT, "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})
    return plt


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")


def dots(ax, x, vals, width=0.5):
    vals = [v for v in vals if np.isfinite(v)]
    n = len(vals)
    for j, v in enumerate(vals):
        ax.scatter(x + (j - (n - 1) / 2) * min(0.12, width / max(n, 1)), v, s=16, zorder=4,
                   facecolor="white", edgecolor=AXIS, linewidth=0.7)


def bars(ax, arms, values, title, fmt="{:.1f}", top=None):
    """values: {arm: list of per-seed (or per-return) values}; bar = mean, label = mean."""
    ax.set_title(title, pad=10)
    ax.grid(axis="x", visible=False)
    vals = {a: np.array([x for x in values.get(a, []) if np.isfinite(x)], float) for a in arms}
    hi = max([v.max() for v in vals.values() if len(v)] + [0.0])
    top = top or hi * 1.25 + 1e-9
    for i, a in enumerate(arms):
        v = vals[a]
        if not len(v):
            continue
        m = v.mean()
        ax.bar(i, m, width=0.62, color=ARM[a][1], zorder=2)
        dots(ax, i, v)
        ax.text(i, max(m, v.max()) + 0.04 * top, fmt.format(m), ha="center", va="bottom",
                fontsize=9, fontweight="bold")
    ax.set_xticks([])
    ax.set_xlim(-0.6, len(arms) - 0.4)
    ax.set_ylim(0, top)
    return hi


def fig_ssd_ablation(plt, out, loaded, rows):
    arms = ["kvthrift", "storeall", "dropall"]
    ret = {a: [] for a in arms}
    for (a, s), r in loaded.items():
        if a in arms:
            ret[a] += [x["ttft_s"] for x in timeline.returns(r)]
    gp = {a: list(rows.loc[rows.strategy == a, "goodput_during"]) for a in arms}
    kv = {a: list(rows.loc[rows.strategy == a, "ssd_written_mib"] / 1024) for a in arms}
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 3.2))
    bars(axes[0], arms, ret, "Return TTFT (s)")
    bars(axes[1], arms, gp, "App-open goodput (turns/min)")
    bars(axes[2], arms, kv, "Mean KV written (GiB)")
    h = [plt.Rectangle((0, 0), 1, 1, color=ARM[a][1], label=ARM[a][0]) for a in arms]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.04), handlelength=1.6)
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.5)
    save(fig, out, "s1_ssd_ablation")
    plt.close(fig)
    return {"return_ttft_s": {a: ret[a] for a in arms}, "goodput": gp, "kv_written_gib": kv}


def fig_order_where(plt, out, loaded, rows):
    """Fig 5 (RQ2): which first (LRU / value) x where (store / choose / drop); bar = mean, points = seeds
    (return TTFT: one point per long return)."""
    # grouped by release order: value (choose, store), then LRU (choose, store), then Drop All
    arms = [a for a in ("kvthrift", "valueorder", "lruvalue", "storeall", "dropall") if (rows.strategy == a).any()]
    ret = {a: [] for a in arms}
    for (a, s), r in loaded.items():
        if a in arms:
            ret[a] += [x["ttft_s"] for x in timeline.returns(r)]
    kv = {a: list(rows.loc[rows.strategy == a, "ssd_written_mib"] / 1024) for a in arms}
    rel = {a: list(rows.loc[rows.strategy == a, "kv_released_mib"] / 1024) for a in arms}
    # (a) latency: all arms, incl. Drop All; (b) KV released / written: the arms that store (Drop All writes
    # nothing and serves fewer turns, so its released KV is not comparable)
    stored = [a for a in arms if a != "dropall"]
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), gridspec_kw={"width_ratios": [len(arms), len(stored), len(stored)]})
    bars(axes[0], arms, ret, "(a) Return TTFT (s)")
    bars(axes[1], stored, rel, "(b) KV released (GiB)")
    bars(axes[2], stored, kv, "KV written (GiB)")
    sub = {"storeall": "LRU · store", "valueorder": "value · store", "lruvalue": "LRU · choose",
           "kvthrift": "value · choose", "dropall": "LRU · drop"}
    h = [plt.Rectangle((0, 0), 1, 1, color=ARM[a][1], label=f"{ARM[a][0]} ({sub[a]})") for a in arms]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.03), handlelength=1.4, fontsize=8,
               columnspacing=1.2)
    # order / where are defined in Table 1 of the paper, so no footnote here
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    x = (axes[0].get_position().x1 + axes[1].get_position().x0) / 2      # divider between (a) and (b)
    fig.add_artist(plt.Line2D([x, x], [0.12, 0.98], transform=fig.transFigure, color="#bbbbbb", lw=0.8))
    save(fig, out, "fig6_order_where")
    plt.close(fig)
    return {"return_ttft_s": ret, "kv_released_gib": rel, "kv_written_gib": kv}


def fig_vs_storeall(plt, out, rows, budget_rows):
    """Fig 7: KVThrift vs Store All, laid out like Fig 8: one chart per metric, the two settings as groups on
    the x-axis (10 GB write cap: relief_warm, seeds 1-3; 2 GB write budget: relief_budget2, seeds 1-2), the
    two arms as bars. Bar = mean; points = seeds; arrow in the title: lower / higher is better."""
    arms = ["kvthrift", "storeall"]
    rows = rows.copy()
    rows["from_ssd_pct"] = 100 * rows.released_from_back / rows.released_turns
    settings = [("10 GB budget", rows), ("2 GB budget", budget_rows)]   # the 10 GB write cap is also the budget
    panels = [("return_ttft_max_s", 1, "Long-return TTFT (s) $\\downarrow$", "{:.2f}"),
              ("from_ssd_pct", 1, "From SSD (% of turns) $\\uparrow$", "{:.0f}"),
              ("ssd_written_mib", 1 / 1024, "KV written (GiB) $\\downarrow$", "{:.2f}"),
              ("swap_during_mib", 1, "Swap, app open (MiB) $\\downarrow$", "{:.0f}")]
    fig, axes = plt.subplots(1, len(panels), figsize=(9.6, 2.9))
    out_nums, w = {}, 0.36
    for ax, (col, scale, title, fmt) in zip(axes, panels):
        ax.set_title(title, fontsize=9, pad=6)
        ax.grid(axis="x", visible=False)
        per = {(g, a): df.loc[df.strategy == a].set_index("seed")[col] * scale
               for g, (_, df) in enumerate(settings) for a in arms}
        top = max(v.max() for v in per.values()) * 1.25 + 1e-9
        for (g, a), v in per.items():
            x = g + (arms.index(a) - 0.5) * w
            m = v.mean()
            ax.bar(x, m, width=w * 0.92, color=ARM[a][1], zorder=2)
            dots(ax, x, list(v), width=w * 0.8)
            ax.text(x, max(m, v.max()) + 0.03 * top, fmt.format(m), ha="center", va="bottom", fontsize=7.5,
                    fontweight="bold")
            out_nums[f"{col}_{settings[g][0]}_{a}"] = v.round(3).to_dict()
        ax.set_xticks(range(len(settings)), [n for n, _ in settings], fontsize=8)
        ax.set_xlim(-0.6, len(settings) - 0.4)
        ax.set_ylim(0, top)
    h = [plt.Rectangle((0, 0), 1, 1, color=ARM[a][1], label=ARM[a][0]) for a in arms]
    # dots (seeds) are explained in the caption, not the legend
    fig.legend(handles=h, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02), fontsize=8.5, handlelength=1.3)
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=1.5)
    save(fig, out, "fig7_vs_storeall")
    plt.close(fig)
    return out_nums


def below_reserve(r, first_s=59.5):
    sig, t0 = r["sig"], r["t_open"]
    end = min(t0 + first_s, r["end"]) if first_s else r["end"]   # a stopped run: only until the stop (the engine
    w = sig[(sig.t >= t0) & (sig.t <= end)]                       # is killed then and its memory comes back)
    return 100.0 * float((w.avail_mib < r["line_mib"]).mean()) if len(w) else np.nan


def swap_after_open(r, first_s=60.0):
    """MiB swapped out from app launch to first_s later (or to the stop)."""
    sig, t0 = r["sig"].sort_values("t"), r["t_open"]
    end = min(t0 + first_s, r["end"])
    before = sig[sig.t <= t0].swapout_mib
    w = sig[(sig.t >= t0) & (sig.t <= end)].swapout_mib
    return float(w.iloc[-1] - (before.iloc[-1] if len(before) else w.iloc[0])) if len(w) else np.nan


def stopped(r, first_s=59.5):
    return bool(r["meta"].get("abort_reason")) and r["end"] - r["t_open"] < first_s


# No start-state exclusion: memory free when the app opens depends on what the arm released before it
# (Store All s2 and KVThrift s1-2 had released 1.5-1.9 GiB), so a cutoff on it would filter on the policy.
MAX_AVAIL_AT_OPEN_MIB = None


def avail_at_open(r):
    v = r["avail"]
    return float(v[(v.t >= r["t_open"] - 20) & (v.t < r["t_open"])].avail_mib.median())


def fig_below_reserve(plt, out, loaded):
    """Two panels, bar = mean over seeds, one point per seed (x = run hit the 2 GiB swap stop in the window)."""
    groups = [("watermark", ["kvthrift", "storeall"]),
              ("other triggers", ["fixedcap", "mzcache"]),
              ("never release", ["none", "vllm"])]
    arms = [a for _, g in groups for a in g if any(b == a for b, _ in loaded)]
    runs = {a: sorted(s for b, s in loaded if b == a) for a in arms}
    start = {f"{a} s{s}": round(avail_at_open(loaded[(a, s)])) for a in arms for s in runs[a]}
    left = [k for k, v in start.items() if MAX_AVAIL_AT_OPEN_MIB and v > MAX_AVAIL_AT_OPEN_MIB]
    keep = {a: [s for s in runs[a] if f"{a} s{s}" not in left] for a in arms}
    below = {a: [below_reserve(loaded[(a, s)]) for s in keep[a]] for a in arms}
    swap = {a: [swap_after_open(loaded[(a, s)]) / 1024 for s in keep[a]] for a in arms}
    stop = {a: [stopped(loaded[(a, s)]) for s in keep[a]] for a in arms}
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.0))
    bars(axes[0], arms, below, "(a) Time below reserve (%)", fmt="{:.0f}%", top=100)
    bars(axes[1], arms, swap, "(b) Swap written (GiB)", fmt="{:.2f}", top=3.2)
    axes[1].axhline(2.0, color="#555555", ls="--", lw=0.9, zorder=1)
    axes[1].text(-0.55, 2.05, "2 GiB stop", ha="left", va="bottom", fontsize=8, color="#555555")
    for ax, vals in ((axes[0], below), (axes[1], swap)):     # stopped runs' points: x on a white disc
        for i, a in enumerate(arms):
            n = len(vals[a])
            for j, (v, st) in enumerate(zip(vals[a], stop[a])):
                if st and np.isfinite(v):
                    x = i + (j - (n - 1) / 2) * min(0.12, 0.5 / n)
                    ax.scatter(x, v, s=40, marker="o", color="white", edgecolor="none", zorder=5)
                    ax.scatter(x, v, s=26, marker="x", color=AXIS, linewidth=1.1, zorder=6)
    for ax in axes:                                           # group labels under the bars, dividers between groups
        i = 0
        for gi, (name, g) in enumerate(groups):
            g = [a for a in g if a in arms]
            if not g:
                continue
            ax.text(i + (len(g) - 1) / 2, -0.06, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                    fontsize=8, color="#555555")
            if gi:
                ax.axvline(i - 0.5, color="#bbbbbb", lw=0.7, ls=":", zorder=1)
            i += len(g)
    h = [plt.Rectangle((0, 0), 1, 1, color=ARM[a][1], label=ARM[a][0]) for a in arms]
    # dots (seeds) and x (stopped runs) are explained in the caption, not the legend
    for t in axes[1].texts:                                   # keep value labels readable over the 2 GiB line
        t.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.6))
    fig.legend(handles=h, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02), handlelength=1.3, fontsize=8.5)
    names = ", ".join(f"{ARM[k.split()[0]][0]} {k.split()[1]}" for k in left) or "none"
    # no title inside the graphic (MLSys style: the caption says "first 60 s after app launch, bar = mean")
    if left:
        fig.suptitle(f"Left out: runs that opened the app with > {MAX_AVAIL_AT_OPEN_MIB} MiB free ({names})",
                     x=0.02, ha="left", fontsize=8.5, color=TEXT)
    fig.tight_layout(rect=(0, 0.14, 1, 0.97 if left else 1.0), w_pad=3)
    x = (axes[0].get_position().x1 + axes[1].get_position().x0) / 2      # divider between (a) and (b)
    fig.add_artist(plt.Line2D([x, x], [0.16, 0.98], transform=fig.transFigure, color="#bbbbbb", lw=0.8))
    save(fig, out, "fig5_below_reserve")
    plt.close(fig)
    return {"seeds": keep, "left_out": left, "rule_max_avail_at_open_mib": MAX_AVAIL_AT_OPEN_MIB,
            "avail_at_open_mib": start, "below_pct": below, "swap_gib": swap, "stopped": stop}


def fig_swap(plt, out, loaded, rows, seed=1):
    arms = [a for a in ("vllm", "mzcache", "kvthrift") if (a, seed) in loaded]   # legend order; Store All is an ablation: Fig 4-6
    ls = {"vllm": (0, (2, 1.5)), "mzcache": (0, (6, 2.5)), "kvthrift": "-"}
    col = {"vllm": "#3b6bb0", "mzcache": "#8c8c8c", "kvthrift": SALMON}
    fig, ax = plt.subplots(figsize=(3.4, 2.3))   # printed at column width, so text stays at ~8 pt
    t_open = None
    for a in arms:
        r = loaded[(a, seed)]
        sig = r["sig"].sort_values("t")
        y = (sig.swapout_mib - sig.swapout_mib.iloc[0]) / 1024
        row = rows[(rows.strategy == a) & (rows.seed == seed)].iloc[0]
        label = ARM[a][0] + (" (ours)" if a == "kvthrift" else "") + ("" if row.survived else " (stopped)")
        ax.step(sig.t, y, where="post", color=col[a], ls=ls[a], lw=1.5, zorder=3, label=label)
        ax.scatter(float(sig.t.iloc[-1]), y.iloc[-1], marker="x", s=20, color=col[a], zorder=4)
        t_open = r["t_open"]
    ax.axhline(2.0, color="#555555", ls="--", lw=0.8)
    ax.text(595, 2.1, "2 GiB swap stop", ha="right", va="bottom", fontsize=7, color="#555555")
    if t_open is not None and np.isfinite(t_open):
        ax.axvline(t_open, color="#555555", ls=":", lw=0.8)
        ax.text(t_open - 5, 2.1, "App launch", ha="right", va="bottom", fontsize=7, color="#555555")
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 2.5)
    ax.set_xlabel("Time since LLM start (s)", fontsize=8.5)
    ax.set_ylabel("Swap written (GiB)", fontsize=8.5)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="center right", ncol=1, frameon=False, fontsize=7.5, handlelength=2.2,
              borderaxespad=0.3)   # empty band between the KVThrift and mzCache* Trigger lines
    # no title inside the graphic (MLSys style); the caption names the seed
    fig.tight_layout()
    save(fig, out, "fig1_swap_over_time" if seed == 1 else f"fig1_swap_over_time_seed{seed}")
    plt.close(fig)


# progress-deck colours (results/LLMSYSTEM.pdf) for the appendix figures below
DECK_SSD, DECK_RECOMP, DECK_IDLE, DECK_KV, DECK_APP = "#eb6834", "#1bb079", "#d8d5cc", "#2978d5", "#ea7446"
DECK_BAND = "#e9e6df"


def fig_timeline(plt, out, loaded, seed=1):
    """Appendix: one run per arm on one time axis (seed 1): memory, where the KV is, cumulative macOS swap,
    and TTFT.  Shows when each policy releases relative to when macOS starts swapping."""
    from .timeline import smooth
    arms = [a for a in ("kvthrift", "storeall", "dropall", "mzcache", "none") if (a, seed) in loaded]
    kvc = {"resident": ("in memory", DECK_KV), "stored": ("on SSD", DECK_SSD), "dropped": ("dropped", DECK_RECOMP)}
    fig, axes = plt.subplots(4, len(arms), figsize=(7.4, 6.4), sharex=True, sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1, 0.8, 1]})
    end = max(loaded[(a, seed)]["end"] for a in arms)
    for j, a in enumerate(arms):
        r = loaded[(a, seed)]
        a_mem, a_kv, a_sw, a_tt = axes[:, j]
        for ax in axes[:, j]:
            if np.isfinite(r["t_open"]):
                b = r["t_close"] if np.isfinite(r["t_close"]) else r["end"]
                ax.axvspan(r["t_open"], b, color=DECK_BAND, lw=0, zorder=0)
        a_mem.plot(r["avail"]["t"], smooth(r["avail"]["avail_mib"], r["dt"]) / 1024, color="#1c3868", lw=0.8,
                   label="available (free + inactive)")
        if len(r["app"]):
            a_mem.plot(r["app"]["t"], r["app"]["held_mib"] / 1024, color="#444444", lw=1.1, label="other app")
        a_mem.axhline(r["line_mib"] / 1024, color="#b03a2e", ls="--", lw=0.8, label="reserve F + R + N")
        kv = r["kv"]
        if len(kv):
            ks = [k for k in kvc if k in kv and kv[k].any()]
            a_kv.stackplot(kv["t"], *[kv[k] / 1024 for k in ks], colors=[kvc[k][1] for k in ks],
                           labels=[kvc[k][0] for k in ks], lw=0, step="post")
        sig = r["sig"].sort_values("t")
        a_sw.step(sig.t, (sig.swapout_mib - sig.swapout_mib.iloc[0]) / 1024, where="post", color="#7b3f99", lw=1.2,
                  label="macOS swap written")
        a_sw.axhline(2.0, color="#777777", ls=":", lw=0.8)
        if r["end"] < end - 5:
            for ax in axes[:, j]:
                ax.axvline(r["end"], color="#777777", lw=0.8)
            a_sw.text(r["end"] - 6, 2.15, "stopped", ha="right", fontsize=7, color="#555555")
        t = r["turns"]
        chat = t[t["role"] == "chat"]
        a_tt.scatter(chat["t"], chat["ttft_user"], s=4, color="#9a9a9a", lw=0, label="chat turn", zorder=2)
        for kind, c, lab in (("read back", DECK_SSD, "long return: read back"), ("recomputed", DECK_RECOMP, "long return: recomputed"),
                             ("in memory", DECK_KV, "long return: in memory")):
            x = t[(t["role"] == "return") & (t["kind"] == kind)]
            if len(x):
                a_tt.scatter(x["t"], x["ttft_user"], s=40, marker="*", color=c, edgecolor="#222222", lw=0.4, label=lab, zorder=4)
        a_tt.set_yscale("log")
        a_tt.set_yticks([0.5, 1, 2, 5, 10, 20])
        a_tt.set_yticklabels(["0.5", "1", "2", "5", "10", "20"])
        a_mem.set_title(ARM[a][0], loc="left", fontsize=9, fontweight="bold", pad=3)
        a_tt.set_xlabel("Time (s)")
        a_tt.set_xlim(0, end)
        a_sw.set_ylim(0, 2.6)
        if j == 0:
            a_mem.set_ylabel("Memory (GiB)")
            a_kv.set_ylabel("KV (GiB)")
            a_sw.set_ylabel("Swap (GiB)")
            a_tt.set_ylabel("TTFT (s)")
    hh, ll = [], []
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in ll:
                hh.append(h)
                ll.append(l)
    hh.append(plt.Rectangle((0, 0), 1, 1, color=DECK_BAND))
    ll.append("other app open")
    fig.tight_layout(h_pad=0.4, w_pad=0.6, rect=(0, 0.09, 1, 1))
    fig.legend(hh, ll, loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), fontsize=7.5, handlelength=1.4,
               columnspacing=1.0, frameon=False)
    save(fig, out, f"figA1b_timeline_seed{seed}")
    plt.close(fig)



def fig_workload(plt, out, loaded, arm="storeall", seed=1):
    """Appendix: what one run replays (deck slide 21): WildChat chat turns, the two long conversations built
    and later returning, and the other application ramping up, holding and closing."""
    r = loaded[(arm, seed)]
    t = r["turns"]
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(7.0, 2.9), sharex=True, gridspec_kw={"height_ratios": [1, 1.5]})
    chat = t[t["role"] == "chat"]
    a0.vlines(chat["t"], 1.6, 2.4, color="#8a8a8a", lw=0.8)
    pre = t[t["role"] == "prefill"]
    ret = t[t["role"] == "return"]
    if len(pre):
        a0.broken_barh([(float(pre["t"].min()), float(pre["t"].max() - pre["t"].min()) + 5)], (0.6, 0.8), color="#3a3a3a")
        a0.text(float(pre["t"].min()), 0.25, "built (~4.1k tokens each), then idle", fontsize=7.5, va="top", color="#333333")
    for x in ret["t"]:
        a0.broken_barh([(float(x), 6)], (0.6, 0.8), color=DECK_KV)
    if len(ret):
        a0.text(float(ret["t"].max()) + 10, 1.0, "return", fontsize=7.5, va="center", color=DECK_KV, fontweight="bold")
    a0.set_yticks([1.0, 2.0])
    a0.set_yticklabels(["2 long L-Eval\nconversations", "WildChat turns\n(6 at a time)"], fontsize=7.5)
    a0.set_ylim(-0.3, 2.7)
    a0.tick_params(axis="y", length=0)
    a0.grid(False)
    for sp in ("left", "top", "right"):
        a0.spines[sp].set_visible(False)
    app = r["app"]
    if len(app):
        a1.fill_between(app["t"], app["held_mib"] / 1024, color=DECK_APP, lw=0, step="post")
    for ax in (a0, a1):
        if np.isfinite(r["t_open"]):
            ax.axvspan(r["t_open"], r["t_close"] if np.isfinite(r["t_close"]) else r["end"], color=DECK_BAND, lw=0, zorder=0)
    a1.text(r["t_open"] - 3, 0.9, "ramps at\n50 MiB/s", ha="right", fontsize=7.5)
    a1.text((r["t_open"] + r["t_close"]) / 2, 2.15, "holds 2 GiB for 60 s", ha="center", fontsize=7.5)
    a1.text(r["t_close"] + 4, 1.0, "closes", ha="left", fontsize=7.5)
    a1.set_ylim(0, 2.6)
    a1.set_ylabel("Other app (GiB)")
    a1.set_xlabel("Time since LLM start (s)")
    a1.set_xlim(0, r["end"])
    a1.grid(False)
    fig.tight_layout(h_pad=0.2)
    save(fig, out, "figA1a_workload")
    plt.close(fig)


def fig_released_share(plt, out, rows):
    """Appendix: what happened to the released KV (deck slide 25): share read back from the SSD, recomputed,
    or not needed again before the run ended; summed over all seeds of each arm."""
    arms = [a for a in ("kvthrift", "lruvalue", "valueorder", "storeall", "dropall", "mzcache", "fixedcap", "storeall_cons")
            if a in set(rows.strategy)]
    names = {"fixedcap": "Fixed KV Cap", "storeall_cons": "Store All, Cons.", "mzcache": "mzCache$^*$ Trigger"}
    fig, ax = plt.subplots(figsize=(6.4, 0.42 * len(arms) + 0.9))
    shares = {}
    for i, a in enumerate(arms):
        x = rows[rows.strategy == a]
        rel = float(x.kv_released_mib.sum())
        back = float(x.kv_read_back_mib.sum())
        rec = float(x.recomputed_tokens.fillna(0).sum()) * 128 / 1024     # 128 KiB of FP16 KV per token
        b, c = 100 * back / rel, 100 * rec / rel
        n = max(0.0, 100 - b - c)
        shares[a] = (round(b, 1), round(c, 1), round(n, 1))
        y = len(arms) - 1 - i
        for left, w, col in ((0, b, DECK_SSD), (b, c, DECK_RECOMP), (b + c, n, DECK_IDLE)):
            ax.barh(y, w, left=left, color=col, height=0.62)
            if w >= 7:
                ax.text(left + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=8, fontweight="bold",
                        color="white" if col != DECK_IDLE else "#333333")
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([names.get(a, ARM.get(a, (a,))[0]) for a in reversed(arms)])
    for lab in ax.get_yticklabels():
        if lab.get_text() == "KVThrift":
            lab.set_color(DECK_SSD)
            lab.set_fontweight("bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of released KV (all seeds)")
    ax.grid(False)
    h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (DECK_SSD, DECK_RECOMP, DECK_IDLE)]
    fig.legend(h, ["read back from SSD", "recomputed", "not needed (yet)"], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.55, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / (0.42 * len(arms) + 0.9)))
    save(fig, out, "figA2a_released_share")
    plt.close(fig)
    return shares


def fig_value(plt, out):
    """Appendix: value of keeping one 32 MiB column vs idle time (deck slide 18, right), V = p(c - r) - W, with
    the device profile the runs used (measured on another Mac; Llama-3.1-8B, column at the start of a
    conversation): no write price, a full budget, the highest price in the 10 GB runs (8.84 s/GiB), and 10 % of the budget left (shadow price lambda0 / fill, lambda0 = 4 s/GiB)."""
    from types import SimpleNamespace
    from .llm_load import kvthrift_parts
    a = SimpleNamespace(write_budget_gb=None, max_write_gb=10.0, victim_order="value", admission="value",
                        think="wildchat", think_scale=0.1, think_min_s=2.0, think_max_s=60.0, return_history=False)
    m = kvthrift_parts(a)["survival"]
    prof = json.load(open(os.path.join(os.path.dirname(RUNS), "profiles", "device_profile_Llama-3.1-8B-Instruct-4bit.json")))
    n, col_b = 256, 256 * 128 * 1024
    c = prof["alpha"] * n + prof["beta"] * n * (n / 2)
    r_ = col_b / prof["read_bps"]
    w = col_b / prof["write_bps"]
    lam_gib = 4.0
    x = np.unique(np.round(np.logspace(0, np.log10(600), 160), 2))
    p = np.array([m.p_return(v) for v in x])
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    curves = (("no write price", w, "#555555", "-"), ("budget full (4 s/GiB)", w + lam_gib / 32, DECK_KV, "-"),
              ("highest in 10 GB runs (8.8 s/GiB)", w + 8.84 / 32, DECK_RECOMP, "-"),
              ("10% of the budget left", w + lam_gib / 32 / 0.1, DECK_SSD, "-"))
    for lab, W, col, ls in curves:
        ax.plot(x, p * (c - r_) - W, color=col, lw=1.6, ls=ls, label=lab)
    ax.axhline(0, color="#222222", lw=0.8)
    ax.text(1.1, 0.06, "V > 0: write to SSD", ha="left", va="bottom", fontsize=7.5, fontweight="bold")
    ax.text(590, -0.38, "V \u2264 0: drop", ha="right", va="top", fontsize=7.5, fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 60, 300, 600])
    ax.set_xticklabels(["1 s", "10 s", "1 min", "5 min", "10 min"])
    ax.set_xlim(1, 600)
    ax.set_xlabel("Idle time of the conversation")
    ax.set_ylabel("V = p(c - r) - W (s)")
    ax.legend(loc="lower center", fontsize=7.5, frameon=False, ncol=2, bbox_to_anchor=(0.5, 1.0))
    ax.grid(False)
    fig.tight_layout()
    save(fig, out, "figA2b_value")
    plt.close(fig)
    return {"c_s": round(c, 3), "r_s": round(r_, 4), "w_s": round(w, 4),
            "p_threshold_10gb_max": round((w + 8.84 / 32) / (c - r_), 3), "p_threshold_no_price": round(w / (c - r_), 4), "p_threshold_full": round((w + lam_gib / 32) / (c - r_), 3),
            "p_threshold_10pct": round((w + lam_gib / 32 / 0.1) / (c - r_), 3)}


def fig_restart(plt, out, restart_root):
    runs = sorted(glob.glob(os.path.join(restart_root, "*_restart", "restart.csv")))
    if not runs:
        return None
    df = pd.read_csv(runs[-1])
    order = [("resident", "KV in RAM", TEAL), ("restored", "Read back from SSD", SALMON), ("recomputed", "Recompute", BLUE)]
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    ax.grid(axis="x", visible=False)
    for i, (c, lab, col) in enumerate(order):
        v = df.loc[df.condition == c, "ttft_s"].values
        ax.bar(i, v.mean(), width=0.62, color=col, zorder=2)
        dots(ax, i, v)
        ax.text(i, v.max() + 0.5, f"{v.mean():.2f}", ha="center", va="bottom", fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels([o[1] for o in order], fontsize=8.5)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, df.ttft_s.max() * 1.25)
    ax.set_title("First turn after an engine restart, TTFT (s)", pad=10)
    fig.tight_layout()
    save(fig, out, "w4_restart")
    plt.close(fig)
    return {"run": os.path.dirname(runs[-1]), "identical_tokens": bool(df.same_tokens_all_three.all()),
            **{c: list(df.loc[df.condition == c, "ttft_s"]) for c, _, _ in order}}


def fig_return_model(plt, out):
    """p (return within H) vs idle time, the model the relief runs use (llm_load.kvthrift_parts), with and
    without the reuse history (reuse count R = 0 and 3)."""
    from types import SimpleNamespace
    from .llm_load import kvthrift_parts
    a = SimpleNamespace(write_budget_gb=None, max_write_gb=10.0, victim_order="value", admission="value",
                        think="wildchat", think_scale=0.1, think_min_s=2.0, think_max_s=60.0, return_history=False)
    m = kvthrift_parts(a)["survival"]
    a.return_history = True
    mh = kvthrift_parts(a)["survival"]
    x = np.unique(np.round(np.logspace(0, np.log10(600), 160), 2))
    fig, ax = plt.subplots(figsize=(4.4, 2.7))
    ax.plot(x, [m.p_return(v) for v in x], color=SALMON, lw=2.0, zorder=3, label="KVThrift: idle time only")
    for r, ls in ((0, (0, (5, 2))), (3, (0, (1.5, 1.5)))):
        ax.plot(x, [mh.p_return(v, reuse=r) for v in x], color=BLUE, lw=1.3, ls=ls, zorder=2,
                label=f"with history, R = {r}" + (" (no return yet)" if r == 0 else " (returned 3 times so far)"))
    marks = [1, 10, 30, 60, 300]
    for v in marks:
        pv = m.p_return(v)
        ax.scatter(v, pv, s=18, zorder=4, facecolor="white", edgecolor=AXIS, linewidth=0.8)
        ax.text(v * 1.12, pv + 0.025, f"{pv:.2f}", fontsize=8.5, fontweight="bold", color=TEXT)
    ax.set_xscale("log")
    ax.set_xticks([1, 10, 60, 300, 600])
    ax.set_xticklabels(["1 s", "10 s", "1 min", "5 min", "10 min"])
    ax.set_xlim(1, 600)
    ax.set_ylim(0, 0.8)
    ax.set_xlabel("Idle time since the last reply")
    ax.set_ylabel("p (returns within H)")
    # no title inside the graphic (MLSys style); the caption gives the data (gaps, pi0, H)
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, out, "fig3_return_model")
    plt.close(fig)
    return {"p": {f"{v} s": round(m.p_return(v), 3) for v in marks}, "pi0": m.pi0(), "gaps": len(m.gaps),
            "horizon_s": m.horizon_s}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=os.path.join(RUNS, "relief_warm"))
    ap.add_argument("--restart", default=os.path.join(RUNS, "restart"))
    ap.add_argument("--budget", default=os.path.join(RUNS, "relief_budget2"))
    ap.add_argument("--out-root", default=str(REPORTS))
    a = ap.parse_args()
    found, left = find_runs(a.root)
    found = {k: d for k, d in found.items() if k[0] in ARM or k[0] in EXTRA}
    rows, loaded = [], {}
    for (arm, seed), d in sorted(found.items()):
        row, _, _, r = summarize(arm, d)
        if arm in ARM:
            rows.append(row)
        loaded[(arm, seed)] = r
    ARM.update({k: v for k, v in EXTRA.items() if k not in ARM})
    rows = pd.DataFrame(rows)
    tab = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_poster")
    out = os.path.join(tab, "figures")
    os.makedirs(out)
    plt = style()
    nums = {"s1": fig_ssd_ablation(plt, out, loaded, rows), "s2": fig_below_reserve(plt, out, loaded)}
    fig_swap(plt, out, loaded, rows, 1)
    fig_timeline(plt, out, loaded, 1)
    fig_workload(plt, out, loaded)
    nums["released_share"] = fig_released_share(plt, out, rows)
    nums["value"] = fig_value(plt, out)
    nums["w4"] = fig_restart(plt, out, a.restart)
    nums["return_model"] = fig_return_model(plt, out)
    nums["order_where"] = fig_order_where(plt, out, loaded, rows)
    bfound, _ = find_runs(a.budget)
    brows = pd.DataFrame([summarize(arm, d)[0] for (arm, seed), d in sorted(bfound.items())])
    # share, not count: the arms had different numbers of turns whose KV had been released
    brows["from_ssd_pct"] = 100 * brows.released_from_back / brows.released_turns
    nums["vs_storeall"] = fig_vs_storeall(plt, out, rows, brows)
    rows.to_csv(os.path.join(tab, "numbers.csv"), index=False)
    json.dump({"experiment": "poster_figures", "root": a.root, "numbers": nums,
               "runs": {f"{k[0]} s{k[1]}": os.path.basename(d) for k, d in found.items()},
               "left_out": [[os.path.relpath(d, a.root), why] for d, why in left]},
              open(os.path.join(tab, "meta.json"), "w"), indent=2, default=float)
    print("written:", tab)


if __name__ == "__main__":
    main()
