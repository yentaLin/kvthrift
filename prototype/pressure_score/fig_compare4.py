"""Report figures: pure vllm-metal vs mzCache-style vs watermark vs watermark + KVThrift scoring
(real.md 7.13, 7.15, 7.17, 7.18).  Same workload (formal 1b setting: Llama-3.1-8B, 6 WildChat
conversations, other app ramps to 3 GiB at 50 MiB/s from 180 s), seeds 1 and 2.

    python -m pressure_score.fig_compare4 [pressure_score/results/policy_1b]

Writes results/<UTC>_1b_fig_compare4/:
    fig1_llm_serving.png   TTFT, TPOT, throughput, goodput per strategy (bar = mean of the seeds, dots = seeds)
    fig2_memory_seed1.png  available memory and cumulative swap over time (x-y), seed 1
    fig2_memory_seed2.png  the same, seed 2
    fig3_time_to_stop.png  how long each run lasted before a safety stop, and why it stopped
    serving.csv, timeseries.csv, stops.csv   every number the figures draw
    meta.json

LLM metrics are each run's whole window (comparable as medians and rates: runs last different
times); ttft_user and TPOT use the same boundaries for both engines (compare_policy).  Colors follow
the strategy, never its rank (fixed categorical order; checked with the dataviz validator: all checks
pass, contrast WARN for aqua and yellow, so every series is also labelled directly).
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from .compare_policy import metrics, policy_label, run_frames, workload

HERE = os.path.dirname(os.path.abspath(__file__))
# label in the run -> (display name, color); the color is fixed per strategy
STRATEGIES = [
    ("vllm-metal[kv 16384 tok]", "Pure vllm-metal", "#eda100"),
    ("mzcache", "mzCache-style", "#1baf7a"),
    ("watermark", "Watermark only", "#2a78d6"),
    ("watermark[order value,admission value]", "Ours (Watermark + KVThrift)", "#eb6834"),
]
SHORT = ["Pure\nvllm-metal", "mzCache-\nstyle", "Watermark\nonly", "Ours (Watermark\n+ KVThrift)"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e2dc", "#fcfcfb"


def find_runs(root):
    """{(label, seed): run dir} for the formal workload (the one the formal watermark runs used)."""
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.exists(os.path.join(d, "llm.csv")):
            continue
        m = json.load(open(os.path.join(d, "meta.json")))
        if not m.get("valid", True):
            continue
        s = m["settings"]
        runs.setdefault((policy_label(s), s["seed"], workload(s)), d)
    ref = next(w for (lab, seed, w) in runs if lab == "watermark" and dict(w)["app_mib"] == 3072)
    return {(lab, seed): d for (lab, seed, w), d in runs.items() if w == ref}, ref


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def fig_serving(out, runs):
    import matplotlib.pyplot as plt
    rows = []
    for lab, name, color in STRATEGIES:
        for seed in (1, 2):
            d = runs.get((lab, seed))
            if d is None:
                continue
            m = metrics(d)
            rows.append({"strategy": name, "seed": seed, "run": os.path.basename(d), "window_s": m["window_s"],
                         "ttft_user_median_s": m["ttft_user_median_s"], "tpot_median_ms": m["tpot_median_ms"],
                         "turns_per_min": m["turns_per_min"], "output_tok_per_s": m["output_tok_per_s"],
                         "goodput_turns_per_min": m["goodput_turns_per_min"], "slo_attainment": m["slo_attainment"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "serving.csv"), index=False)
    panels = [("ttft_user_median_s", "TTFT, median (s)", "{:.2f}"),
              ("tpot_median_ms", "TPOT, median (ms)", "{:.0f}"),
              ("turns_per_min", "Throughput (turns / min)", "{:.1f}"),
              ("goodput_turns_per_min", "Goodput (turns / min within SLO)", "{:.1f}")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), dpi=200, facecolor=SURFACE)
    names = [n for _, n, _ in STRATEGIES]
    for ax, (col, title, fmt) in zip(axes, panels):
        style(ax)
        for i, (_, name, color) in enumerate(STRATEGIES):
            v = df.loc[df["strategy"] == name, col].dropna()
            if not len(v):
                continue
            ax.bar(i, v.mean(), width=0.62, color=color, edgecolor=SURFACE, linewidth=2)
            ax.scatter([i] * len(v), v, s=14, color=INK, zorder=3, linewidths=0)
            ax.text(i, v.mean(), fmt.format(v.mean()), ha="center", va="bottom", fontsize=7.5, color=INK,
                    bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1))
        ax.set_title(title, fontsize=9, color=INK, loc="left")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(SHORT, fontsize=7, color=INK2)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
    fig.suptitle("LLM serving: Llama-3.1-8B, 6 WildChat conversations, other app ramps to 3 GiB "
                 "(bar = mean of 2 seeds, dots = seeds; each run's whole window)", fontsize=9.5, color=INK,
                 x=0.01, ha="left")
    fig.text(0.01, 0.01, "SLO: TTFT <= 2 x (7.84 ms x new prompt tokens + 0.5 s) and TPOT <= 160 ms. "
             "vllm-metal times at the client (HTTP included); the others inside the replay loop.",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(os.path.join(out, "fig1_llm_serving.png"), facecolor=SURFACE)
    plt.close(fig)
    return df


def fig_memory(out, runs, seed):
    import matplotlib.pyplot as plt
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(10, 6.2), dpi=200, sharex=True, facecolor=SURFACE,
                                 gridspec_kw={"height_ratios": [1.2, 1]})
    rows, line, t_app = [], None, None
    ends = {}
    for lab, name, color in STRATEGIES:
        d = runs.get((lab, seed))
        if d is None:
            continue
        meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
        w = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= t1)].copy()
        w["t"] = w["t_mono"] - t0
        # counted from the sampler's first row, like the safety stop (it includes the baseline seconds)
        w["swap"] = w["swapout_mib"]
        line = s.get("floor_frac", 0.10) * total + s.get("reserve_mib", 1024.0)
        t_app = (meta["t_app"] - t0) if meta.get("t_app") is not None else t_app
        a0.plot(w["t"], w["avail_mib"] / 1024, color=color, lw=1.4)
        a1.plot(w["t"], w["swap"], color=color, lw=2)
        a1.scatter([w["t"].iloc[-1]], [w["swap"].iloc[-1]], marker="x", s=40, color=color, zorder=4, linewidths=2)
        ends[name] = (w["t"].iloc[-1], w["swap"].iloc[-1], color)
        for r in w.itertuples():
            rows.append({"strategy": name, "seed": seed, "t_s": round(r.t, 2), "avail_mib": round(r.avail_mib, 1),
                         "swap_written_mib": round(r.swap, 1)})
    for ax in (a0, a1):
        style(ax)
        if t_app is not None:
            ax.axvline(t_app, color=INK2, ls=":", lw=1)
    a0.axhline(line / 1024, color=INK2, ls="--", lw=1)
    a0.text(4, line / 1024 - 0.12, "floor + reserve (F + R)", fontsize=7.5, color=INK2,
            va="top", bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1), zorder=5)
    if t_app is not None:
        a0.text(t_app + 4, a0.get_ylim()[1] * 0.97, "other app opens", fontsize=7.5, color=INK2, va="top")
    a1.axhline(2048, color=INK2, ls="--", lw=1)
    a1.text(4, 2048 + 40, "swap safety stop (2 GiB)", fontsize=7.5, color=INK2)
    # direct labels at each line's end, nudged apart so they do not collide
    placed = []
    for name, (x, y, color) in sorted(ends.items(), key=lambda kv: kv[1][1]):
        yy = y
        while any(abs(yy - p) < 140 for p in placed):
            yy += 140
        placed.append(yy)
        a1.annotate(name, (x, y), xytext=(x + 6, yy), fontsize=7.5, color=INK, va="center",
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.8))
    a0.set_ylabel("Available memory (GiB)", fontsize=8.5, color=INK)
    a1.set_ylabel("Swap written (MiB)", fontsize=8.5, color=INK)
    a1.set_xlabel("Seconds since the LLM workload started", fontsize=8.5, color=INK)
    a1.set_xlim(0, max(e[0] for e in ends.values()) + 95)
    handles = [plt.Line2D([], [], color=c, lw=2, label=n) for _, n, c in STRATEGIES]
    a0.legend(handles=handles, fontsize=7.5, frameon=False, loc="upper right", ncol=2)
    fig.suptitle(f"Memory pressure over time, seed {seed} (x: run stopped; swap counted from before the "
                 "baseline, as the safety stop counts it)", fontsize=9.5, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(os.path.join(out, f"fig2_memory_seed{seed}.png"), facecolor=SURFACE)
    plt.close(fig)
    return rows


def fig_stops(out, runs):
    import matplotlib.pyplot as plt
    rows = []
    for lab, name, color in STRATEGIES:
        for seed in (1, 2):
            d = runs.get((lab, seed))
            if d is None:
                continue
            m = metrics(d)
            err = os.path.join(d, "llm_stderr.log")      # older runs logged a misleading exit message: read stderr
            wrote_cap = "max-write-gb" in (m["engine_exit"] or "") or (
                os.path.exists(err) and "max-write-gb" in open(err, errors="replace").read())
            why = "SSD write cap (5 GB)" if wrote_cap else \
                  ("swap safety stop (2 GiB)" if "swapped out" in (m["safety_stop"] or "") else
                   (m["safety_stop"] or m["engine_exit"] or "window end"))
            rows.append({"strategy": name, "seed": seed, "stopped_at_s": m["window_s"], "reason": why})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "stops.csv"), index=False)
    fig, ax = plt.subplots(figsize=(9, 3.2), dpi=200, facecolor=SURFACE)
    style(ax)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.grid(axis="y", visible=False)
    markers = {"swap safety stop (2 GiB)": "o", "SSD write cap (5 GB)": "^"}
    for i, (_, name, color) in enumerate(STRATEGIES):
        x = df[df["strategy"] == name]
        for r in x.itertuples():
            ax.scatter(r.stopped_at_s, i, s=70, color=color, marker=markers.get(r.reason, "s"), zorder=3,
                       edgecolors=SURFACE, linewidths=1.5)
        if len(x):
            ax.text(x["stopped_at_s"].max() + 12, i, f"{x['stopped_at_s'].min():.0f}-{x['stopped_at_s'].max():.0f} s",
                    va="center", fontsize=7.5, color=INK)
    ax.axvline(180, color=INK2, ls=":", lw=1)
    ax.text(183, len(STRATEGIES) - 0.55, "other app opens", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(STRATEGIES)))
    ax.set_yticklabels([n for _, n, _ in STRATEGIES], fontsize=8, color=INK)
    ax.set_xlim(0, 640)
    ax.set_ylim(-0.6, len(STRATEGIES) - 0.4)
    ax.set_xlabel("Seconds since the LLM workload started (600 s planned)", fontsize=8.5, color=INK)
    handles = [plt.Line2D([], [], marker=m, ls="", color=INK2, label=k, markersize=7) for k, m in markers.items()]
    ax.legend(handles=handles, fontsize=7.5, frameon=False, loc="lower right")
    fig.suptitle("How long each run lasted before a safety stop (one marker per seed)", fontsize=9.5, color=INK,
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(out, "fig3_time_to_stop.png"), facecolor=SURFACE)
    plt.close(fig)
    return df


def main():
    import matplotlib
    matplotlib.use("Agg")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=os.path.join(HERE, "results", "policy_1b"))
    ap.add_argument("--out-root", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    runs, ref = find_runs(a.root)
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1b_fig_compare4")
    os.makedirs(out)
    serving = fig_serving(out, runs)
    ts = []
    for seed in (1, 2):
        ts += fig_memory(out, runs, seed)
    pd.DataFrame(ts).to_csv(os.path.join(out, "timeseries.csv"), index=False)
    stops = fig_stops(out, runs)
    json.dump({"experiment": "1b_fig_compare4", "root": a.root, "workload": dict(ref),
               "runs": {f"{lab} s{seed}": os.path.basename(d) for (lab, seed), d in sorted(runs.items())
                        if lab in [x[0] for x in STRATEGIES]}}, open(os.path.join(out, "meta.json"), "w"), indent=2,
              default=str)
    with pd.option_context("display.width", 200):
        print(serving.drop(columns=["run"]).to_string(index=False))
        print(stops.to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
