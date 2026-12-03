"""Paper figures (NeurIPS / ICML style) for the four-strategy comparison: pure vllm-metal,
mzCache-style, watermark only, ours (watermark + KVThrift scoring).

    python -m benchmarks.pressure.paper_figs [results/pressure/policy_1b]

Figures carry no titles or explanatory text: what they show is in captions.md, for
the paper's captions.  Vector PDF plus a 300 dpi PNG of each; every number is in the CSVs next to
them.  Times serif, 8 pt text, column widths 3.25 in (single) and 6.75 in (double), light marks.

Writes results/<UTC>_1b_paper_figs/:
    stop.pdf          time each run lasted before a safety stop, by stop cause      (single column)
    memory.pdf        available memory and swap written over time, seed 1 and 2     (double column)
    serving.pdf       TTFT, TPOT, throughput, goodput                               (double column)
    cdf.pdf           CDFs of TTFT and TPOT over every served turn                  (double column)
    *.csv, captions.md, meta.json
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
from benchmarks.paths import RESULTS
SHORT = {"Pure vllm-metal": "vLLM-Metal", "mzCache-style": "mzCache-style",
         "Watermark only": "Watermark only", "Ours (Watermark + KVThrift)": "Ours (Watermark + KVThrift)"}
COL1, COL2 = 3.25, 6.75

STRATEGIES = [
    ("vllm-metal[kv 16384 tok]", "Pure vllm-metal", "#eda100"),
    ("mzcache", "mzCache-style", "#1baf7a"),
    ("watermark", "Watermark only", "#2a78d6"),
    ("watermark[order value,admission value]", "Ours (Watermark + KVThrift)", "#eb6834"),
]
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


def paper_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.direction": "out", "ytick.direction": "out", "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.2, "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": True, "grid.color": "#e4e2dc", "grid.linewidth": 0.5,
        "axes.axisbelow": True})
    return plt


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"), dpi=300)


def strategy_runs(runs):
    for lab, name, color in STRATEGIES:
        for seed in (1, 2):
            if (lab, seed) in runs:
                yield lab, SHORT[name], color, seed, runs[(lab, seed)]


def fig_stop(plt, out, runs):
    rows = []
    for lab, name, color, seed, d in strategy_runs(runs):
        m = metrics(d)
        err = os.path.join(d, "llm_stderr.log")
        cap = "max-write-gb" in (m["engine_exit"] or "") or (os.path.exists(err) and "max-write-gb" in open(err, errors="replace").read())
        rows.append({"strategy": name, "seed": seed, "stopped_at_s": m["window_s"],
                     "cause": "SSD write cap" if cap else ("swap limit" if "swapped out" in (m["safety_stop"] or "") else "other")})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "stop.csv"), index=False)
    fig, ax = plt.subplots(figsize=(COL1, 1.45))
    ax.grid(axis="y", visible=False)
    names = [SHORT[n] for _, n, _ in STRATEGIES]
    mk = {"swap limit": "o", "SSD write cap": "^", "other": "s"}
    for i, (_, n, color) in enumerate(STRATEGIES):
        for r in df[df["strategy"] == SHORT[n]].itertuples():
            ax.scatter(r.stopped_at_s, i, s=22, marker=mk[r.cause], color=color, edgecolors="white", linewidths=0.6, zorder=3)
    ax.axvline(180, color="0.45", ls=":", lw=0.8)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlim(0, 620)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("Time until stop (s)")
    h = [plt.Line2D([], [], marker=m, ls="", color="0.35", label=k, markersize=4) for k, m in mk.items() if k in set(df["cause"])]
    ax.legend(handles=h, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    save(fig, out, "stop")
    plt.close(fig)
    return df


def fig_memory(plt, out, runs):
    fig, axes = plt.subplots(2, 2, figsize=(COL2, 2.9), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
    rows = []
    for j, seed in enumerate((1, 2)):
        a0, a1 = axes[0, j], axes[1, j]
        line = t_app = None
        for lab, name, color in STRATEGIES:
            d = runs.get((lab, seed))
            if d is None:
                continue
            meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
            w = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= t1)]
            t = w["t_mono"] - t0
            line = s.get("floor_frac", 0.10) * total + s.get("reserve_mib", 1024.0)
            t_app = meta["t_app"] - t0 if meta.get("t_app") is not None else t_app
            a0.plot(t, w["avail_mib"] / 1024, color=color, lw=0.7, label=SHORT[name])
            a1.plot(t, w["swapout_mib"] / 1024, color=color, lw=1.2)
            a1.plot(t.iloc[-1], w["swapout_mib"].iloc[-1] / 1024, marker="x", ms=4, color=color, mew=1.2)
            rows += [{"strategy": SHORT[name], "seed": seed, "t_s": round(a, 2), "avail_mib": round(b, 1),
                      "swap_written_mib": round(c, 1)} for a, b, c in zip(t, w["avail_mib"], w["swapout_mib"])]
        a0.axhline(line / 1024, color="0.25", ls="--", lw=0.7)
        a1.axhline(2.0, color="0.25", ls="--", lw=0.7)
        for ax in (a0, a1):
            ax.axvline(t_app, color="0.45", ls=":", lw=0.8)
        a0.set_ylim(0.8, 6.2)
        a1.set_ylim(-0.05, 2.35)
        a0.set_title(f"Seed {seed}", loc="left", pad=2)
        a1.set_xlabel("Time (s)")
        a1.set_xlim(0, 600)
    axes[0, 0].set_ylabel("Available (GiB)")
    axes[1, 0].set_ylabel("Swap written (GiB)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.04), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(h_pad=0.4, w_pad=1.0)
    save(fig, out, "memory")
    plt.close(fig)
    pd.DataFrame(rows).to_csv(os.path.join(out, "memory.csv"), index=False)


def fig_serving(plt, out, runs):
    rows = []
    for lab, name, color, seed, d in strategy_runs(runs):
        m = metrics(d)
        rows.append({"strategy": name, "seed": seed, "ttft_s": m["ttft_user_median_s"], "tpot_ms": m["tpot_median_ms"],
                     "throughput_turns_per_min": m["turns_per_min"], "goodput_turns_per_min": m["goodput_turns_per_min"],
                     "slo_attainment": m["slo_attainment"]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "serving.csv"), index=False)
    panels = [("ttft_s", "TTFT (s)"), ("tpot_ms", "TPOT (ms)"), ("throughput_turns_per_min", "Throughput (turns/min)"),
              ("goodput_turns_per_min", "Goodput (turns/min)")]
    fig, axes = plt.subplots(1, 4, figsize=(COL2, 1.55))
    names = [SHORT[n] for _, n, _ in STRATEGIES]
    for ax, (col, ylab) in zip(axes, panels):
        ax.grid(axis="x", visible=False)
        for i, (_, n, color) in enumerate(STRATEGIES):
            v = df.loc[df["strategy"] == SHORT[n], col].dropna()
            if len(v):
                ax.bar(i, v.mean(), width=0.7, color=color, edgecolor="white", linewidth=0.6, label=SHORT[n])
                ax.errorbar(i, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none",
                            ecolor="0.2", elinewidth=0.6, capsize=1.5)
        ax.set_ylabel(ylab)
        ax.set_xticks([])
        ax.margins(x=0.08)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.1), handlelength=1.0, columnspacing=1.2)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "serving")
    plt.close(fig)
    return df


def fig_cdf(plt, out, runs):
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.75))
    for lab, name, color in STRATEGIES:
        parts = []
        for seed in (1, 2):
            d = runs.get((lab, seed))
            if d is None:
                continue
            meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
            l = llm[(llm["t_mono"] >= t0) & (llm["t_mono"] <= t1)]
            if "error" in l:
                l = l[l["error"].fillna("").astype(str) == ""]
            ttft = (l["t_mono"] - l["t_start"]) - (l["total_s"] - l["ttft_s"])
            tpot = l["tpot_s"] if "tpot_s" in l else (l["total_s"] - l["ttft_s"]) / (l["new_tokens"] - 1).clip(lower=1)
            parts.append(pd.DataFrame({"ttft_s": ttft.values, "tpot_ms": tpot.values * 1e3, "seed": seed}))
        if not parts:
            continue
        x = pd.concat(parts)
        x["strategy"] = SHORT[name]
        rows.append(x)
        for ax, col in zip(axes, ("ttft_s", "tpot_ms")):
            v = np.sort(x[col].dropna().values)
            ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=color, lw=1.2, label=SHORT[name])
    axes[0].set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter
    axes[0].xaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10]))
    axes[0].xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_xlabel("TTFT (s)")
    axes[1].set_xlabel("TPOT (ms)")
    axes[1].set_xlim(60, 220)
    for ax in axes:
        ax.set_ylabel("CDF")
        ax.set_ylim(0, 1.01)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.08), handlelength=1.6, columnspacing=1.2)
    fig.tight_layout(w_pad=2.0)
    save(fig, out, "cdf")
    plt.close(fig)
    pd.concat(rows).to_csv(os.path.join(out, "cdf.csv"), index=False)


CAPTIONS = """# Figure captions (paper text; the figures themselves carry none)

Setting for all four: Llama-3.1-8B-Instruct (4-bit) on a 16 GB M-series Mac; six interleaved WildChat
conversations with think times drawn from WildChat reply gaps (x0.1, clipped to 2-60 s); an idle-return
victim (64 MiB hot, 1 GiB cold, incompressible, revisited every 20 s); a second application that
ramps to 3 GiB of incompressible memory at 50 MiB/s from t = 180 s (dotted line). Seeds 1 and 2,
each after a reboot. vLLM-Metal: `vllm serve` with a fixed paged KV pool of 16,384 tokens (2 GiB),
no offloading. mzCache-style: release 15% / 25% of the KV when macOS pressure rises to warning /
critical, LRU, FP16 to SSD, weights resident. Watermark only (ablation of ours): release in 192 MiB batches whenever
free + inactive memory falls below a floor (10% of RAM) + 1 GiB reserve + the next turn's need,
LRU, FP16 to SSD. Ours (Watermark + KVThrift): the same amounts, with the victim block and the action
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
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=os.path.join(RESULTS, "pressure", "policy_1b"))
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "pressure"))
    a = ap.parse_args()
    plt = paper_style()
    runs, ref = find_runs(a.root)
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1b_paper_figs")
    os.makedirs(out)
    fig_stop(plt, out, runs)
    fig_memory(plt, out, runs)
    fig_serving(plt, out, runs)
    fig_cdf(plt, out, runs)
    open(os.path.join(out, "captions.md"), "w").write(CAPTIONS)
    json.dump({"experiment": "1b_paper_figs", "root": a.root, "workload": dict(ref),
               "runs": {f"{lab} s{seed}": os.path.basename(d) for (lab, seed), d in sorted(runs.items())
                        if lab in [x[0] for x in STRATEGIES]}}, open(os.path.join(out, "meta.json"), "w"), indent=2, default=str)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
