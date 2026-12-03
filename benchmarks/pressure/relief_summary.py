"""Two comparisons from the pressure-relief runs, one figure each, in the paper style:

    baselines   Ours (Watermark + KVThrift) vs vLLM-Metal vs mzCache-style
    ablation    Ours vs Watermark, drop all vs Watermark, store all (to the SSD)

    python -m benchmarks.pressure.relief_summary [RELIEF_DIR]       default: results/relief

Top row: a few metrics, one marker per seed (bar = mean of the seeds).  Bottom row: a timeline per
seed of the normalized TTFT, i.e. TTFT / (alpha x new tokens + 0.5 s), the rolling median over 5
turns (WildChat turns only): 1 means no delay beyond prefilling the turn's new tokens, 2 is the
SLO.  Shaded: the other app is open.  A cross ends a run stopped by the swap limit.

Writes results/<UTC>_1b_relief_summary/ (baselines.pdf/png, ablation.pdf/png, summary.csv,
timeline_norm.csv, captions.md, meta.json).  Reads only the runs' CSVs.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from .compare_policy import SLO, model_alpha
from .paper_figs import COL2, paper_style, save
from .timeline import load, phases, returns

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import RESULTS
# key -> (label, color); colors fixed per strategy across both figures
STRATS = {
    "ours": ("Ours (Watermark + KVThrift)", "#eb6834"),
    "vllm": ("vLLM-Metal", "#eda100"),
    "mzcache": ("mzCache-style", "#1baf7a"),
    "store": ("Watermark, store all", "#2a78d6"),
    "drop": ("Watermark, drop all", "#52514e"),
}
FIGS = {"baselines": ["ours", "vllm", "mzcache"], "ablation": ["ours", "store", "drop"]}
SHORT = {"ours": "Ours", "vllm": "vLLM-Metal", "mzcache": "mzCache", "store": "Store all", "drop": "Drop all"}


def key_of(s) -> str:
    if s.get("engine") == "vllm":
        return "vllm"
    if s["policy"] == "mzcache":
        return "mzcache"
    if s["policy"] == "watermark":
        return {("value", "value"): "ours", ("always", "lru"): "store", ("never", "lru"): "drop"}.get(
            (s.get("admission", "always"), s.get("victim_order", "lru")))
    return s["policy"]


def collect(root):
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "*", "meta.json"))):
        d = os.path.dirname(d)
        m = json.load(open(os.path.join(d, "meta.json")))
        s = m["settings"]
        if not s.get("return_build_s") or not m.get("valid", True):
            continue                              # only the formal relief workload (7.21)
        k = key_of(s)
        if k in STRATS:
            runs[(k, s["seed"])] = d               # the latest run per (strategy, seed)
    return runs


def summarize(k, seed, d):
    r = load(d)
    ph = {p["phase"]: p for p in phases(r)}
    rt = returns(r)
    l = r["turns"][r["turns"]["role"] == "chat"]
    stopped = bool(r["meta"].get("abort_reason"))
    open_ = r["t_open"]
    lasted = (r["end"] - open_) if np.isfinite(open_) else np.nan
    swap_p = r["swap_at"](r["end"]) - r["swap_at"](open_) if np.isfinite(open_) else np.nan
    written = sum(p.get("written_ssd_mib", 0.0) for p in ph.values())
    alpha = model_alpha(r["s"].get("model", ""))
    l = l.assign(norm=l["ttft_user"] / (alpha * l["n_new"] + SLO["base_s"]))
    row = {"strategy": SHORT[k], "seed": seed, "stopped": stopped,
           "s_after_app_open": round(lasted, 1), "swap_after_app_open_mib": round(swap_p, 0),
           "tpot_median_ms": round(float(l["tpot_ms"].median()), 1),
           "norm_ttft_median": round(float(l["norm"].median()), 2),
           "goodput_under_pressure": ph.get("during", {}).get("goodput_turns_per_min", np.nan),
           "recovery_s": ph.get("before", {}).get("recovery_s", np.nan),
           "ssd_written_gib": round(written / 1024, 2),
           "return_ttft_s": [x["ttft_s"] for x in rt], "return_kind": [x["kind"] for x in rt]}
    tl = l[["t", "norm"]].sort_values("t")
    tl = tl.assign(roll=tl["norm"].rolling(5, min_periods=3).median(), strategy=SHORT[k], seed=seed)
    return row, tl, r


def dots(ax, keys, rows, col, log=False):
    """One marker per seed (cross if the run was stopped), a thin bar at the mean of the seeds."""
    for i, k in enumerate(keys):
        xs = [x for x in rows if x["key"] == k]
        vals = [v for x in xs for v in (x[col] if isinstance(x[col], list) else [x[col]]) if pd.notna(v)]
        if vals:
            ax.bar(i, np.mean(vals), width=0.55, color=STRATS[k][1], alpha=0.25, lw=0, zorder=1)
        for j, x in enumerate(xs):
            v = x[col] if isinstance(x[col], list) else [x[col]]
            for n, y in enumerate(v):
                if pd.isna(y):
                    continue
                off = (j - 0.5) * 0.22 + (n - (len(v) - 1) / 2) * 0.08
                ax.scatter(i + off, y, s=16 if not x["stopped"] else 22, marker="x" if x["stopped"] else "o",
                           color=STRATS[k][1], lw=1.0 if x["stopped"] else 0.4,
                           edgecolors=None if x["stopped"] else "white", zorder=3)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([SHORT[k] for k in keys])
    ax.grid(axis="x", visible=False)
    if log:
        from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


PANELS = {
    "baselines": [("s_after_app_open", "Survived after app opens (s)", False),
                  ("swap_after_app_open_mib", "Swap after app opens (MiB)", False),
                  ("tpot_median_ms", "TPOT, median (ms)", False)],
    "ablation": [("return_ttft_s", "Return TTFT (s)", True),
                 ("goodput_under_pressure", "Goodput, app open (turns/min)", False),
                 ("ssd_written_gib", "SSD written (GiB)", False)],
}


def figure(plt, out, name, rows, tls, opens):
    keys = FIGS[name]
    fig = plt.figure(figsize=(COL2, 3.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1.05], hspace=0.55, wspace=1.4)
    for p, (col, ylab, log) in enumerate(PANELS[name]):
        ax = fig.add_subplot(gs[0, 2 * p:2 * p + 2])
        dots(ax, keys, rows, col, log)
        ax.set_ylabel(ylab)
        if col == "s_after_app_open":
            ax.axhline(300, color="0.45", ls=":", lw=0.8)        # the window ends 300 s after the app opens
        if col == "return_ttft_s":
            ax.set_ylim(1, 80)
    for j, seed in enumerate((1, 2)):
        ax = fig.add_subplot(gs[1, 3 * j:3 * j + 3])
        if seed in opens:
            ax.axvspan(*opens[seed], color="#e9e6df", lw=0, zorder=0)
        for k in keys:
            t = tls.get((k, seed))
            if t is None or not len(t):
                continue
            ax.plot(t["t"], t["roll"], color=STRATS[k][1], lw=1.1, label=STRATS[k][0], zorder=2)
            row = next(x for x in rows if x["key"] == k and x["seed"] == seed)
            if row["stopped"]:
                last = t.dropna(subset=["roll"]).iloc[-1]
                ax.scatter(last["t"], last["roll"], marker="x", s=24, color=STRATS[k][1], lw=1.2, zorder=3)
        ax.axhline(1, color="0.35", lw=0.6)
        ax.axhline(SLO["k_ttft"], color="#B03A2E", ls="--", lw=0.6)
        ax.set_yscale("log")
        from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlim(0, 480)
        ax.set_ylim(0.4, 6)
        ax.set_xlabel("Time (s)")
        ax.set_title(f"Seed {seed}", loc="left", pad=2)
        if j == 0:
            ax.set_ylabel("Normalized TTFT")
    h, l = fig.axes[-1].get_legend_handles_labels()
    if not h:
        h, l = fig.axes[-2].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.02))
    save(fig, out, name)
    plt.close(fig)


CAPTIONS = """# Pressure relief: two comparisons (8B)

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
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=os.path.join(RESULTS, "pressure", "relief"))
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "pressure"))
    a = ap.parse_args()
    runs = collect(a.root)
    rows, tls, opens = [], {}, {}
    for (k, seed), d in sorted(runs.items()):
        row, tl, r = summarize(k, seed, d)
        row.update(key=k, run=os.path.basename(d))
        rows.append(row)
        tls[(k, seed)] = tl
        if np.isfinite(r["t_open"]) and np.isfinite(r["t_close"]):
            opens.setdefault(seed, (r["t_open"], r["t_close"]))
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1b_relief_summary")
    os.makedirs(out)
    pd.DataFrame(rows).drop(columns=["key"]).to_csv(os.path.join(out, "summary.csv"), index=False)
    pd.concat(tls.values()).to_csv(os.path.join(out, "timeline_norm.csv"), index=False)
    plt = paper_style()
    for name in FIGS:
        figure(plt, out, name, rows, tls, opens)
    open(os.path.join(out, "captions.md"), "w").write(CAPTIONS)
    json.dump({"experiment": "1b_relief_summary", "runs": {f"{k} s{s}": os.path.basename(d) for (k, s), d in runs.items()},
               "slo": SLO}, open(os.path.join(out, "meta.json"), "w"), indent=2)
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(pd.DataFrame(rows).drop(columns=["key", "run"]).to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
