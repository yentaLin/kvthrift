"""Poster-style figures (KVTHRIFT V7 poster: same panels, colours, metrics) from this Mac's runs.

    python -m benchmarks.pressure.poster_figures [results/runs/relief_warm] [--restart results/runs/restart]

Panels, as on the poster:
  s1_ssd_ablation   1. Storing KV avoids long return delays: return TTFT, app-open goodput, mean KV written
                    for Store All, KVThrift, Drop All; bar = mean, dots = seeds
                    (return TTFT: one dot per long return)
  s2_below_reserve  2. First 60 s after the app launches: time below reserve (%) and swap written (GiB),
                    bar = mean of seeds, points = seeds (x = stopped by the 2 GiB swap limit):
                    Store All, KVThrift, mzCache Trigger, No Release
  s2_swap_seed1     2. Cumulative macOS swap written, seed 1: vLLM-Metal, mzCache Trigger,
                    Store All, KVThrift (not on the poster's panel);
                    x marks where a run stopped (2 GiB swap limit)
  fig3_return_model return probability p vs idle time (the model the relief runs use; with reuse history dashed)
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
       "dropall": ("Drop All", BLUE), "mzcache": ("mzCache Trigger", MID), "none": ("No Release", LIGHT), "vllm": ("vLLM-Metal", BLUE)}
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
    arms = ["storeall", "kvthrift", "dropall"]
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
    arms = ["storeall", "kvthrift", "mzcache", "none"]
    runs = {a: sorted(s for b, s in loaded if b == a) for a in arms}
    start = {f"{a} s{s}": round(avail_at_open(loaded[(a, s)])) for a in arms for s in runs[a]}
    left = [k for k, v in start.items() if MAX_AVAIL_AT_OPEN_MIB and v > MAX_AVAIL_AT_OPEN_MIB]
    keep = {a: [s for s in runs[a] if f"{a} s{s}" not in left] for a in arms}
    below = {a: [below_reserve(loaded[(a, s)]) for s in keep[a]] for a in arms}
    swap = {a: [swap_after_open(loaded[(a, s)]) / 1024 for s in keep[a]] for a in arms}
    stop = {a: [stopped(loaded[(a, s)]) for s in keep[a]] for a in arms}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    bars(axes[0], arms, below, "Time below reserve (%)", fmt="{:.0f}%", top=100)
    bars(axes[1], arms, swap, "Swap written (GiB)", fmt="{:.2f}", top=3.2)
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
    h = [plt.Rectangle((0, 0), 1, 1, color=ARM[a][1], label=ARM[a][0]) for a in arms]
    h.append(plt.Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=AXIS, markersize=4.5,
                        label="one seed"))
    h.append(plt.Line2D([], [], ls="", marker="x", color=AXIS, markersize=5, label="seed stopped (2 GiB swap)"))
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), handlelength=1.3, fontsize=8.5)
    names = ", ".join(f"{ARM[k.split()[0]][0]} {k.split()[1]}" for k in left) or "none"
    fig.suptitle("First 60 s after app launch (or until the run stopped); bar = mean of all seeds"
                 + (f"\nLeft out: runs that opened the app with > {MAX_AVAIL_AT_OPEN_MIB} MiB free ({names})" if left else ""),
                 x=0.02, ha="left", fontsize=8.5, color=TEXT, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.1, 1, 0.97), w_pad=3)
    save(fig, out, "s2_below_reserve")
    plt.close(fig)
    return {"seeds": keep, "left_out": left, "rule_max_avail_at_open_mib": MAX_AVAIL_AT_OPEN_MIB,
            "avail_at_open_mib": start, "below_pct": below, "swap_gib": swap, "stopped": stop}


def fig_swap(plt, out, loaded, rows, seed=1):
    arms = [a for a in ("vllm", "mzcache", "storeall", "kvthrift") if (a, seed) in loaded]
    ls = {"vllm": (0, (2, 1.5)), "mzcache": (0, (7, 3)), "storeall": "-", "kvthrift": "-"}
    col = {"vllm": BLUE, "mzcache": MID, "storeall": TEAL, "kvthrift": SALMON}
    ends = []
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    t_open = None
    for a in arms:
        r = loaded[(a, seed)]
        sig = r["sig"].sort_values("t")
        y = (sig.swapout_mib - sig.swapout_mib.iloc[0]) / 1024
        ax.step(sig.t, y, where="post", color=col[a], ls=ls[a], lw=1.6, zorder=3)
        row = rows[(rows.strategy == a) & (rows.seed == seed)].iloc[0]
        end = float(sig.t.iloc[-1])
        ax.scatter(end, y.iloc[-1], marker="x", s=22, color=col[a], zorder=4)
        stop = " · stopped" if not row.survived else ""
        ly = float(y.iloc[-1]) + 0.12
        while any(abs(ly - e) < 0.16 for e in ends):
            ly += 0.17
        ends.append(ly)
        ax.text(end + (6 if end < 420 else -4), ly, f"{ARM[a][0]} · {end:.0f} s{stop}",
                fontsize=8.5, fontweight="bold", ha="left" if end < 420 else "right", color=TEXT)
        t_open = r["t_open"]
    ax.axhline(2.0, color="#555555", ls="--", lw=0.9)
    ax.text(ax.get_xlim()[1] if False else 590, 2.05, "2 GiB swap limit", ha="right", va="bottom", fontsize=8.5, color="#555555")
    if t_open is not None and np.isfinite(t_open):
        ax.axvline(t_open, color="#555555", ls=":", lw=0.9)
        ax.text(t_open - 4, 2.45, f"App launch · {t_open:.0f} s", ha="right", fontsize=8.5, color="#555555")
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 2.6)
    ax.set_xlabel("Time since LLM start (s)")
    ax.set_ylabel("Swap written (GiB)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Cumulative macOS swap · Seed {seed}", pad=8)
    fig.tight_layout()
    save(fig, out, f"s2_swap_seed{seed}")
    plt.close(fig)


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
    ax.plot(x, [m.p_return(v) for v in x], color=SALMON, lw=2.0, zorder=3, label="model used (idle time only)")
    for r, ls in ((0, (0, (5, 2))), (3, (0, (1.5, 1.5)))):
        ax.plot(x, [mh.p_return(v, reuse=r) for v in x], color=BLUE, lw=1.3, ls=ls, zorder=2,
                label=f"with reuse history, R = {r}")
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
    ax.set_title("Return probability vs idle time", pad=22)
    ax.text(0, 1.03, f"WildChat gaps x 0.1 ({len(m.gaps):,} gaps, min 2 s), pi0 = {m.pi0():.3f}, H = {m.horizon_s:.0f} s",
            transform=ax.transAxes, fontsize=7.5, color="#555555")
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
    ap.add_argument("--out-root", default=str(REPORTS))
    a = ap.parse_args()
    found, left = find_runs(a.root)
    found = {k: d for k, d in found.items() if k[0] in ARM}
    rows, loaded = [], {}
    for (arm, seed), d in sorted(found.items()):
        row, _, _, r = summarize(arm, d)
        rows.append(row)
        loaded[(arm, seed)] = r
    rows = pd.DataFrame(rows)
    tab = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_poster")
    out = os.path.join(tab, "figures")
    os.makedirs(out)
    plt = style()
    nums = {"s1": fig_ssd_ablation(plt, out, loaded, rows), "s2": fig_below_reserve(plt, out, loaded)}
    fig_swap(plt, out, loaded, rows, 1)
    nums["w4"] = fig_restart(plt, out, a.restart)
    nums["return_model"] = fig_return_model(plt, out)
    rows.to_csv(os.path.join(tab, "numbers.csv"), index=False)
    json.dump({"experiment": "poster_figures", "root": a.root, "numbers": nums,
               "runs": {f"{k[0]} s{k[1]}": os.path.basename(d) for k, d in found.items()},
               "left_out": [[os.path.relpath(d, a.root), why] for d, why in left]},
              open(os.path.join(tab, "meta.json"), "w"), indent=2, default=float)
    print("written:", tab)


if __name__ == "__main__":
    main()
