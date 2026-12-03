"""Every figure and table of the relief comparison, from the runs' CSVs.

    python -m benchmarks.pressure.figures [results/pressure/relief]

Runs are found as <root>/<strategy>/<run>/ (scripts/run.sh relief writes them there); the latest
valid run per strategy and seed is used, and a run whose workload differs from the others' is left
out.  Writes results/figures/<UTC>_relief/ (FIG_FORMAT=png, the default, or pdf):

    tradeoff        swap written while the app is open vs the slower long return; marker size = SSD written
    memory          available memory (2 s rolling median) and swap written over time, one column per seed
    slowdown        normalized TTFT over time: TTFT / (alpha x new tokens + 0.5 s), rolling median of 5 turns
    phases          goodput, TTFT p90 and swap written before / while / after the app is open
    returns         TTFT of each long-conversation return, marker = what it found
    cdf             TTFT of the chat turns while the app is open and after it closes
    timeline_s<n>   memory, KV location, TTFT and TPOT over time, one column per strategy
    runs.csv        one row per run: every number in the figures and tables
    phases.csv      one row per run and phase
    long_returns.csv  one row per long-conversation return
    tables.md       Table 1 (systems) and Table 2 (ablations); a cell is "seed 1 / seed 2"
    meta.json
"""

import argparse
import glob
import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd

from benchmarks.paths import RESULTS
from . import timeline
from .compare_policy import SLO, metrics, model_alpha, run_frames, workload
from .plot_style import COL1, COL2, log_axis, paper_style, save

# strategy folder -> name, colour (fixed categorical order), marker
ARMS = {
    "kvthrift": ("KVThrift", "#257de0", "o"),
    "volatile": ("KVThrift + Volatile", "#f47230", "D"),
    "mzcache": ("mzCache policy", "#00b894", "s"),
    "vllm": ("vLLM-Metal", "#f2a600", "v"),
    "storeall": ("Store all (LRU)", "#ee7fac", "^"),
    "dropall": ("Drop all", "#008a17", "P"),
    "none": ("No release", "#6a4ce2", "X"),
}
SYSTEMS = ["vllm", "mzcache", "kvthrift", "volatile"]
ABLATIONS = ["mzcache", "storeall", "dropall", "none", "kvthrift", "volatile"]
PHASES = {"before": "Before the app", "during": "App open", "after": "After it closes"}
KIND_MARK = {"in memory": "o", "read back": "s", "recomputed": "^", "unknown": "D"}
SHADE = "#e9e6df"


def find_runs(root):
    """{(strategy, seed): run dir} and the runs left out, with the reason."""
    found, left = {}, []
    for m in sorted(glob.glob(os.path.join(root, "*", "*", "meta.json"))):   # UTC-named: the latest wins
        d = os.path.dirname(m)
        arm, meta = os.path.basename(os.path.dirname(d)), json.load(open(m))
        if arm not in ARMS:
            left.append((d, f"unknown strategy folder {arm}"))
        elif not meta.get("valid", True) or not os.path.exists(os.path.join(d, "llm.csv")):
            left.append((d, "invalid or incomplete"))
        else:
            key = (arm, meta["settings"]["seed"])
            if key in found:
                left.append((found[key], "replaced by a later run"))
            found[key] = d
    work = {k: workload(json.load(open(os.path.join(d, "meta.json")))["settings"]) for k, d in found.items()}
    ref = Counter(work.values()).most_common(1)[0][0] if work else None
    for k in [k for k, w in work.items() if w != ref]:
        left.append((found.pop(k), "different workload"))
    return found, left


def volatile_stats(d, s):
    if s.get("volatile_idle_s") is None:
        return {}
    meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
    ck = pd.read_csv(os.path.join(d, "checks.csv"))
    ck, l = ck[(ck["t_mono"] >= t0) & (ck["t_mono"] <= t1)], llm[(llm["t_mono"] >= t0) & (llm["t_mono"] <= t1)]
    n = lambda x, k: int(x[k].fillna(0).sum()) if k in x else 0
    return {"volatile_parked_cols": n(ck, "parked_cols"),
            # purged columns are found either at a check or when their conversation returns
            "volatile_purged_cols": n(ck, "volatile_purged_cols") + n(l, "volatile_purged_cols"),
            "volatile_kept_cols": n(l, "volatile_kept_cols"),
            "volatile_peak_mib": round(float(ck["kv_volatile_mib"].max()), 1),
            "volatile_reclaim_max_ms": round(float(l["volatile_reclaim_s"].max()) * 1e3, 1)}


def summarize(arm, d):
    r = timeline.load(d)
    r["label"] = ARMS[arm][0]
    ph, rt, m = timeline.phases(r), timeline.returns(r), metrics(d)
    p = {x["phase"]: x for x in ph}
    g = lambda phase, k: p.get(phase, {}).get(k, np.nan)
    tot = lambda k: float(sum(x.get(k, 0) or 0 for x in ph))
    ret = pd.DataFrame(rt)
    after = r["meta"].get("after_load_state", {})
    chat = r["turns"][r["turns"]["role"] == "chat"]
    row = {"strategy": arm, "name": ARMS[arm][0], "seed": r["s"].get("seed"), "run": os.path.basename(d),
           "avail_after_load_mib": round(after.get("available_mib", np.nan)),
           "pressure_after_load": after.get("pressure_level"),
           "survived": not m["safety_stop"], "safety_stop": m["safety_stop"],
           "s_after_app_open": round(r["end"] - r["t_open"], 1) if np.isfinite(r["t_open"]) else np.nan,
           "max_pressure_level": m["max_pressure_level"],
           **{f"swap_{k}_mib": g(k, "swap_written_mib") for k in PHASES},
           "swap_total_mib": tot("swap_written_mib"),
           "s_below_line": round(tot("s_below_reserve"), 1), "s_below_line_open": g("during", "s_below_reserve"),
           **{f"goodput_{k}": g(k, "goodput_turns_per_min") for k in PHASES},
           **{f"ttft_p90_{k}_s": g(k, "ttft_p90_s") for k in PHASES},
           "tpot_median_ms": round(float(chat["tpot_ms"].median()), 1) if len(chat) else np.nan,
           "recovery_s": g("before", "recovery_s"),
           "app_slow_touches": m.get("app_slow_touches", np.nan),
           "victim_slow_returns": m.get("slow_returns_p99_over_1ms", np.nan),
           "kv_released_mib": round(tot("released_mib")),
           "kv_read_back_mib": round(tot("read_back_mib") + (ret["read_back_mib"].fillna(0).sum() if len(ret) else 0)),
           "ssd_written_mib": round(tot("written_ssd_mib")),
           "recomputed_tokens": int(tot("recomputed_tokens") + (ret["recomputed_tokens"].fillna(0).sum() if len(ret) else 0)),
           "returns": len(ret),
           "return_ttft_max_s": float(ret["ttft_s"].max()) if len(ret) else np.nan,
           "return_slowdown_max": float((ret["ttft_s"] / ret["prefill_ttft_s"]).max()) if len(ret) else np.nan,
           "returns_read_back": int((ret["kind"] == "read back").sum()) if len(ret) else 0,
           "returns_recomputed": int((ret["kind"] == "recomputed").sum()) if len(ret) else 0,
           **volatile_stats(d, r["s"])}
    alpha = model_alpha(r["s"].get("model", ""))
    norm = chat.assign(norm=chat["ttft_user"] / (alpha * chat["n_new"] + SLO["base_s"]))[["t", "norm"]].sort_values("t")
    r["norm"] = norm.assign(roll=norm["norm"].rolling(5, min_periods=3).median())
    ph = [dict(x, strategy=arm, run=row["run"]) for x in ph]
    rt = [dict(x, strategy=arm, run=row["run"]) for x in rt]
    return row, ph, rt, r


# ---------- figures ----------

def ordered(keys):
    return [a for a in ARMS if a in keys]


def arm_legend(plt, arms, **kw):
    return [plt.Line2D([], [], marker=ARMS[a][2], ls="", color=ARMS[a][1], markersize=4.5, label=ARMS[a][0]) for a in arms]


def shade(ax, r):
    if np.isfinite(r["t_open"]):
        ax.axvspan(r["t_open"], r["t_close"] if np.isfinite(r["t_close"]) else r["end"], color=SHADE, lw=0, zorder=0)


def fig_tradeoff(plt, out, runs):
    df = runs.copy()
    top = 1.8 * np.nanmax([df["return_ttft_max_s"].max(), 5.0])
    fig, ax = plt.subplots(figsize=(COL2 * 0.62, 2.4))
    for x in df.itertuples():
        _, color, mk = ARMS[x.strategy]
        y = x.return_ttft_max_s if np.isfinite(x.return_ttft_max_s) else top
        ax.scatter(x.swap_during_mib, y, s=14 + 22 * x.ssd_written_mib / 1024, marker=mk, zorder=3,
                   color=color if x.survived else "none", edgecolors="white" if x.survived else color,
                   linewidths=0.6 if x.survived else 1.0)
    if not df["return_ttft_max_s"].notna().all():
        ax.axhline(top, color="0.6", ls=":", lw=0.7)
        ax.text(ax.get_xlim()[1], top, "no return (stopped)", ha="right", va="bottom", fontsize=6.5, color="0.35")
    log_axis(ax)
    ax.set_xlabel("Swap written while the app is open (MiB)")
    ax.set_ylabel("Slower long return, TTFT (s)")
    h = arm_legend(plt, ordered(set(df["strategy"])))
    h += [plt.scatter([], [], s=14 + 22 * g, marker="o", color="0.6", edgecolors="white", label=f"{g} GiB written")
          for g in (1, 3, 5)]
    h.append(plt.Line2D([], [], marker="o", ls="", mfc="none", mec="0.35", markersize=4.5, label="safety stop"))
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.02, 0.5), handletextpad=0.3, labelspacing=0.6)
    save(fig, out, "tradeoff")
    plt.close(fig)


def by_seed(loaded):
    seeds = sorted({s for _, s in loaded})
    return seeds, {s: [(a, loaded[(a, s)]) for a in ordered({a for a, s2 in loaded if s2 == s})] for s in seeds}


def fig_memory(plt, out, loaded, survived):
    seeds, cols = by_seed(loaded)
    fig, axes = plt.subplots(2, len(seeds), figsize=(COL2 if len(seeds) > 1 else COL1 * 1.2, 2.9), sharex=True,
                             sharey="row", squeeze=False)
    for j, seed in enumerate(seeds):
        a0, a1 = axes[:, j]
        for arm, r in cols[seed]:
            color = ARMS[arm][1]
            sg = r["sig"]
            a0.plot(sg["t"], timeline.smooth(sg["avail_mib"], r["dt"]) / 1024, color=color, lw=0.7)
            sw = (sg["swapout_mib"] - r["swap_at"](0.0)) / 1024
            a1.plot(sg["t"], sw, color=color, lw=1.2)
            if not survived[(arm, seed)]:
                a1.plot(sg["t"].iloc[-1], sw.iloc[-1], marker="x", ms=4, color=color, mew=1.2)
        r0 = cols[seed][0][1]
        for ax in (a0, a1):
            shade(ax, r0)
        a0.axhline(r0["line_mib"] / 1024, color="#B03A2E", ls="--", lw=0.7)
        a1.axhline(2.0, color="0.25", ls="--", lw=0.7)
        a0.set_title(f"Seed {seed}", loc="left", pad=2)
        a1.set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Available (GiB)")
    axes[1, 0].set_ylabel("Swap written (GiB)")
    h = arm_legend(plt, ordered({a for a, _ in loaded}))
    fig.legend(handles=h, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.05), columnspacing=1.0)
    fig.tight_layout(h_pad=0.4, w_pad=1.0)
    save(fig, out, "memory")
    plt.close(fig)


def fig_slowdown(plt, out, loaded):
    seeds, cols = by_seed(loaded)
    fig, axes = plt.subplots(1, len(seeds), figsize=(COL2 if len(seeds) > 1 else COL1 * 1.2, 1.9), sharey=True,
                             squeeze=False)
    for j, seed in enumerate(seeds):
        ax = axes[0, j]
        shade(ax, cols[seed][0][1])
        for arm, r in cols[seed]:
            ax.plot(r["norm"]["t"], r["norm"]["roll"], color=ARMS[arm][1], lw=1.1)
        ax.axhline(1, color="0.35", lw=0.6)
        ax.axhline(SLO["k_ttft"], color="#B03A2E", ls="--", lw=0.6)
        log_axis(ax)
        ax.set_title(f"Seed {seed}", loc="left", pad=2)
        ax.set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Normalized TTFT")
    h = arm_legend(plt, ordered({a for a, _ in loaded}))
    fig.legend(handles=h, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.08), columnspacing=1.0)
    fig.tight_layout(w_pad=1.0)
    save(fig, out, "slowdown")
    plt.close(fig)


def fig_phases(plt, out, runs):
    arms = ordered(set(runs["strategy"]))
    panels = [("goodput_{}", "Goodput (turns/min)"), ("ttft_p90_{}_s", "TTFT p90 (s)"), ("swap_{}_mib", "Swap written (MiB)")]
    fig, axes = plt.subplots(1, 3, figsize=(COL2, 1.8))
    w = 0.8 / len(arms)
    for ax, (col, ylab) in zip(axes, panels):
        ax.grid(axis="x", visible=False)
        for i, arm in enumerate(arms):
            x = runs[runs["strategy"] == arm]
            for k, phase in enumerate(PHASES):
                v = x[col.format(phase)].dropna()
                if not len(v):
                    continue
                pos = k + (i - (len(arms) - 1) / 2) * w
                ax.bar(pos, v.mean(), width=w, color=ARMS[arm][1], edgecolor="white", linewidth=0.6)
                if len(v) > 1:
                    ax.errorbar(pos, v.mean(), yerr=[[v.mean() - v.min()], [v.max() - v.mean()]], fmt="none",
                                ecolor="0.2", elinewidth=0.6, capsize=1.2)
        ax.set_xticks(range(len(PHASES)))
        ax.set_xticklabels(list(PHASES.values()))
        ax.set_ylabel(ylab)
    h = [plt.Rectangle((0, 0), 1, 1, color=ARMS[a][1], label=ARMS[a][0]) for a in arms]
    fig.legend(handles=h, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.1), columnspacing=1.0)
    fig.tight_layout(w_pad=1.2)
    save(fig, out, "phases")
    plt.close(fig)


def fig_returns(plt, out, rets):
    arms = ordered(set(rets["strategy"]))
    fig, ax = plt.subplots(figsize=(COL1, 2.0))
    for i, arm in enumerate(arms):
        x = rets[rets["strategy"] == arm].reset_index(drop=True)
        pos = i + (np.arange(len(x)) - (len(x) - 1) / 2) * 0.1
        for p, y in zip(pos, x.itertuples()):
            ax.scatter(p, y.ttft_s, marker=KIND_MARK[y.kind], s=22, color=ARMS[arm][1], edgecolors="0.1",
                       linewidths=0.4, zorder=3)
    ax.axhline(rets["prefill_ttft_s"].median(), color="0.4", ls="--", lw=0.7)
    log_axis(ax)
    ax.set_xticks(range(len(arms)))
    ax.set_xticklabels([ARMS[a][0] for a in arms], rotation=25, ha="right")
    ax.grid(axis="x", visible=False)
    ax.set_ylabel("Return TTFT (s)")
    h = [plt.Line2D([], [], marker=m, ls="", color="0.5", mec="0.1", mew=0.4, markersize=4.5, label=k)
         for k, m in KIND_MARK.items() if k in set(rets["kind"])]
    h.append(plt.Line2D([], [], color="0.4", ls="--", lw=0.7, label="first build"))
    ax.legend(handles=h, loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, out, "returns")
    plt.close(fig)


def fig_cdf(plt, out, loaded):
    fig, axes = plt.subplots(1, 2, figsize=(COL2, 1.8), sharey=True)
    arms = ordered({a for a, _ in loaded})
    for ax, (phase, title) in zip(axes, (("during", "App open"), ("after", "After it closes"))):
        for arm in arms:
            parts = []
            for (a, _), r in loaded.items():
                if a != arm:
                    continue
                t = r["turns"][r["turns"]["role"] == "chat"]
                lo, hi = (r["t_open"], r["t_close"]) if phase == "during" else (r["t_close"], r["end"])
                if np.isfinite(lo) and np.isfinite(hi):
                    parts.append(t.loc[(t["t"] >= lo) & (t["t"] < hi), "ttft_user"])
            v = np.sort(pd.concat(parts).dropna().values) if parts else []
            if len(v):
                ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", color=ARMS[arm][1], lw=1.2)
        log_axis(ax, "x")
        ax.set_title(title, loc="left", pad=2)
        ax.set_xlabel("TTFT (s)")
        ax.set_ylim(0, 1.01)
    axes[0].set_ylabel("CDF of turns")
    h = arm_legend(plt, arms)
    fig.legend(handles=h, loc="upper center", ncol=len(h), bbox_to_anchor=(0.5, 1.1), columnspacing=1.0)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, "cdf")
    plt.close(fig)


# ---------- tables ----------

def cell(runs, arm, col, fmt):
    x = runs[runs["strategy"] == arm].sort_values("seed")
    if not len(x):
        return "–"
    if col == "survived":
        return f"{int(x['survived'].sum())}/{len(x)}"
    return " / ".join("–" if pd.isna(v) else fmt(v) for v in x[col])


def table(runs, arms, cols):
    arms = [a for a in arms if a in set(runs["strategy"])]
    lines = ["| | " + " | ".join(h for h, _, _ in cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for a in arms:
        lines.append(f"| {ARMS[a][0]} | " + " | ".join(cell(runs, a, c, f) for _, c, f in cols) + " |")
    return "\n".join(lines)


MIB = lambda v: f"{v:.0f}"
GIB = lambda v: f"{v / 1024:.2f}"
ONE = lambda v: f"{v:.1f}"
TWO = lambda v: f"{v:.2f}"
INT = lambda v: f"{int(v)}"

TABLE1 = [("Survived", "survived", None), ("Swap, app open (MiB)", "swap_during_mib", MIB),
          ("Below the line (s)", "s_below_line", ONE), ("App slow touches", "app_slow_touches", INT),
          ("Victim slow returns", "victim_slow_returns", INT), ("Goodput, app open (turns/min)", "goodput_during", ONE),
          ("Return / first build (x)", "return_slowdown_max", TWO), ("Return TTFT (s)*", "return_ttft_max_s", TWO)]
TABLE2 = [("Survived", "survived", None), ("Swap, app open (MiB)", "swap_during_mib", MIB),
          ("Below the line (s)", "s_below_line", ONE), ("KV released (GiB)", "kv_released_mib", GIB),
          ("KV read back (GiB)", "kv_read_back_mib", GIB), ("SSD written (GiB)", "ssd_written_mib", GIB),
          ("Tokens recomputed", "recomputed_tokens", INT), ("Return TTFT (s)", "return_ttft_max_s", TWO),
          ("Goodput, app open (turns/min)", "goodput_during", ONE), ("Recovery (s)", "recovery_s", ONE)]
VOLATILE = [("Columns parked", "volatile_parked_cols", INT), ("Purged by macOS", "volatile_purged_cols", INT),
            ("Taken back intact", "volatile_kept_cols", INT), ("Peak parked (MiB)", "volatile_peak_mib", MIB),
            ("Slowest take-back (ms)", "volatile_reclaim_max_ms", ONE)]


def tables(runs):
    out = ["# Relief comparison", "", "Each cell: seed 1 / seed 2. Return values are the slower of the two long returns.", "",
           "## Table 1: systems", "", table(runs, SYSTEMS, TABLE1), "",
           "*Absolute TTFT is comparable only between the MLX arms (vLLM-Metal is timed at the HTTP client).", "",
           "## Table 2: ablations (same engine)", "", table(runs, ABLATIONS, TABLE2), "",
           "Comparisons: watermark = mzCache policy vs Store all; value choice = Store all vs Drop all vs KVThrift; "
           "Volatile = KVThrift vs KVThrift + Volatile; releasing = No release vs KVThrift.", ""]
    if "volatile_parked_cols" in runs:
        out += ["## Volatile", "", table(runs, ["volatile"], VOLATILE), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=os.path.join(RESULTS, "pressure", "relief"))
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "figures"))
    a = ap.parse_args()
    found, left = find_runs(a.root)
    for d, why in left:
        print(f"left out ({why}): {os.path.relpath(d, a.root)}")
    if not found:
        raise SystemExit(f"no runs under {a.root}")
    rows, phs, rets, loaded = [], [], [], {}
    for (arm, seed), d in sorted(found.items(), key=lambda kv: (list(ARMS).index(kv[0][0]), kv[0][1])):
        row, ph, rt, r = summarize(arm, d)
        rows.append(row)
        phs += ph
        rets += rt
        loaded[(arm, seed)] = r
    runs, rets = pd.DataFrame(rows), pd.DataFrame(rets)
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_relief")
    os.makedirs(out)
    runs.to_csv(os.path.join(out, "runs.csv"), index=False)
    pd.DataFrame(phs).to_csv(os.path.join(out, "phases.csv"), index=False)
    rets.to_csv(os.path.join(out, "long_returns.csv"), index=False)
    open(os.path.join(out, "tables.md"), "w").write(tables(runs))
    plt = paper_style()
    survived = {(x.strategy, x.seed): x.survived for x in runs.itertuples()}
    fig_tradeoff(plt, out, runs)
    fig_memory(plt, out, loaded, survived)
    fig_slowdown(plt, out, loaded)
    fig_phases(plt, out, runs)
    if len(rets):
        fig_returns(plt, out, rets)
    fig_cdf(plt, out, loaded)
    for seed, col in by_seed(loaded)[1].items():
        timeline.figure(out, [r for _, r in col], name=f"timeline_s{seed}")
    json.dump({"experiment": "relief_figures", "root": a.root, "slo": SLO,
               "runs": {f"{arm} s{seed}": os.path.basename(d) for (arm, seed), d in found.items()},
               "left_out": [[os.path.relpath(d, a.root), why] for d, why in left]},
              open(os.path.join(out, "meta.json"), "w"), indent=2)
    print(tables(runs))
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
