"""Every figure and table of the relief comparison, from the runs' CSVs.

    python -m benchmarks.pressure.figures [results/runs/relief]

Runs are found as <root>/<strategy>/<run>/ (scripts/run.sh relief writes them there); the latest
valid run per strategy and seed is used, and a run whose workload differs from the others' is left
out.  Writes one report, results/reports/<UTC>_<name>/ (default name relief):

  figures/        PNG, 300 dpi
    tradeoff        swap written while the app is open vs the slower long return; marker size = SSD written
    memory          available memory (2 s rolling median) and swap written over time, one column per seed
    slowdown        normalized TTFT over time: TTFT / (alpha x new tokens + 0.5 s), rolling median of 5 turns
    phases          goodput, TTFT p90 and swap written before / while / after the app is open
    metrics_<group> every per-run metric, one panel each (bar = mean of seeds, dots = seeds), in three groups:
                    memory (harm to the rest of the Mac), serving (the LLM's service), kv (cost of releasing KV),
                    volatile (where released KV came back from; purgeable counters; only with a Volatile run)
    returns         TTFT of each long-conversation return, marker = what it found
    cdf             TTFT of the chat turns while the app is open and after it closes
    timeline_s<n>   memory, KV location, TTFT and TPOT over time, one column per strategy
  csv/
    runs.csv        one row per run: every number in the figures and tables
    phases.csv      one row per run and phase
    long_returns.csv  one row per long-conversation return
  tables.md       Table 1 (systems) and Table 2 (ablations); a cell is "seed 1 / seed 2"
  meta.json         which runs went in, which were left out and why
"""

import argparse
import glob
import json
import os
import time
from collections import Counter

import numpy as np
import pandas as pd

from benchmarks.paths import REPORTS, RUNS
from . import timeline
from .compare_policy import SLO, metrics, model_alpha, run_frames, workload
from .plot_style import COL1, COL2, log_axis, paper_style, save

# strategy folder -> name, colour (seaborn "deep" palette), marker
ARMS = {
    "kvthrift": ("KVThrift", "#4c72b0", "o"),
    "lruvalue": ("Value Admission", "#ccb974", ">"),
    "kvthrift_hist": ("KVThrift + History", "#2a4d8f", "p"),
    "lruvalue_hist": ("Value Admission + History", "#a08a3c", "*"),
    "fixedcap": ("Fixed KV Cap", "#5f5f5f", "d"),
    "storeall_cons": ("Store All, Conservative", "#b25d33", "1"),
    "lruvalue_cons": ("Value Admission, Conservative", "#6b8e23", "2"),
    "valueorder": ("Value Order", "#da8bc3", "<"),
    "volatile": ("KVThrift + Volatile", "#8172b3", "D"),
    "mzcache": ("mzCache Trigger", "#55a868", "s"),
    "mzcache_full": ("mzCache Full", "#64b5cd", "h"),
    "vllm": ("vLLM-Metal", "#c44e52", "v"),
    "storeall": ("Store All", "#dd8452", "^"),
    "dropall": ("Drop All", "#937860", "P"),
    "none": ("No Release", "#8c8c8c", "X"),
}
SYSTEMS = ["vllm", "mzcache_full", "mzcache", "kvthrift", "volatile"]
ABLATIONS = ["mzcache_full", "mzcache", "fixedcap", "storeall", "storeall_cons", "lruvalue_cons", "valueorder", "lruvalue", "lruvalue_hist", "kvthrift_hist", "dropall", "none", "kvthrift", "volatile"]
PHASES = {"before": "Before the app", "during": "App open", "after": "After it closes"}
KIND_MARK = {"in memory": "o", "from purgeable": "v", "read back": "s", "recomputed": "^", "unknown": "D"}
SHADE = "#e9e6df"


def find_runs(root, add=()):
    """{(strategy, seed): run dir} and the runs left out, with the reason.  add: extra run dirs (e.g. from
    results/excluded/), strategy = their parent folder; they replace a root run of the same strategy and seed."""
    found, left = {}, []
    metas = sorted(glob.glob(os.path.join(root, "*", "*", "meta.json"))) + [os.path.join(d.rstrip("/"), "meta.json") for d in add]
    for m in metas:   # UTC-named: the latest wins within root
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
    if not s.get("release_to_volatile"):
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


def disk_written(meta):
    a, b = meta.get("start_state", {}).get("disk_bytes_written"), meta.get("end_state", {}).get("disk_bytes_written")
    return round((b - a) / 2**20) if a is not None and b is not None and a >= 0 and b >= a else np.nan


def summarize(arm, d):
    r = timeline.load(d)
    r["label"] = ARMS[arm][0]
    ph, rt, m = timeline.phases(r), timeline.returns(r), metrics(d)
    p = {x["phase"]: x for x in ph}
    g = lambda phase, k: p.get(phase, {}).get(k, np.nan)
    tot = lambda k: float(np.nansum([x.get(k, 0) or 0 for x in ph]))   # vLLM-Metal has no KV counters: NaN
    ret = pd.DataFrame(rt)
    after = r["meta"].get("after_load_state", {})
    chat = r["turns"][r["turns"]["role"] == "chat"]
    rel = chat[chat["kind"].isin(["from purgeable", "read back", "recomputed"])]   # turns whose KV had been released
    row = {"strategy": arm, "name": ARMS[arm][0], "seed": r["s"].get("seed"), "run": os.path.basename(d),
           "avail_after_load_mib": round(after.get("available_mib", np.nan)),
           "pressure_after_load": after.get("pressure_level"),
           # a stop is an outcome: the swap safety stop, or the engine exiting (e.g. the --max-write-gb cap)
           "survived": not (m["safety_stop"] or m["engine_exit"]),
           "stop": "swap limit" if m["safety_stop"] else ("SSD write cap" if "max-write-gb" in m["engine_exit"]
                                                         else m["engine_exit"][:60]),
           "s_after_app_open": round(r["end"] - r["t_open"], 1) if np.isfinite(r["t_open"]) else np.nan,
           "max_pressure_level": m["max_pressure_level"],
           **{f"swap_{k}_mib": g(k, "swap_written_mib") for k in PHASES},
           "swap_total_mib": tot("swap_written_mib"),
           "s_below_line": round(tot("s_below_reserve"), 1), "s_below_line_open": g("during", "s_below_reserve"),
           **{f"goodput_{k}": g(k, "goodput_turns_per_min") for k in PHASES},
           **{f"ttft_p90_{k}_s": g(k, "ttft_p90_s") for k in PHASES},
           "tpot_median_ms": round(float(chat["tpot_ms"].median()), 1) if len(chat) else np.nan,
           "chat_turns": len(chat), "released_turns": len(rel),
           "released_ttft_median_s": round(float(rel["ttft_user"].median()), 2) if len(rel) else np.nan,
           # midterm: p50 / p99 of returning turns; with 10-30 such turns per run the p99 is their maximum
           "released_ttft_max_s": round(float(rel["ttft_user"].max()), 2) if len(rel) else np.nan,
           # OS counter of bytes written to every disk over the run (swap and other processes included):
           # an upper bound on the engine's own SSD writes (the midterm's NVMe check)
           "disk_written_mib": disk_written(r["meta"]),
           **{f"released_from_{k.split()[-1]}": int((rel["kind"] == k).sum())
              for k in ("from purgeable", "read back", "recomputed")},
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


# every per-run number of Tables 1-2 and the released-turns table, by category: (column, panel title, scale)
METRICS = {
    "memory": [("swap_during_mib", "Swap written, app open (MiB)", 1), ("swap_total_mib", "Swap written, whole run (MiB)", 1),
               ("s_below_line", "Time below the line (s)", 1), ("recovery_s", "Recovery after close (s)", 1),
               ("app_slow_touches", "App slow touches", 1), ("victim_slow_returns", "Victim slow returns", 1)],
    "serving": [("goodput_during", "Goodput, app open (turns/min)", 1), ("ttft_p90_during_s", "Chat TTFT p90, app open (s)", 1),
                ("ttft_p90_after_s", "Chat TTFT p90, after close (s)", 1), ("tpot_median_ms", "TPOT median (ms)", 1),
                ("return_ttft_max_s", "Long return TTFT, slower (s)", 1),
                ("return_slowdown_max", "Long return / first build (x)", 1),
                ("released_ttft_median_s", "TTFT, turns with released KV (s)", 1),
                ("released_ttft_max_s", "TTFT, turns with released KV, max (s)", 1)],
    "kv": [("kv_released_mib", "KV released (GiB)", 1 / 1024), ("kv_read_back_mib", "KV read back (GiB)", 1 / 1024),
           ("ssd_written_mib", "SSD written (GiB)", 1 / 1024), ("disk_written_mib", "All disk writes, OS counter (GiB)", 1 / 1024), ("recomputed_tokens", "Tokens recomputed (k)", 1 / 1000)],
    # where released KV came back from, and the purgeable-memory counters (KVThrift + Volatile only)
    "volatile": [("released_turns", "Turns with released KV", 1), ("released_from_purgeable", "Released KV: from purgeable", 1),
                 ("released_from_back", "Released KV: read from SSD", 1), ("released_from_recomputed", "Released KV: recomputed", 1),
                 ("volatile_parked_cols", "Columns made purgeable", 1), ("volatile_purged_cols", "Purged by macOS", 1),
                 ("volatile_kept_cols", "Taken back intact", 1), ("volatile_peak_mib", "Peak purgeable (MiB)", 1),
                 ("volatile_reclaim_max_ms", "Slowest take-back (ms)", 1)],
}


def fig_metrics(plt, out, runs, group):
    """One panel per metric of a group: bar = mean of the seeds, dots = each seed; hollow dot = that run hit a stop."""
    arms = ordered(set(runs["strategy"]))
    cols = [m for m in METRICS[group] if m[0] in runs and runs[m[0]].notna().any()]
    if group == "volatile":
        if "volatile_parked_cols" not in runs:
            return                                    # no Volatile run in this report
        arms = [a for a in arms if a not in ("none", "vllm")]   # nothing released: no panel content
    if not cols:
        return
    nc = 4 if len(cols) != 6 else 3
    nr = -(-len(cols) // nc)
    fig, axes = plt.subplots(nr, nc, figsize=(COL2, 1.45 * nr))
    axes = np.atleast_1d(axes).ravel()
    for ax, (col, title, k) in zip(axes, cols):
        ax.grid(axis="x", visible=False)
        for i, arm in enumerate(arms):
            x = runs[runs["strategy"] == arm]
            v = x[col].astype(float) * k
            if v.notna().any():
                ax.bar(i, v.mean(), width=0.75, color=ARMS[arm][1], edgecolor="white", linewidth=0.5)
            else:
                ax.text(i, 0, "–", ha="center", va="bottom", fontsize=6, color="0.4")
            for j, (val, ok) in enumerate(zip(v, x["survived"])):
                if np.isfinite(val):
                    ax.scatter(i + (j - (len(v) - 1) / 2) * 0.22, val, s=7, zorder=3, linewidths=0.6,
                               color="0.15" if ok else "white", edgecolors="0.15")
        ax.set_title(title, fontsize=6.5, pad=2)
        ax.set_xticks([])
        ax.tick_params(axis="y", labelsize=6)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-0.6, len(arms) - 0.4)
    for ax in axes[len(cols):]:
        ax.axis("off")
    h = [plt.Rectangle((0, 0), 1, 1, color=ARMS[a][1], label=ARMS[a][0]) for a in arms]
    h += [plt.Line2D([], [], marker="o", ls="", color="0.15", markersize=3, label="one seed"),
          plt.Line2D([], [], marker="o", ls="", mfc="white", mec="0.15", markersize=3, label="seed hit a stop")]
    fig.tight_layout(h_pad=0.8, w_pad=0.8, rect=(0, 0, 1, 1 - 0.25 / nr))
    fig.legend(handles=h, loc="upper center", ncol=min(len(h), 5), bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.0, fontsize=6.5)
    save(fig, out, f"metrics_{group}")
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
RELEASED = [("Chat turns", "chat_turns", INT), ("Turns with released KV", "released_turns", INT),
            ("From purgeable", "released_from_purgeable", INT), ("Read from SSD", "released_from_back", INT),
            ("Recomputed", "released_from_recomputed", INT), ("Median TTFT, those turns (s)", "released_ttft_median_s", TWO),
            ("Max TTFT, those turns (s)", "released_ttft_max_s", TWO)]
VOLATILE = [("Columns made purgeable", "volatile_parked_cols", INT), ("Purged by macOS", "volatile_purged_cols", INT),
            ("Taken back intact", "volatile_kept_cols", INT), ("Peak purgeable (MiB)", "volatile_peak_mib", MIB),
            ("Slowest take-back (ms)", "volatile_reclaim_max_ms", ONE)]


def tables(runs):
    out = ["# Relief comparison", "", "Each cell: seed 1 / seed 2. Return values are the slower of the two long returns.", "",
           "## Table 1: systems", "", table(runs, SYSTEMS, TABLE1), "",
           "*Absolute TTFT is comparable only between the MLX arms (vLLM-Metal is timed at the HTTP client).", "",
           "## Table 2: ablations (same engine)", "", table(runs, ABLATIONS, TABLE2), "",
           "Arm names: see dev_notes/2026-12-03_release_decisions.md section 3. Comparisons: trigger = mzCache Trigger vs Store All; order = Store All vs Value Order; admission = Store All vs Drop All vs Value Admission; "
           "Volatile = KVThrift vs KVThrift + Volatile; "
           "releasing = No release vs KVThrift.", ""]
    out += ["## Turns whose KV had been released", "",
            "How each chat turn got its released KV back (slowest source if mixed), and their median TTFT.", "",
            table(runs, ["kvthrift", "kvthrift_hist", "lruvalue", "lruvalue_hist", "lruvalue_cons", "storeall_cons", "fixedcap", "valueorder", "volatile", "storeall", "dropall", "mzcache_full", "mzcache"], RELEASED), ""]
    if "volatile_parked_cols" in runs:
        out += ["## Volatile", "", table(runs, ["volatile"], VOLATILE), ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=os.path.join(RUNS, "relief"))
    ap.add_argument("--out-root", default=str(REPORTS))
    ap.add_argument("--add", nargs="*", default=[], help="extra run dirs (strategy = parent folder name)")
    ap.add_argument("--name", default="relief", help="report folder suffix")
    a = ap.parse_args()
    found, left = find_runs(a.root, a.add)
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
    name = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_" + a.name
    tab = os.path.join(a.out_root, name)
    out, csv = os.path.join(tab, "figures"), os.path.join(tab, "csv")
    for d in (out, csv):
        os.makedirs(d)
    runs.to_csv(os.path.join(csv, "runs.csv"), index=False)
    pd.DataFrame(phs).to_csv(os.path.join(csv, "phases.csv"), index=False)
    rets.to_csv(os.path.join(csv, "long_returns.csv"), index=False)
    open(os.path.join(tab, "tables.md"), "w").write(tables(runs))
    plt = paper_style()
    survived = {(x.strategy, x.seed): x.survived for x in runs.itertuples()}
    fig_tradeoff(plt, out, runs)
    fig_memory(plt, out, loaded, survived)
    fig_slowdown(plt, out, loaded)
    fig_phases(plt, out, runs)
    for group in METRICS:
        fig_metrics(plt, out, runs, group)
    if len(rets):
        fig_returns(plt, out, rets)
    fig_cdf(plt, out, loaded)
    for seed, col in by_seed(loaded)[1].items():
        timeline.figure(out, [r for _, r in col], name=f"timeline_s{seed}")
    json.dump({"experiment": "relief_figures", "root": a.root, "added": a.add, "slo": SLO,
               "runs": {f"{arm} s{seed}": os.path.basename(d) for (arm, seed), d in found.items()},
               "left_out": [[os.path.relpath(d, a.root), why] for d, why in left]},
              open(os.path.join(tab, "meta.json"), "w"), indent=2)
    print(tables(runs))
    print(f"\nwritten: {tab}")


if __name__ == "__main__":
    main()
