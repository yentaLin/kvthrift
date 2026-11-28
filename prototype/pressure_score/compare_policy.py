"""Paired comparison of the MiB-deficit rule on real-workload runs (real.md, section 6).

    python -m pressure_score.compare_policy [pressure_score/results/policy]

Reads every run_real run under the path.  Runs with the same seed and rep, one with
--policy none and one with --policy deficit, form a pair.  Each run is cut at its safety stop
(or at the end of the pressure window); a pair is also compared over the seconds both runs lasted
("common window"), because the run without the rule may stop earlier.

Writes results/<UTC>_1a_policy_compare/ with
    runs.csv     one row per run (whole window)
    paired.csv   one row per pair and metric: none, deficit, deficit - none (common window)
    fig_policy.png   avail and victim returns over time, one panel per pair
    meta.json
Metrics: seconds with avail below floor + reserve, lowest avail, swap written (sampler's swap-out
counter), victim returns (idle-then-return victim: p99 and slowest touch of each return, returns
with p99 > 1 ms), 1a harm onsets, LLM turns and time to first token, KV released and written to
the SSD, KV read back, restore stalls.
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

from . import dataset

HERE = os.path.dirname(os.path.abspath(__file__))


def run_frames(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    s = meta["settings"]
    sig = pd.read_csv(os.path.join(d, "signals.csv"))
    page, total = sig["page_size"].iloc[0], sig["total_pages"].iloc[0] * sig["page_size"].iloc[0] / 2**20
    sig["avail_mib"] = (sig["free_count"] + sig["inactive_count"]) * page / 2**20
    sig["swapout_mib"] = (sig["swapouts"] - sig["swapouts"].iloc[0]) * page / 2**20
    ph = pd.read_csv(os.path.join(d, "phases.csv")).set_index("phase")["t_mono"]
    t0 = ph["pressure"]
    t1 = meta.get("abort_t_mono") or ph.get("recovery")
    llm = pd.read_csv(os.path.join(d, "llm.csv"))
    rp = os.path.join(d, "returns.csv")
    ret = pd.read_csv(rp) if os.path.exists(rp) else pd.DataFrame(columns=["t_mono", "p99_us", "max_us", "duration_s"])
    try:
        rows, info = dataset.load_run(d, harm="abs", abs_us=1000.0)
        onsets = rows.loc[rows["onset"] == 1, "t"].to_numpy()
    except Exception:                                     # a broken run still reports what it can
        onsets = np.array([])
    return meta, s, sig, llm, ret, onsets, t0, t1, total


def metrics(d, upto_s=None):
    meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
    end = t1 if upto_s is None else min(t1, t0 + upto_s)
    floor = s.get("floor_frac", 0.10) * total
    reserve = s.get("reserve_mib", 1024.0)
    w = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= end)]
    dt = float(np.median(np.diff(sig["t_mono"])))
    r = ret[(ret["t_mono"] >= t0) & (ret["t_mono"] <= end)]
    l = llm[(llm["t_mono"] >= t0) & (llm["t_mono"] <= end)]
    get = lambda c: l[c].sum() if c in l else np.nan
    return {
        "run": os.path.basename(d), "policy": s.get("policy", "none"), "seed": s.get("seed"), "rep": s.get("rep"),
        "victim": s.get("victim", "active"), "safety_stop": meta.get("abort_reason") or "",
        "window_s": round(end - t0, 1),
        "s_below_reserve": round(float((w["avail_mib"] < floor + reserve).sum() * dt), 1),
        "min_avail_mib": round(float(w["avail_mib"].min()), 0),
        "swap_written_mib": round(float(w["swapout_mib"].max() - sig.loc[sig["t_mono"] <= t0, "swapout_mib"].max()), 0),
        "returns": len(r), "return_p99_median_us": round(float(r["p99_us"].median()), 1) if len(r) else np.nan,
        "return_max_us": round(float(r["max_us"].max()), 1) if len(r) else np.nan,
        "slow_returns_p99_over_1ms": int((r["p99_us"] > 1000).sum()),
        "harm_onsets": int(((onsets >= t0) & (onsets <= end)).sum()),
        "llm_turns": len(l), "ttft_median_s": round(float(l["ttft_s"].median()), 2) if len(l) else np.nan,
        "ttft_p95_s": round(float(l["ttft_s"].quantile(0.95)), 2) if len(l) else np.nan,
        "kv_released_mib": round(float(get("freed_mib")), 0), "ssd_written_mib": round(float(get("written_mib")), 0),
        "release_s": round(float(get("release_s")), 2), "kv_read_back_mib": round(float(get("restore_read_mib")), 0),
        "restore_stall_s": round(float(get("stall_s")), 2), "recomputed_tokens": int(get("recomputed_tokens") or 0),
        "turns_with_deficit": int((l["deficit_mib"] > 0).sum()) if "deficit_mib" in l else 0,
    }


def figure(out, pairs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not pairs:
        return
    fig, axes = plt.subplots(2, len(pairs), figsize=(6 * len(pairs), 6.5), dpi=150, squeeze=False,
                             gridspec_kw={"height_ratios": [1.3, 1]})
    colors = {"none": "#9AA3AE", "deficit": "#2B63C9"}
    for j, ((seed, rep), runs) in enumerate(pairs):
        a0, a1 = axes[0, j], axes[1, j]
        for pol, d in runs.items():
            meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
            w = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= t1)]
            a0.plot(w["t_mono"] - t0, w["avail_mib"] / 1024, color=colors[pol], lw=1.2, label=f"policy {pol}")
            r = ret[(ret["t_mono"] >= t0) & (ret["t_mono"] <= t1)]
            a1.semilogy(r["t_mono"] - t0, r["p99_us"] / 1000, "o-", color=colors[pol], ms=3, lw=0.8, label=f"policy {pol}")
            floor = s.get("floor_frac", 0.10) * total
            a0.axhline((floor + s.get("reserve_mib", 1024)) / 1024, color="#B03A2E", ls="--", lw=1)
        a1.axhline(1.0, color="#B03A2E", ls="--", lw=1)
        a0.set_title(f"WildChat seed {seed}, rep {rep}", fontsize=10, loc="left")
        a0.set_ylabel("available memory (GiB)")
        a1.set_ylabel("victim return p99 (ms)")
        a1.set_xlabel("seconds since the pressure window started")
        for ax in (a0, a1):
            ax.grid(color="#E3E0D8", lw=0.6)
            ax.legend(fontsize=7)
    fig.suptitle("MiB-deficit rule, paired runs (dashed: floor + reserve above; 1 ms harm line below)",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_policy.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[os.path.join(HERE, "results", "policy")])
    ap.add_argument("--out-root", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    dirs = sorted({os.path.dirname(m) for p in a.paths for m in glob.glob(os.path.join(p, "**", "llm.csv"), recursive=True)})
    if not dirs:
        raise SystemExit("no real-workload runs found")
    whole = pd.DataFrame([metrics(d) for d in dirs])
    groups = {}
    for d, row in zip(dirs, whole.itertuples()):
        groups.setdefault((row.seed, row.rep), {})[row.policy] = d
    pairs = [(k, v) for k, v in sorted(groups.items()) if {"none", "deficit"} <= set(v)]
    paired = []
    for (seed, rep), runs in pairs:
        common = min(metrics(runs[p])["window_s"] for p in ("none", "deficit"))
        m = {p: metrics(runs[p], upto_s=common) for p in ("none", "deficit")}
        for k, v in m["none"].items():
            if isinstance(v, (int, float, np.integer, np.floating)) and k not in ("seed", "rep"):
                paired.append({"seed": seed, "rep": rep, "common_window_s": common, "metric": k, "none": v,
                               "deficit": m["deficit"][k], "deficit_minus_none": m["deficit"][k] - v})
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1a_policy_compare")
    os.makedirs(out)
    whole.to_csv(os.path.join(out, "runs.csv"), index=False)
    pd.DataFrame(paired).to_csv(os.path.join(out, "paired.csv"), index=False)
    json.dump({"experiment": "1a_policy_compare", "paths": a.paths, "runs": [os.path.basename(d) for d in dirs],
               "pairs": [list(map(str, k)) for k, _ in pairs]}, open(os.path.join(out, "meta.json"), "w"), indent=2)
    figure(out, pairs)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(whole.drop(columns=["run"]).to_string(index=False))
        if paired:
            p = pd.DataFrame(paired)
            print(p[p["metric"].isin(["s_below_reserve", "min_avail_mib", "swap_written_mib", "slow_returns_p99_over_1ms",
                                       "return_max_us", "harm_onsets", "llm_turns", "ttft_median_s", "ttft_p95_s",
                                       "kv_released_mib", "ssd_written_mib", "restore_stall_s"])].to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
