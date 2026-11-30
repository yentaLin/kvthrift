"""The whole cycle on one time axis: KV builds up, pressure rises, KV is released (to the SSD or
dropped), pressure goes away, KV comes back; with the LLM's TTFT and TPOT over the same time
(real.md 7.20).

    python -m pressure_score.timeline RUN_DIR [RUN_DIR ...]      one column per run (e.g. one per strategy)

Rows (shared time axis, seconds since the LLM workload started; shaded: the other app is open):
    memory     available memory and the other app's memory (GiB)
    KV         where the conversations' KV is: in memory / only on the SSD / dropped (GiB, stacked)
    TTFT       every turn (marker: its KV was all in memory / read back from the SSD / partly
               recomputed) and a rolling median
    TPOT       every turn and a rolling median
Runs of vLLM-Metal have no KV row data (the client cannot see vLLM's blocks).

Per phase (before the app opens / while it is open / after it closed) phases.csv gives turns, TTFT
and TPOT medians, goodput (compare_policy's SLO), KV read back, tokens recomputed, and the recovery
time: seconds after the app closed until the rolling median TTFT (5 turns) is back within 20 % of
its median before the app opened.

Writes results/<UTC>_1b_timeline/ (timeline.pdf/.png, phases.csv, turns.csv, kv.csv, meta.json).
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from .compare_policy import SLO, model_alpha, policy_label, run_frames
from .paper_figs import COL2, paper_style, save

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"in memory": "#2a78d6", "on SSD": "#eb6834", "dropped": "#1baf7a"}
TURN_KIND = {"in memory": ("o", "#52514e"), "read back": ("s", "#eb6834"), "recomputed": ("^", "#1baf7a")}
NAMES = {"watermark": "Watermark (ours)", "watermark[admission never]": "Watermark, drop",
         "watermark[order value,admission value]": "Watermark + KVThrift (ours)", "mzcache": "mzCache-style",
         "vllm-metal[kv 16384 tok]": "vLLM-Metal", "none": "No release"}


def load(d):
    meta, s, sig, llm, ret, onsets, t0, t1, total = run_frames(d)
    ev_path = os.path.join(d, "app_events.csv")
    ev = pd.read_csv(ev_path) if os.path.exists(ev_path) and os.path.getsize(ev_path) else pd.DataFrame()
    t_open = ev.loc[ev["event"] == "start", "t_mono"].min() - t0 if len(ev) else np.nan
    t_close = ev.loc[ev["event"] == "free", "t_mono"].min() - t0 if len(ev) and (ev["event"] == "free").any() else np.nan
    l = llm[(llm["t_mono"] >= t0) & (llm["t_mono"] <= t1)].copy()
    if "error" in l:
        l = l[l["error"].fillna("").astype(str) == ""]
    l["t"] = l["t_mono"] - t0
    l["ttft_user"] = (l["t_mono"] - l["t_start"]) - (l["total_s"] - l["ttft_s"])
    l["tpot_ms"] = (l["tpot_s"] if "tpot_s" in l else (l["total_s"] - l["ttft_s"]) / (l["new_tokens"] - 1).clip(lower=1)) * 1e3
    rec = l["recomputed_tokens"].fillna(0) if "recomputed_tokens" in l else pd.Series(0, index=l.index)
    rd = l["restore_read_mib"].fillna(0) if "restore_read_mib" in l else pd.Series(0, index=l.index)
    l["kind"] = np.where(rec > 0, "recomputed", np.where(rd > 0, "read back", "in memory"))
    if "conv" in l:
        llm_sorted = llm.sort_values("t_mono")
        n_new = (llm_sorted["prompt_tokens"] - llm_sorted.groupby("conv")["prompt_tokens"].shift(1)).fillna(llm_sorted["prompt_tokens"])
        l["n_new"] = n_new.reindex(l.index)
    # KV state over time: after each controller check and after each turn
    kv = []
    cp = os.path.join(d, "checks.csv")
    if os.path.exists(cp):
        ck = pd.read_csv(cp)
        if "kv_full_mib" in ck:
            ck = ck[(ck["t_mono"] >= t0) & (ck["t_mono"] <= t1)]
            kv.append(pd.DataFrame({"t": ck["t_mono"] - t0, "resident": ck["kv_resident_after_mib"],
                                    "stored": ck["kv_stored_mib"], "dropped": ck["kv_dropped_mib"]}))
    if "kv_full_mib" in l:
        kv.append(pd.DataFrame({"t": l["t"], "resident": l["kv_resident_mib"], "stored": l["kv_stored_mib"],
                                "dropped": l["kv_dropped_mib"]}))
    kv = pd.concat(kv).sort_values("t") if kv else pd.DataFrame(columns=["t", "resident", "stored", "dropped"])
    app = pd.DataFrame()
    ap_ = os.path.join(d, "app.csv")
    if os.path.exists(ap_) and os.path.getsize(ap_):
        app = pd.read_csv(ap_)
        app["t"] = app["t_mono"] - t0
    w = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= t1)]
    return {"meta": meta, "s": s, "label": policy_label(s), "t_open": t_open, "t_close": t_close,
            "end": t1 - t0, "turns": l, "kv": kv, "app": app, "avail": pd.DataFrame({"t": w["t_mono"] - t0, "avail_mib": w["avail_mib"]})}


def phases(r) -> list:
    l, s = r["turns"], r["s"]
    ref = model_alpha(s.get("model", "")) * l["n_new"] + SLO["base_s"] if "n_new" in l else np.nan
    good = (l["ttft_user"] <= SLO["k_ttft"] * ref) & (l["tpot_ms"] <= SLO["tpot_ms"])
    cuts = [("before", 0.0, r["t_open"]), ("during", r["t_open"], r["t_close"] if np.isfinite(r["t_close"]) else r["end"]),
            ("after", r["t_close"], r["end"])]
    out = []
    base = l.loc[l["t"] < r["t_open"], "ttft_user"].median() if np.isfinite(r["t_open"]) else np.nan
    for name, a, b in cuts:
        if not (np.isfinite(a) and np.isfinite(b)) or b <= a:
            continue
        x = l[(l["t"] >= a) & (l["t"] < b)]
        g = good[x.index]
        out.append({"run": os.path.basename(r["meta"]["name"]) if "name" in r["meta"] else "", "strategy": NAMES.get(r["label"], r["label"]),
                    "seed": s.get("seed"), "phase": name, "seconds": round(b - a, 1), "turns": len(x),
                    "ttft_median_s": round(float(x["ttft_user"].median()), 2) if len(x) else np.nan,
                    "ttft_p90_s": round(float(x["ttft_user"].quantile(0.9)), 2) if len(x) else np.nan,
                    "tpot_median_ms": round(float(x["tpot_ms"].median()), 1) if len(x) else np.nan,
                    "goodput_turns_per_min": round(float(g.sum()) / ((b - a) / 60), 2) if len(x) else 0.0,
                    "read_back_mib": round(float(x["restore_read_mib"].sum()), 0) if "restore_read_mib" in x else np.nan,
                    "recomputed_tokens": int(x["recomputed_tokens"].sum()) if "recomputed_tokens" in x else 0,
                    "turns_read_back": int((x["kind"] == "read back").sum()),
                    "turns_recomputed": int((x["kind"] == "recomputed").sum())})
    if np.isfinite(r["t_close"]) and np.isfinite(base):
        after = l[l["t"] >= r["t_close"]].sort_values("t")
        roll = after["ttft_user"].rolling(5, min_periods=3).median()
        ok = after.loc[roll <= 1.2 * base, "t"]
        rec_s = round(float(ok.iloc[0] - r["t_close"]), 1) if len(ok) else np.nan
        for o in out:
            o["recovery_s"] = rec_s
            o["ttft_before_median_s"] = round(float(base), 2)
    return out


def figure(out, runs):
    plt = paper_style()
    n = len(runs)
    fig, axes = plt.subplots(4, n, figsize=(COL2 if n > 1 else 3.6, 5.4), sharex="col", squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1, 1.15, 0.9]})
    for j, r in enumerate(runs):
        a_mem, a_kv, a_ttft, a_tpot = axes[:, j]
        for ax in axes[:, j]:
            if np.isfinite(r["t_open"]):
                b = r["t_close"] if np.isfinite(r["t_close"]) else r["end"]
                ax.axvspan(r["t_open"], b, color="#e9e6df", lw=0, zorder=0)
        a_mem.plot(r["avail"]["t"], r["avail"]["avail_mib"] / 1024, color="#2a78d6", lw=0.6, label="available")
        if len(r["app"]):
            a_mem.plot(r["app"]["t"], r["app"]["held_mib"] / 1024, color="#52514e", lw=1.0, label="other app")
        kv = r["kv"]
        if len(kv):
            a_kv.stackplot(kv["t"], kv["resident"] / 1024, kv["stored"] / 1024, kv["dropped"] / 1024,
                           colors=[COLORS["in memory"], COLORS["on SSD"], COLORS["dropped"]],
                           labels=["in memory", "on SSD", "dropped"], lw=0, step="post")
        else:
            a_kv.text(0.5, 0.5, "not observable", transform=a_kv.transAxes, ha="center", va="center", fontsize=7, color="0.45")
        t = r["turns"]
        for kind, (mk, c) in TURN_KIND.items():
            x = t[t["kind"] == kind]
            a_ttft.scatter(x["t"], x["ttft_user"], s=5, marker=mk, color=c, lw=0, label=kind, zorder=3)
            a_tpot.scatter(x["t"], x["tpot_ms"], s=5, marker=mk, color=c, lw=0, zorder=3)
        ts = t.sort_values("t")
        a_ttft.plot(ts["t"], ts["ttft_user"].rolling(5, min_periods=3).median(), color="0.1", lw=1.0)
        a_tpot.plot(ts["t"], ts["tpot_ms"].rolling(5, min_periods=3).median(), color="0.1", lw=1.0)
        a_ttft.set_yscale("log")
        a_ttft.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        a_ttft.yaxis.set_minor_formatter(plt.NullFormatter())
        a_mem.set_title(NAMES.get(r["label"], r["label"]), loc="left", pad=2)
        a_tpot.set_xlabel("Time (s)")
        a_tpot.set_xlim(0, max(x["end"] for x in runs))
        if j == 0:
            a_mem.set_ylabel("Memory (GiB)")
            a_kv.set_ylabel("KV (GiB)")
            a_ttft.set_ylabel("TTFT (s)")
            a_tpot.set_ylabel("TPOT (ms)")
    handles = []
    for ax in (axes[0, 0], axes[1, 0], axes[2, 0]):
        h, l = ax.get_legend_handles_labels()
        handles += list(zip(h, l))
    seen, hh, ll = set(), [], []
    for h, l in handles:
        if l not in seen:
            seen.add(l)
            hh.append(h)
            ll.append(l)
    fig.legend(hh, ll, loc="upper center", ncol=len(ll), bbox_to_anchor=(0.5, 1.02), handlelength=1.4, columnspacing=1.0)
    fig.tight_layout(h_pad=0.3, w_pad=0.8)
    save(fig, out, "timeline")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out-root", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    runs = [load(d) for d in a.runs]
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1b_timeline")
    os.makedirs(out)
    rows = []
    for d, r in zip(a.runs, runs):
        for p in phases(r):
            p["run"] = os.path.basename(d)
            rows.append(p)
        t = r["turns"].assign(run=os.path.basename(d))
        t.to_csv(os.path.join(out, "turns.csv"), mode="a", header=not os.path.exists(os.path.join(out, "turns.csv")), index=False)
        r["kv"].assign(run=os.path.basename(d)).to_csv(os.path.join(out, "kv.csv"), mode="a",
                                                       header=not os.path.exists(os.path.join(out, "kv.csv")), index=False)
    ph = pd.DataFrame(rows)
    ph.to_csv(os.path.join(out, "phases.csv"), index=False)
    figure(out, runs)
    json.dump({"experiment": "1b_timeline", "runs": [os.path.basename(d) for d in a.runs], "slo": SLO},
              open(os.path.join(out, "meta.json"), "w"), indent=2)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(ph.drop(columns=["run"]).to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
