"""The whole cycle on one time axis: KV builds up, pressure rises, KV is released (to the SSD or
dropped), pressure goes away, KV comes back; with the LLM's TTFT and TPOT over the same time
.

    python -m benchmarks.pressure.timeline RUN_DIR [RUN_DIR ...]      one column per run (e.g. one per strategy)

Rows (shared time axis, seconds since the LLM workload started; shaded: the other app is open):
    memory     available memory and the other app's memory (GiB)
    KV         where the conversations' KV is: in memory / only on the SSD / dropped (GiB, stacked)
    TTFT       every turn (marker: its KV was all in memory / read back from the SSD / partly
               recomputed / unknown) and a rolling median
    TPOT       every turn and a rolling median
Runs of vLLM-Metal have no KV row data and their turns are "unknown": the client cannot see whether
vLLM kept, evicted or recomputed a conversation's blocks.

A turn belongs to the phase in which its request was sent (t_start), not the one in which it
finished: a long turn sent before the app opened stays a "before" turn.  Turns are plotted at
their request time too.

Per phase (before the app opens / while it is open / after it closed) phases.csv gives turns, TTFT
and TPOT medians, goodput (compare_policy's SLO), KV read back, tokens recomputed, what the
controller asked to release and what it actually released (freed, of which written to the SSD;
drop releases whole columns, store stops near the target, so the two differ), weights unloaded,
seconds below floor + reserve and swap written in the phase, and the recovery time: seconds after
the app closed until the rolling median TTFT (5 turns, by request time) is back within 20 % of its
median before the app opened.

Directed returns (run_real --return-convs) are kept out of the phase metrics and the
rolling medians; returns.csv has one row per return (TTFT, KV read back, tokens recomputed, how long
after the app closed, and the same conversation's TTFT when it was first built), and the TTFT row
marks them with stars (prefill: plus signs).  The memory row's dashed line is floor + reserve.

Writes results/<UTC>_1b_timeline/ (timeline.pdf/.png, phases.csv, returns.csv, turns.csv, kv.csv, meta.json).
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

from .compare_policy import SLO, model_alpha, policy_label, run_frames
from .paper_figs import COL2, paper_style, save

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import RESULTS
COLORS = {"in memory": "#2a78d6", "on SSD": "#eb6834", "dropped": "#1baf7a"}
TURN_KIND = {"in memory": ("o", "#52514e"), "read back": ("s", "#eb6834"), "recomputed": ("^", "#1baf7a"),
             "unknown": ("D", "#9b9890")}
NAMES = {"watermark": "Watermark only", "watermark[admission never]": "Watermark, drop",
         "watermark[order value,admission value]": "Ours (Watermark + KVThrift)",
         "watermark[order value,admission value,volatile]": "Ours + Volatile", "mzcache": "mzCache-style",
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
    l["t"] = l["t_start"] - t0                # phase and plot position: when the request was sent
    l["t_done"] = l["t_mono"] - t0
    l["role"] = l["role"].fillna("chat") if "role" in l else "chat"
    l["ttft_user"] = (l["t_mono"] - l["t_start"]) - (l["total_s"] - l["ttft_s"])
    l["tpot_ms"] = (l["tpot_s"] if "tpot_s" in l else (l["total_s"] - l["ttft_s"]) / (l["new_tokens"] - 1).clip(lower=1)) * 1e3
    rec = l["recomputed_tokens"].fillna(0) if "recomputed_tokens" in l else pd.Series(0, index=l.index)
    rd = l["restore_read_mib"].fillna(0) if "restore_read_mib" in l else pd.Series(0, index=l.index)
    l["kind"] = np.where(rec > 0, "recomputed", np.where(rd > 0, "read back", "in memory"))
    if s.get("engine") == "vllm" or "restore_read_mib" not in l:
        l["kind"] = "unknown"                 # no restore / recompute fields: the source is not observable
    if "conv" in l:
        llm_sorted = llm.sort_values("t_mono")
        n_new = (llm_sorted["prompt_tokens"] - llm_sorted.groupby("conv")["prompt_tokens"].shift(1)).fillna(llm_sorted["prompt_tokens"])
        l["n_new"] = n_new.reindex(l.index)
    # KV state over time: after each controller check and after each turn
    kv = []
    ck = pd.DataFrame()
    cp = os.path.join(d, "checks.csv")
    if os.path.exists(cp) and os.path.getsize(cp):
        ck = pd.read_csv(cp)
        ck = ck[(ck["t_mono"] >= t0) & (ck["t_mono"] <= t1)].copy()
        ck["t"] = ck["t_mono"] - t0
        if "kv_full_mib" in ck:
            ck = ck[(ck["t_mono"] >= t0) & (ck["t_mono"] <= t1)]
            kv.append(pd.DataFrame({"t": ck["t_mono"] - t0, "resident": ck["kv_resident_after_mib"],
                                    "stored": ck["kv_stored_mib"], "dropped": ck["kv_dropped_mib"]}))
    if "kv_full_mib" in l:
        kv.append(pd.DataFrame({"t": l["t_done"], "resident": l["kv_resident_mib"], "stored": l["kv_stored_mib"],
                                "dropped": l["kv_dropped_mib"]}))
    kv = pd.concat(kv).sort_values("t") if kv else pd.DataFrame(columns=["t", "resident", "stored", "dropped"])
    app = pd.DataFrame()
    ap_ = os.path.join(d, "app.csv")
    if os.path.exists(ap_) and os.path.getsize(ap_):
        app = pd.read_csv(ap_)
        app["t"] = app["t_mono"] - t0
    w = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= t1)]
    sigt = pd.DataFrame({"t": w["t_mono"] - t0, "avail_mib": w["avail_mib"], "swapout_mib": w["swapout_mib"]})
    line = s.get("floor_frac", 0.10) * total + s.get("reserve_mib", 1024.0)
    dt = float(np.median(np.diff(sig["t_mono"])))
    rl = pd.DataFrame()
    rp = os.path.join(d, "releases.csv")
    if os.path.exists(rp) and os.path.getsize(rp):
        rl = pd.read_csv(rp)
        rl["t"] = rl["t_mono"] - t0
    allsig = pd.DataFrame({"t": sig["t_mono"] - t0, "sw": sig["swapout_mib"]}).sort_values("t")
    swap_at = lambda x: float(np.interp(x, allsig["t"], allsig["sw"]))   # cumulative swap written at time x
    return {"releases": rl, "checks": ck, "sig": sigt, "swap_at": swap_at, "line_mib": line, "dt": dt,
            "meta": meta, "s": s, "label": policy_label(s), "t_open": t_open, "t_close": t_close,
            "end": t1 - t0, "turns": l, "kv": kv, "app": app, "avail": pd.DataFrame({"t": w["t_mono"] - t0, "avail_mib": w["avail_mib"]})}


def returns(r) -> list:
    """One row per directed return: what it found and cost, when its KV was released (releases.csv),
    and what bringing it back did to memory (from its request to 10 s after the last return ended)."""
    l, out = r["turns"], []
    pre = l[l["role"] == "prefill"].set_index("conv")
    back = l[l["role"] == "return"].sort_values("t")
    rl, op, cl = r["releases"], r["t_open"], r["t_close"]
    if len(back):                             # the return window, shared by the returns of one run
        a, b = back["t"].min(), back["t_done"].max() + 10.0
        sg = r["sig"][(r["sig"]["t"] >= a) & (r["sig"]["t"] <= b)]
        win = {"window_min_avail_mib": round(float(sg["avail_mib"].min()), 0) if len(sg) else np.nan,
               "window_s_below_reserve": round(float((sg["avail_mib"] < r["line_mib"]).sum() * r["dt"]), 1),
               "window_swap_written_mib": round(r["swap_at"](b) - r["swap_at"](a), 0)}
    for _, x in back.iterrows():
        get = lambda k: float(x[k]) if k in x and pd.notna(x[k]) else np.nan
        h = rl[rl["ctx"] == f"c{int(x['conv'])}"] if len(rl) else rl
        part = lambda lo, hi: round(float(h.loc[(h["t"] >= lo) & (h["t"] < hi), "freed_mib"].sum()), 1) if len(h) else 0.0
        at_open = h[h["t"] < op] if len(h) and np.isfinite(op) else pd.DataFrame()
        rel = {"released_before_open_mib": part(-np.inf, op) if np.isfinite(op) else np.nan,
               "released_while_open_mib": part(op, cl) if np.isfinite(op) and np.isfinite(cl) else np.nan,
               "released_after_close_mib": part(cl, x["t"]) if np.isfinite(cl) else np.nan,
               "n_releases": len(h[h["t"] < x["t"]]) if len(h) else 0,
               # no release before the app opened: all of it was still in memory (full does not change)
               "resident_at_open_mib": round(float(at_open["resident_mib"].iloc[-1]), 1) if len(at_open) else
               round(get("conv_full_mib"), 1)}
        out.append({"strategy": NAMES.get(r["label"], r["label"]), "seed": r["s"].get("seed"), "conv_hash": x["conv_hash"],
                    "s_after_close": round(x["t"] - r["t_close"], 1) if np.isfinite(r["t_close"]) else np.nan,
                    "kind": x["kind"], "prompt_tokens": int(x["prompt_tokens"]) if pd.notna(x.get("prompt_tokens")) else np.nan,
                    "ttft_s": round(x["ttft_user"], 3), "tpot_ms": round(x["tpot_ms"], 1),
                    "read_back_mib": round(get("restore_read_mib"), 1), "recomputed_tokens": get("recomputed_tokens"),
                    "stall_s": round(get("stall_s"), 3),
                    "found_resident_mib": round(get("conv_resident_mib"), 1), "found_ssd_mib": round(get("conv_stored_mib"), 1),
                    "found_dropped_mib": round(get("conv_dropped_mib"), 1), **rel, **win,
                    "prefill_ttft_s": round(float(pre.loc[x["conv"], "ttft_user"]), 3) if x["conv"] in pre.index else np.nan})
    return out


def phases(r) -> list:
    l, s = r["turns"], r["s"]
    l = l[l["role"] == "chat"]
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
        ck = r["checks"]
        c = ck[(ck["t"] >= a) & (ck["t"] < b)] if len(ck) else ck
        if len(c) and "freed_mib" in c:              # the checks that released KV or unloaded weights
            acted = c["freed_mib"].fillna(0) > 0
            if "weights_unloaded_mib" in c:
                acted |= c["weights_unloaded_mib"].fillna(0) > 0
            c = c[acted]
        col = lambda k: round(float(c[k].fillna(0).sum()), 1) if len(c) and k in c else 0.0
        sg = r["sig"][(r["sig"]["t"] >= a) & (r["sig"]["t"] < b)]
        sw = round(float(r["swap_at"](b) - r["swap_at"](a)), 0)   # counter at the boundaries: nothing between samples lost
        out.append({"run": os.path.basename(r["meta"]["name"]) if "name" in r["meta"] else "", "strategy": NAMES.get(r["label"], r["label"]),
                    "seed": s.get("seed"), "phase": name, "seconds": round(b - a, 1), "turns": len(x),
                    "ttft_median_s": round(float(x["ttft_user"].median()), 2) if len(x) else np.nan,
                    "ttft_p90_s": round(float(x["ttft_user"].quantile(0.9)), 2) if len(x) else np.nan,
                    "tpot_median_ms": round(float(x["tpot_ms"].median()), 1) if len(x) else np.nan,
                    "goodput_turns_per_min": round(float(g.sum()) / ((b - a) / 60), 2) if len(x) else 0.0,
                    "read_back_mib": round(float(x["restore_read_mib"].sum()), 0) if "restore_read_mib" in x else np.nan,
                    "recomputed_tokens": int(x["recomputed_tokens"].sum()) if "recomputed_tokens" in x else 0,
                    "turns_read_back": int((x["kind"] == "read back").sum()),
                    "turns_recomputed": int((x["kind"] == "recomputed").sum()),
                    "releases": len(c),
                    "release_asked_mib": col("release_mib"), "released_mib": col("freed_mib"),
                    "written_ssd_mib": col("written_mib"), "weights_unloaded_mib": col("weights_unloaded_mib"),
                    "s_below_reserve": round(float((sg["avail_mib"] < r["line_mib"]).sum() * r["dt"]), 1),
                    "swap_written_mib": sw})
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
        a_mem.axhline(r["line_mib"] / 1024, color="#B03A2E", ls="--", lw=0.7, label="floor + reserve")
        kv = r["kv"]
        if len(kv):
            a_kv.stackplot(kv["t"], kv["resident"] / 1024, kv["stored"] / 1024, kv["dropped"] / 1024,
                           colors=[COLORS["in memory"], COLORS["on SSD"], COLORS["dropped"]],
                           labels=["in memory", "on SSD", "dropped"], lw=0, step="post")
        else:
            a_kv.text(0.5, 0.5, "not observable", transform=a_kv.transAxes, ha="center", va="center", fontsize=7, color="0.45")
        t = r["turns"][r["turns"]["role"] == "chat"]
        for kind, (mk, c) in TURN_KIND.items():
            x = t[t["kind"] == kind]
            if len(x):
                a_ttft.scatter(x["t"], x["ttft_user"], s=5, marker=mk, color=c, lw=0, label=kind, zorder=3)
                a_tpot.scatter(x["t"], x["tpot_ms"], s=5, marker=mk, color=c, lw=0, zorder=3)
        d = r["turns"]
        for role, mk, sz, lab in (("prefill", "P", 22, "long conv. built"), ("return", "*", 45, "long conv. returns")):
            x = d[d["role"] == role]
            if len(x):
                a_ttft.scatter(x["t"], x["ttft_user"], s=sz, marker=mk, lw=0.4, edgecolor="0.1", zorder=4, label=lab,
                               color=[TURN_KIND[k][1] for k in x["kind"]])
        ts = t.sort_values("t")
        a_ttft.plot(ts["t"], ts["ttft_user"].rolling(5, min_periods=3).median(), color="0.1", lw=1.0)
        a_tpot.plot(ts["t"], ts["tpot_ms"].rolling(5, min_periods=3).median(), color="0.1", lw=1.0)
        a_ttft.set_yscale("log")
        a_ttft.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        a_ttft.yaxis.set_minor_locator(NullLocator())
        a_ttft.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a_mem.set_title(NAMES.get(r["label"], r["label"]), loc="left", pad=2)
        a_tpot.set_xlabel("Time (s)")
        a_tpot.set_xlim(0, max(x["end"] for x in runs))
        if j == 0:
            a_mem.set_ylabel("Memory (GiB)")
            a_kv.set_ylabel("KV (GiB)")
            a_ttft.set_ylabel("TTFT (s)")
            a_tpot.set_ylabel("TPOT (ms)")
    handles = []
    for ax in axes[:3, :].flat:
        h, l = ax.get_legend_handles_labels()
        handles += list(zip(h, l))
    seen, hh, ll = set(), [], []
    for h, l in handles:
        if l not in seen:
            seen.add(l)
            hh.append(h)
            ll.append(l)
    rows_ = -(-len(ll) // 6)
    fig.tight_layout(h_pad=0.3, w_pad=0.8, rect=(0, 0, 1, 1 - 0.035 * rows_))   # room above the titles
    fig.legend(hh, ll, loc="upper center", ncol=min(len(ll), 6), bbox_to_anchor=(0.5, 1.0), handlelength=1.4,
               columnspacing=1.0)
    save(fig, out, "timeline")
    plt.close(fig)


def returns_figure(out, rt):
    """Directed returns: TTFT of each return (log), one column per strategy, marker = what it found;
    the dashed line is the median TTFT when the same conversations were first built."""
    plt = paper_style()
    strat = list(dict.fromkeys(rt["strategy"]))
    fig, ax = plt.subplots(figsize=(3.25, 2.0))
    for i, st in enumerate(strat):
        x = rt[rt["strategy"] == st].copy()
        x["xpos"] = i + (np.arange(len(x)) - (len(x) - 1) / 2) * 0.12   # every return of the strategy side by side
        for kind, (mk, c) in TURN_KIND.items():
            y = x[x["kind"] == kind]
            if len(y):
                ax.scatter(y["xpos"], y["ttft_s"], marker=mk, s=22, color=c, lw=0.4, edgecolor="0.1", zorder=3,
                           label=kind)
    ax.axhline(rt["prefill_ttft_s"].median(), color="0.4", ls="--", lw=0.7, label="first build")
    ax.set_yscale("log")
    ax.set_ylim(1, 2 * max(rt["ttft_s"].max(), rt["prefill_ttft_s"].max()))
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xticks(range(len(strat)))
    ax.set_xticklabels([s_.replace("Ours (Watermark + KVThrift)", "Ours") for s_ in strat], rotation=25, ha="right")
    ax.set_ylabel("Return TTFT (s)")
    h, l = ax.get_legend_handles_labels()
    keep = dict(zip(l, h))
    ax.legend(keep.values(), keep.keys(), loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False)
    fig.tight_layout()
    save(fig, out, "returns")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "pressure"))
    a = ap.parse_args()
    runs = [load(d) for d in a.runs]
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1b_timeline")
    os.makedirs(out)
    rows, rets = [], []
    for d, r in zip(a.runs, runs):
        rets += [dict(x, run=os.path.basename(d)) for x in returns(r)]
        for p in phases(r):
            p["run"] = os.path.basename(d)
            rows.append(p)
        t = r["turns"].assign(run=os.path.basename(d))
        t.to_csv(os.path.join(out, "turns.csv"), mode="a", header=not os.path.exists(os.path.join(out, "turns.csv")), index=False)
        r["kv"].assign(run=os.path.basename(d)).to_csv(os.path.join(out, "kv.csv"), mode="a",
                                                       header=not os.path.exists(os.path.join(out, "kv.csv")), index=False)
    ph = pd.DataFrame(rows)
    ph.to_csv(os.path.join(out, "phases.csv"), index=False)
    rt = pd.DataFrame(rets)
    rt.to_csv(os.path.join(out, "returns.csv"), index=False)
    if len(rt):
        returns_figure(out, rt)
    figure(out, runs)
    json.dump({"experiment": "1b_timeline", "runs": [os.path.basename(d) for d in a.runs], "slo": SLO},
              open(os.path.join(out, "meta.json"), "w"), indent=2)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(ph.drop(columns=["run"]).to_string(index=False))
        if len(rt):
            print("\ndirected returns:")
            print(rt.drop(columns=["run"]).to_string(index=False))
    print(f"written: {out}")


if __name__ == "__main__":
    main()
