"""One relief run on one time axis: KV builds up, the other app opens, KV is released (to the SSD,
dropped or parked), the app closes, KV comes back.  Used by figures.py.

    load(run_dir)      the run's frames on a shared time axis (seconds since the workload started)
    phases(r)          per phase (before the app opens / while it is open / after it closed): turns, TTFT,
                       TPOT, goodput, KV read back, tokens recomputed, release asked / done, SSD written,
                       seconds below floor + reserve, swap written, and the recovery time (seconds after the
                       app closed until the rolling median TTFT of 5 turns is back within 20 % of its median
                       before the app opened)
    returns(r)         one row per long-conversation return (TTFT, what it found, its TTFT when first built)
    figure(out, runs, name)   memory, KV location, TTFT and TPOT over time, one column per run

A turn belongs to the phase in which its request was sent.  The long returns are kept out of the
phase metrics.  vLLM-Metal runs have no KV data: the client cannot see whether vLLM kept, evicted or
recomputed a conversation's blocks, so their turns are "unknown".
"""

import os

import numpy as np
import pandas as pd

from .compare_policy import SLO, model_alpha, policy_label, run_frames
from .plot_style import COL2, log_axis, paper_style, save

COLORS = {"in memory": "#2a78d6", "purgeable": "#6a4ce2", "on SSD": "#eb6834", "dropped": "#1baf7a"}
TURN_KIND = {"in memory": ("o", "#52514e"), "from purgeable": ("v", "#6a4ce2"), "read back": ("s", "#eb6834"),
             "recomputed": ("^", "#1baf7a"), "unknown": ("D", "#9b9890")}
NAMES = {"watermark": "Store All", "watermark[admission never]": "Drop All",
         "watermark[order value,admission value]": "KVThrift",
         "watermark[order value,admission value,volatile]": "KVThrift + Volatile", "mzcache": "mzCache* Trigger",
         "vllm-metal[kv 16384 tok]": "vLLM-Metal", "none": "No Release"}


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
    kept = l["volatile_kept_cols"].fillna(0) if "volatile_kept_cols" in l else pd.Series(0, index=l.index)
    # where the turn's released KV came from, slowest source first; "in memory": nothing was released
    l["kind"] = np.where(rec > 0, "recomputed", np.where(rd > 0, "read back",
                                                         np.where(kept > 0, "from purgeable", "in memory")))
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
                                    "parked": ck.get("kv_volatile_mib", 0.0),
                                    "stored": ck["kv_stored_mib"], "dropped": ck["kv_dropped_mib"]}))
    if "kv_full_mib" in l:
        kv.append(pd.DataFrame({"t": l["t_done"], "resident": l["kv_resident_mib"], "parked": l.get("kv_volatile_mib", 0.0),
                                "stored": l["kv_stored_mib"], "dropped": l["kv_dropped_mib"]}))
    kv = (pd.concat(kv).sort_values("t").fillna({"parked": 0.0}) if kv
          else pd.DataFrame(columns=["t", "resident", "parked", "stored", "dropped"]))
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


def smooth(x, dt, seconds=2.0):
    """Rolling median over a few seconds: the sampler's 0.25 s readings swing with every allocation."""
    return x.rolling(max(1, int(round(seconds / dt))), center=True, min_periods=1).median()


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
                    "turns_from_purgeable": int((x["kind"] == "from purgeable").sum()),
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


def figure(out, runs, name="timeline"):
    plt = paper_style()
    n = len(runs)
    fig, axes = plt.subplots(4, n, figsize=(COL2 if n > 1 else 3.6, 5.4), sharex="col", sharey="row", squeeze=False,
                             gridspec_kw={"height_ratios": [1, 1, 1.15, 0.9]})
    for j, r in enumerate(runs):
        a_mem, a_kv, a_ttft, a_tpot = axes[:, j]
        for ax in axes[:, j]:
            if np.isfinite(r["t_open"]):
                b = r["t_close"] if np.isfinite(r["t_close"]) else r["end"]
                ax.axvspan(r["t_open"], b, color="#e9e6df", lw=0, zorder=0)
        a_mem.plot(r["avail"]["t"], smooth(r["avail"]["avail_mib"], r["dt"]) / 1024, color="#2a78d6", lw=0.6,
                   label="available")
        if len(r["app"]):
            a_mem.plot(r["app"]["t"], r["app"]["held_mib"] / 1024, color="#52514e", lw=1.0, label="other app")
        a_mem.axhline(r["line_mib"] / 1024, color="#B03A2E", ls="--", lw=0.7, label="floor + reserve")
        kv = r["kv"]
        if len(kv):
            layers = [k for k in ("resident", "parked", "stored", "dropped") if k != "parked" or kv["parked"].any()]
            names = dict(zip(("resident", "parked", "stored", "dropped"), COLORS))
            a_kv.stackplot(kv["t"], *[kv[k] / 1024 for k in layers], colors=[COLORS[names[k]] for k in layers],
                           labels=[names[k] for k in layers], lw=0, step="post")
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
        log_axis(a_ttft)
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
    save(fig, out, name)
    plt.close(fig)
