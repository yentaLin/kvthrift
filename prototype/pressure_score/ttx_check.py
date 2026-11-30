"""Offline check of the TTX <= L trigger on the real-workload runs (no new runs).

    python -m pressure_score.ttx_check [run dirs or folders]   (default: results/real, results/policy)

For every run, over the pressure window (cut at the safety stop):

    A      avail = (free + inactive) * page                      sampler, every 0.25 s
    fp     the engine's phys_footprint                           run_real's pressure.csv, every 0.25 s
    r_raw  = max(0, (A[t-3 s] - A[t]) / 3 s)                     drop of avail
    r_ext  = max(0, (A[t-3 s] - A[t] - (fp[t] - fp[t-3 s])) / 3 s)   drop not explained by our own growth
    M      = A - F - R - T                                       room above the line (F = 10 % RAM, R = 1 GiB, T = 512 MiB)
    TTX    = M / r   (inf when r = 0)
    L      = dt_next_safe_point + Q / u                          Q = --batch-mib, u = --reclaim-mibps

Decision points are the engine's turn starts (the only safe points the runs had); dt_next_safe_point
is the previous turn's duration (the controller cannot know this one's yet).  A decision point
fires when TTX <= L while M > 0 (an early start; M <= 0 is the watermark rule's case).

Reports, per run and signal (raw, ext):
    noise       r over the baseline (engine idle) and the pressure window: median, p95
    fires       decision points that fired; how many were followed by M <= 0 within --horizon-s
                (useful) and how many were not (false starts)
    lead        for each first crossing of M <= 0 after >= 10 s above: seconds between the last
                decision point that fired before it and the crossing (none = no warning)
    prediction  |error| of A(t+h) predicted by the last 3 s trend, against "no change", h = 1, 2, 5 s
                (ext: the trend of A + fp, i.e. what the rest of the machine does)

safe points  the same at turn starts only (engine idle, after clear_cache): the next turn start's
             avail predicted by no change, by our own KV growth (known), and by our KV growth plus
             the external trend measured between the two previous turn starts; runs without a
             release policy only (a release changes avail on purpose)
dips         how far avail falls inside each turn below its value at the turn start, by prompt
             length (what the transient T has to cover)

Writes results/<UTC>_1a_ttx_check/ (per_run.csv, decisions.csv, prediction.csv, crossings.csv,
fig_ttx.png, meta.json).
"""

import argparse
import glob
import json
import os
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MiB = 2**20


def load(d):
    meta = json.load(open(os.path.join(d, "meta.json")))
    s = meta["settings"]
    sig = pd.read_csv(os.path.join(d, "signals.csv"))
    page = sig["page_size"].iloc[0]
    total = sig["total_pages"].iloc[0] * page / MiB
    sig["A"] = (sig["free_count"] + sig["inactive_count"]) * page / MiB
    ph = pd.read_csv(os.path.join(d, "phases.csv")).set_index("phase")["t_mono"]
    t0 = ph["pressure"]
    t1 = meta.get("abort_t_mono") or ph.get("recovery")
    pr = pd.read_csv(os.path.join(d, "pressure.csv"))
    pr = pr[pr["running"] == 1]
    llm = pd.read_csv(os.path.join(d, "llm.csv"))
    if "t_start" not in llm or llm["t_start"].isna().all():
        llm["t_start"] = llm["t_mono"] - llm["total_s"]
    # engine footprint on the sampler's clock; before the window the engine is idle, so hold its first value
    fp = np.interp(sig["t_mono"], pr["t_mono"], pr["footprint_mib"], left=pr["footprint_mib"].iloc[0],
                   right=pr["footprint_mib"].iloc[-1])
    sig["fp"] = fp
    line = s.get("floor_frac", 0.10) * total + s.get("reserve_mib", 1024.0) + s.get("transient_mib", 512.0)
    return meta, s, sig, llm, t0, t1, line


def trend(sig, col, win_s=3.0):
    """Signed slope (MiB/s, positive = falling) of sig[col] over the last win_s, on the sampler's rows."""
    t, x = sig["t_mono"].to_numpy(), sig[col].to_numpy()
    j = np.searchsorted(t, t - win_s)
    dt = t - t[j]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(dt > 0.5 * win_s, (x[j] - x) / dt, np.nan)


def analyse_run(d, a):
    meta, s, sig, llm, t0, t1, line = load(d)
    sig["Afp"] = sig["A"] + sig["fp"]
    sig["slope_raw"] = trend(sig, "A")
    sig["slope_ext"] = trend(sig, "Afp")
    sig["M"] = sig["A"] - line
    name = os.path.basename(d)
    policy = s.get("policy", "none")
    base = sig[(sig["t_mono"] >= t0 - 20) & (sig["t_mono"] < t0)]
    win = sig[(sig["t_mono"] >= t0) & (sig["t_mono"] <= t1)]
    out = {"run": name, "policy": policy, "seed": s.get("seed"), "window_s": round(t1 - t0, 1)}
    for k in ("raw", "ext"):
        for lab, part in (("baseline", base), ("pressure", win)):
            r = part[f"slope_{k}"].clip(lower=0).dropna()
            out[f"r_{k}_{lab}_median"] = round(float(r.median()), 1)
            out[f"r_{k}_{lab}_p95"] = round(float(r.quantile(0.95)), 1)

    # decision points: turn starts inside the window
    l = llm[(llm["t_start"] >= t0) & (llm["t_start"] <= t1)].sort_values("t_start").reset_index(drop=True)
    prev_dur = l["total_s"].shift(1).fillna(l["total_s"].median())
    reclaim_s = a.batch_mib / a.reclaim_mibps
    tt = sig["t_mono"].to_numpy()
    rows = []
    for i, ts in enumerate(l["t_start"]):
        j = max(0, np.searchsorted(tt, ts, side="right") - 1)        # last row the controller could read
        M = sig["M"].iat[j]
        Lt = prev_dur.iat[i] + reclaim_s
        future = sig[(sig["t_mono"] > ts) & (sig["t_mono"] <= min(ts + a.horizon_s, t1))]
        crossed = bool((future["M"] <= 0).any())
        row = {"run": name, "policy": policy, "t": round(ts - t0, 2), "M_mib": round(M, 0), "L_s": round(Lt, 2),
               "crossed_within_h": crossed}
        for k in ("raw", "ext"):
            r = max(0.0, sig[f"slope_{k}"].iat[j]) if np.isfinite(sig[f"slope_{k}"].iat[j]) else 0.0
            ttx = M / r if r > 0 else np.inf
            row[f"r_{k}"] = round(r, 1)
            row[f"ttx_{k}"] = round(ttx, 2) if np.isfinite(ttx) else np.inf
            row[f"fire_{k}"] = bool(M > 0 and ttx <= Lt)
        rows.append(row)
    dec = pd.DataFrame(rows)

    # first crossings of M <= 0 after >= 10 s above the line
    cross = []
    above_since = None
    for t, M in zip(win["t_mono"], win["M"]):
        if M > 0:
            above_since = t if above_since is None else above_since
        else:
            if above_since is not None and t - above_since >= 10:
                rec = {"run": name, "policy": policy, "t_cross": round(t - t0, 2)}
                before = dec[dec["t"] < t - t0] if len(dec) else dec
                for k in ("raw", "ext"):
                    f = before[before[f"fire_{k}"]] if len(before) else before
                    f = f[f["t"] >= above_since - t0] if len(f) else f
                    rec[f"lead_{k}_s"] = round(t - t0 - f["t"].iloc[0], 2) if len(f) else np.nan
                    rec[f"warned_{k}"] = bool(len(f))
                cross.append(rec)
            above_since = None
    for k in ("raw", "ext"):
        if len(dec):
            f = dec[dec[f"fire_{k}"]]
            out[f"fires_{k}"] = len(f)
            out[f"fires_{k}_useful"] = int(f["crossed_within_h"].sum())
            out[f"fires_{k}_false"] = int((~f["crossed_within_h"]).sum())
        out[f"crossings_warned_{k}"] = int(sum(c[f"warned_{k}"] for c in cross))
    out["decision_points"] = len(dec)
    out["decision_points_M_le_0"] = int((dec["M_mib"] <= 0).sum()) if len(dec) else 0
    out["crossings"] = len(cross)

    # linear prediction against "no change"
    pred = []
    t, A, Afp = win["t_mono"].to_numpy(), win["A"].to_numpy(), win["Afp"].to_numpy()
    for h in (1.0, 2.0, 5.0):
        k = np.searchsorted(t, t + h)
        ok = (k < len(t)) & np.isfinite(win["slope_raw"].to_numpy()) & np.isfinite(win["slope_ext"].to_numpy())
        idx = np.where(ok)[0]
        if not len(idx):
            continue
        kk = k[idx]
        e_hold = np.abs(A[kk] - A[idx])
        e_raw = np.abs(A[kk] - (A[idx] - win["slope_raw"].to_numpy()[idx] * h))
        e_hold_ext = np.abs(Afp[kk] - Afp[idx])
        e_ext = np.abs(Afp[kk] - (Afp[idx] - win["slope_ext"].to_numpy()[idx] * h))
        pred.append({"run": name, "policy": policy, "h_s": h, "n": len(idx),
                     "A_no_change_median": round(float(np.median(e_hold)), 1),
                     "A_trend_median": round(float(np.median(e_raw)), 1),
                     "A_no_change_p95": round(float(np.quantile(e_hold, 0.95)), 1),
                     "A_trend_p95": round(float(np.quantile(e_raw, 0.95)), 1),
                     "Afp_no_change_median": round(float(np.median(e_hold_ext)), 1),
                     "Afp_trend_median": round(float(np.median(e_ext)), 1),
                     "Afp_no_change_p95": round(float(np.quantile(e_hold_ext, 0.95)), 1),
                     "Afp_trend_p95": round(float(np.quantile(e_ext, 0.95)), 1)})
    return out, dec, pd.DataFrame(cross), pd.DataFrame(pred), (sig, win, t0, line, dec)


def safe_points(d):
    """Prediction of the next turn start's avail from turn-start readings only."""
    meta, s, sig, llm, t0, t1, line = load(d)
    if s.get("policy", "none") != "none":
        return pd.DataFrame()
    l = llm[(llm["t_start"] >= t0) & (llm["t_start"] <= t1)].reset_index(drop=True)
    t, A = sig["t_mono"].to_numpy(), sig["A"].to_numpy()
    a = np.array([A[max(0, np.searchsorted(t, x) - 1)] for x in l["t_start"]])
    kv = l["kv_resident_mib"].to_numpy()                 # after each turn
    rows = []
    for i in range(2, len(l) - 1):
        g0, g1 = l["t_start"].iat[i] - l["t_start"].iat[i - 1], l["t_start"].iat[i + 1] - l["t_start"].iat[i]
        r_ext = max(0.0, (a[i - 1] - a[i] - (kv[i - 1] - kv[i - 2])) / g0)
        own = kv[i] - kv[i - 1]
        rows.append({"run": os.path.basename(d), "t": round(l["t_start"].iat[i] - t0, 2), "gap_s": round(g1, 2),
                     "r_ext_mibps": round(r_ext, 1),
                     "err_no_change": abs(a[i + 1] - a[i]), "err_own_kv": abs(a[i + 1] - (a[i] - own)),
                     "err_own_kv_plus_trend": abs(a[i + 1] - (a[i] - own - r_ext * g1)),
                     "err_avail_trend": abs(a[i + 1] - (a[i] - (a[i - 1] - a[i]) / g0 * g1))})
    return pd.DataFrame(rows)


def dips(d):
    """avail at each turn start minus the lowest avail during that turn."""
    meta, s, sig, llm, t0, t1, line = load(d)
    t, A, W = sig["t_mono"].to_numpy(), sig["A"].to_numpy(), sig["wire_count"].to_numpy() * sig["page_size"].iloc[0] / MiB
    rows = []
    for x, y, p in zip(llm["t_start"], llm["t_mono"], llm["prompt_tokens"]):
        i, j = max(0, np.searchsorted(t, x) - 1), np.searchsorted(t, y)
        if j > i + 1:
            rows.append({"run": os.path.basename(d), "policy": s.get("policy", "none"), "prompt_tokens": p,
                         "dip_mib": round(A[i] - A[i:j + 1].min(), 1), "wired_rise_mib": round(W[i:j + 1].max() - W[i], 1)})
    return pd.DataFrame(rows)


def figure(out, views):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(views)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 6), dpi=150, squeeze=False, sharex="col")
    for j, (name, (sig, win, t0, line, dec)) in enumerate(views):
        a0, a1 = axes[0, j], axes[1, j]
        x = win["t_mono"] - t0
        a0.plot(x, win["A"] / 1024, color="#2B63C9", lw=1, label="available memory")
        a0.axhline(line / 1024, color="#B03A2E", ls="--", lw=1, label="floor + reserve + transient")
        if len(dec):
            for k, c, m in (("raw", "#9AA3AE", "v"), ("ext", "#E07B39", "^")):
                f = dec[dec[f"fire_{k}"]]
                a0.plot(f["t"], np.interp(f["t"], x, win["A"]) / 1024, m, color=c, ms=5,
                        label=f"early start ({'avail trend' if k == 'raw' else 'trend minus own growth'})")
        a1.plot(x, win["slope_raw"].clip(lower=0), color="#9AA3AE", lw=0.8, label="avail drop rate")
        a1.plot(x, win["slope_ext"].clip(lower=0), color="#E07B39", lw=0.8, label="drop rate minus own growth")
        a0.set_title(name.split("_1a_real_llm_")[1][:40], fontsize=8, loc="left")
        a0.set_ylabel("GiB")
        a1.set_ylabel("MiB/s (3 s window)")
        a1.set_xlabel("seconds since the pressure window started")
        for ax in (a0, a1):
            ax.grid(color="#E3E0D8", lw=0.6)
        if j == 0:
            a0.legend(fontsize=6)
            a1.legend(fontsize=6)
    fig.suptitle("TTX <= L early-start check on recorded runs (markers: turn starts where it would fire)",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_ttx.png"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[os.path.join(HERE, "results", "real"), os.path.join(HERE, "results", "policy")])
    ap.add_argument("--batch-mib", type=float, default=192.0)
    ap.add_argument("--reclaim-mibps", type=float, default=180.0, help="measured release speed (real.md 6.1: 936 MiB in 5.1 s)")
    ap.add_argument("--horizon-s", type=float, default=10.0)
    ap.add_argument("--out-root", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    dirs = sorted({os.path.dirname(m) for p in a.paths for m in glob.glob(os.path.join(p, "**", "llm.csv"), recursive=True)})
    per, decs, crs, preds, views = [], [], [], [], []
    for d in dirs:
        o, dec, cr, pr, view = analyse_run(d, a)
        per.append(o); decs.append(dec); crs.append(cr); preds.append(pr); views.append((os.path.basename(d), view))
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1a_ttx_check")
    os.makedirs(out)
    per = pd.DataFrame(per)
    per.to_csv(os.path.join(out, "per_run.csv"), index=False)
    pd.concat(decs).to_csv(os.path.join(out, "decisions.csv"), index=False)
    cr = pd.concat(crs) if any(len(c) for c in crs) else pd.DataFrame()
    cr.to_csv(os.path.join(out, "crossings.csv"), index=False)
    pr = pd.concat(preds)
    pr.to_csv(os.path.join(out, "prediction.csv"), index=False)
    json.dump({"experiment": "1a_ttx_check", "runs": [os.path.basename(d) for d in dirs], "settings": vars(a),
               "note": "offline; turn starts are the only decision points the recorded runs have"},
              open(os.path.join(out, "meta.json"), "w"), indent=2)
    figure(out, views)
    sp = pd.concat([safe_points(d) for d in dirs])
    sp.to_csv(os.path.join(out, "safe_points.csv"), index=False)
    dp = pd.concat([dips(d) for d in dirs])
    dp.to_csv(os.path.join(out, "dips.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(per.drop(columns=["run"]).to_string(index=False))
        print(cr.to_string(index=False))
        print(pr.drop(columns=["run"]).to_string(index=False))
        print(sp.drop(columns=["run", "t"]).describe(percentiles=[0.5, 0.9]).round(0).to_string())
        dp["prompt"] = pd.cut(dp["prompt_tokens"], [0, 500, 1500, 3000, 9000])
        print(dp.groupby("prompt", observed=True)[["dip_mib", "wired_rise_mib"]].describe(percentiles=[0.5, 0.9]).round(0).T.to_string())
    print(f"written: {out}")


if __name__ == "__main__":
    main()
