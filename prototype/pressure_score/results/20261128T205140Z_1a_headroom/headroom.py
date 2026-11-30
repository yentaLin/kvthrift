"""Headroom score for 1a: pressure measured against the memory left after the model loaded.

    cd prototype && ../.venv/bin/python <this file> <out_dir>

Per run, H0 = mean avail over the baseline phase (first 2 s skipped): an idle machine in the
control runs, the machine with the 8B model loaded (KV empty) in the real runs.
    used  = clip((H0 - avail) / (H0 - FLOOR), 0, 1)           share of the headroom used up
    rate  = max(0, -(3 s change of avail) / 3)                 share of RAM lost per second
    ttx   = (avail - FLOOR) / rate                             seconds until the floor
    soon  = clip(T0 / ttx, 0, 1)                               1 when the floor is T0 s away or less
    HR    = max(used, soon)
FLOOR = 0.10 (avail never fell below 11.7% in the first batch), T0 = 10 s; both fixed by hand.
Compared with Z4 (idle-machine reference) and Z4 (own-baseline reference).  Control runs held
out by shape (threshold from the training shapes at 5%); real runs scored with thresholds from
all 40 control runs.  Descriptive: the frozen file is not changed.
"""
import json
import os
import sys
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from pressure_score import dataset  # noqa: E402
from pressure_score import evaluate as ev  # noqa: E402
from pressure_score.analyze import Study  # noqa: E402
from pressure_score.freeze import training_runs  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
a = SimpleNamespace(horizon=3.0, lead=2.0, fa=0.05, far=10.0)
FLOOR, T0 = 0.10, 10.0
Z_COLS, Z_LEVELS = ["avail__now", "free__now", "free__d1", "free__d3"], ["avail__now", "free__now"]


def baseline_means(rows):
    b = rows[(rows["phase"] == "baseline") & (rows["t_run"] >= 2.0)]
    return b.groupby("run")[Z_LEVELS].mean()


def parts(df, base):
    h0 = df["run"].map(base["avail__now"]).to_numpy(float)
    av = df["avail__now"].to_numpy(float)
    used = np.clip((h0 - av) / np.maximum(h0 - FLOOR, 1e-6), 0, 1)
    rate = np.maximum(0.0, -df["avail__d3"].to_numpy(float) / 3.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ttx = np.where(rate > 0, np.maximum(av - FLOOR, 0) / rate, np.inf)
        soon = np.clip(T0 / ttx, 0, 1)
    soon = np.where(np.isnan(av), np.nan, np.nan_to_num(soon, nan=0.0))
    return used, soon


def score(df, base, kind, stats=None):
    if kind == "HR":
        u, s = parts(df, base)
        return np.fmax(u, s)
    if kind == "HR used only":
        return parts(df, base)[0]
    if kind == "HR soon only":
        return parts(df, base)[1]
    own = kind == "Z4 own baseline"
    z = np.column_stack([-(df[c].to_numpy(float) - (df["run"].map(base[c]).to_numpy(float) if own and c in Z_LEVELS
                                                     else stats[c][0])) / stats[c][1] for c in Z_COLS])
    n = np.isfinite(z).sum(axis=1)
    return np.where(n > 0, np.nansum(z, axis=1) / np.maximum(n, 1), np.nan)


def stats_of(df, mask):
    return {c: (float(np.nanmean(df.loc[mask, c])), float(np.nanstd(df.loc[mask, c]))) for c in Z_COLS}


KINDS = ["Z4 idle reference (frozen)", "Z4 own baseline", "HR", "HR used only", "HR soon only"]

rows_c, _ = dataset.load_runs(training_runs(), include_invalid=False, harm="abs", abs_us=1000.0)
st = Study.from_rows(rows_c, a)
calm = st.calm
base_c = baseline_means(rows_c)
far = ev.far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), a.far)
shape = calm["shape"].to_numpy()
res = []
for k in KINDS:
    sc, th = np.full(len(calm), np.nan), np.full(len(calm), np.nan)
    for _, tr, te in ev.folds(calm):
        sts = stats_of(calm, tr)
        s_tr = score(calm[tr], base_c, k, sts)
        sc[te] = score(calm[te], base_c, k, sts)
        th[te] = ev.threshold(s_tr, far[tr], a.fa)
    m = ev.metrics(calm, st.events, sc, th, **st.kw)
    row = {"data": "control, held out", "score": k, "flagged": f"{round(m['early_recall'] * m['events'])}/{m['events']}",
           "early_recall": m["early_recall"], "false_alarm": m["false_alarm"], "auc": m["auc"],
           "median_lead_s": m["median_lead_s"]}
    for sh in ["ramp", "saw", "step", "burst"]:
        ms = ev.metrics(calm, st.events, sc, th, mask=(shape == sh), **st.kw)
        row[sh] = f"{round(ms['early_recall'] * ms['events'])}/{ms['events']} FA {ms['false_alarm'] * 100:.1f}%"
    res.append(row)

rows_r, _ = dataset.load_runs([os.path.join("pressure_score", "results", "real")], include_invalid=False,
                              harm="abs", abs_us=1000.0)
calm_r = ev.calm_rows(rows_r)
base_r = baseline_means(rows_r)
far_r = ev.far_negative(calm_r["to_onset"].to_numpy(), calm_r["observed_s"].to_numpy(), a.far)
sts_all = stats_of(calm, np.ones(len(calm), bool))
thr_all, real_scores = {}, {}
for k in KINDS:
    thr_all[k] = float(ev.threshold(score(calm, base_c, k, sts_all), far, a.fa))
    s_r = score(calm_r, base_r, k, sts_all)
    real_scores[k] = s_r
    al = (s_r >= thr_all[k]) & np.isfinite(s_r)
    ph = calm_r["phase"].to_numpy()
    res.append({"data": "real, 3 runs, 0 onsets", "score": k, "false_alarm": float(al[far_r].mean()),
                "baseline_alarm": float(al[ph == "baseline"].mean()), "pressure_alarm": float(al[ph == "pressure"].mean()),
                "threshold": thr_all[k], "max_score_pressure": float(np.nanmax(s_r[ph == "pressure"])),
                "max_over_threshold": float(np.nanmax(s_r[ph == "pressure"]) / thr_all[k]) if thr_all[k] > 0 else np.nan})
tab = pd.DataFrame(res)
tab.to_csv(os.path.join(out, "headroom_vs_z4.csv"), index=False)
pd.DataFrame({"run": calm_r["run"], "t": calm_r["t"], "phase": calm_r["phase"], "avail": calm_r["avail__now"],
              **{k: v for k, v in real_scores.items()}}).to_csv(os.path.join(out, "real_scores.csv"), index=False)
json.dump({"name": os.path.basename(out), "what": "headroom score vs Z4 (two references)", "floor": FLOOR, "t0_s": T0,
           "settings": vars(a), "thresholds_all_control": thr_all,
           "H0_real": base_r["avail__now"].round(4).to_dict(), "H0_control_median": float(base_c["avail__now"].median())},
          open(os.path.join(out, "meta.json"), "w"), indent=2)

# figure: real runs (HR with its two parts) and one control ramp for comparison
runs = sorted(calm_r["run"].unique())
ramp = "20261128T012634Z_1a_control_ramp_random_f1_v1024random_r2"
panels = [(rows_r, calm_r, base_r, r, f"real, WildChat seed {r.split('_s')[1].split('_')[0]} (8B loaded, H0 = {base_r.loc[r, 'avail__now']:.2f})") for r in runs]
panels.append((rows_c, calm, base_c, ramp, f"control ramp (idle machine, H0 = {base_c.loc[ramp, 'avail__now']:.2f})"))
fig, axes = plt.subplots(2, len(panels), figsize=(19, 6), sharex="col", dpi=150, gridspec_kw={"height_ratios": [1, 1.3]})
for j, (rows, cl, base, run, title) in enumerate(panels):
    r = rows[rows["run"] == run]
    c = cl[cl["run"] == run]
    t0 = r["t"].iloc[0]
    u, s = parts(c, base)
    a0, a1 = axes[0, j], axes[1, j]
    a0.plot(r["t"] - t0, r["avail__now"] * 100, color="#2B63C9", lw=1.5, label="avail")
    a0.axhline(base.loc[run, "avail__now"] * 100, color="#2B63C9", ls="--", lw=0.8, label="H0")
    a0.axhline(FLOOR * 100, color="#888888", ls=":", lw=0.8, label="floor")
    a0.set_ylim(0, 80)
    a1.plot(c["t"] - t0, u, color="#2B63C9", lw=1.0, label="used")
    a1.plot(c["t"] - t0, s, color="#D9822B", lw=1.0, label="soon")
    a1.plot(c["t"] - t0, np.fmax(u, s), color="#1B2430", lw=1.4, label="HR = max")
    a1.axhline(thr_all["HR"], color="#B03A2E", ls="--", lw=1)
    a1.set_ylim(-0.02, 1.05)
    for o in r.loc[r["onset"] == 1, "t"] - t0:
        a0.axvline(o, color="#B03A2E", lw=1)
        a1.axvline(o, color="#B03A2E", lw=1)
    for ph in ("pressure", "recovery"):
        if (r["phase"] == ph).any():
            for ax in (a0, a1):
                ax.axvline(r.loc[r["phase"] == ph, "t"].min() - t0, color="#888888", lw=0.8, ls=":")
    for ax in (a0, a1):
        ax.grid(color="#E3E0D8", lw=0.6)
    a0.set_title(title, fontsize=9, loc="left")
    a1.set_xlabel("seconds since the baseline started")
axes[0, 0].set_ylabel("% of RAM")
axes[0, 0].legend(fontsize=7, loc="upper right")
axes[1, 0].set_ylabel("headroom score")
axes[1, 0].legend(fontsize=7, loc="upper left")
fig.suptitle(f"Headroom score HR = max(used, soon), floor {FLOOR:.2f}, T0 {T0:g} s "
             f"(dashed red: 5% threshold {thr_all['HR']:.2f} from the control runs; red lines: slowdown onsets)",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_headroom.png"))

pd.set_option("display.width", 260)
show = tab.copy()
for c in show.columns:
    if show[c].dtype.kind == "f":
        show[c] = show[c].round(3)
print(show.drop(columns=["data"]).to_string(index=False))
print("H0 real:", base_r["avail__now"].round(3).to_dict())
