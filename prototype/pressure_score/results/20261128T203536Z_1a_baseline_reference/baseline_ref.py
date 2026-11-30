"""Z4 measured against each run's own baseline instead of the idle-machine average (1a).

    cd prototype && ../.venv/bin/python <this file> <out_dir>

Z4 = mean of -z over avail, free, 1 s change of free, 3 s change of free, z = (x - ref) / std.
    global      ref = training-row mean (the frozen S1)
    own         ref for avail and free = that run's own baseline phase (the 20 s before pressure:
                an idle machine in the control runs, the machine with the LLM loaded in the
                real runs); ref for the changes = training mean (about 0).  std always from the
                training rows: a 20 s baseline barely moves, its own std would blow z up.
Control runs (first batch, 40 valid): held out by shape, std / global ref / threshold from the
training shapes.  Real runs: everything from all 40 control runs, as a frozen score would be.
Descriptive: nothing here changes the frozen file.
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
LEVELS, CHANGES = ["avail__now", "free__now"], ["free__d1", "free__d3"]
COLS = LEVELS + CHANGES


def baseline_means(rows):
    """Per run: mean of avail and free over its baseline phase (first 2 s skipped)."""
    b = rows[(rows["phase"] == "baseline") & (rows["t_run"] >= 2.0)]
    return b.groupby("run")[LEVELS].mean()


def z4(calm, stats, mode, base):
    parts = []
    for c in COLS:
        mu, sd = stats[c]
        ref = calm["run"].map(base[c]).to_numpy(float) if (mode == "own" and c in LEVELS) else mu
        parts.append(-(calm[c].to_numpy(float) - ref) / sd)
    z = np.column_stack(parts)
    n = np.isfinite(z).sum(axis=1)
    return np.where(n > 0, np.nansum(z, axis=1) / np.maximum(n, 1), np.nan)


def stats_of(calm, mask):
    return {c: (float(np.nanmean(calm.loc[mask, c])), float(np.nanstd(calm.loc[mask, c]))) for c in COLS}


# control runs, held out by shape
rows_c, _ = dataset.load_runs(training_runs(), include_invalid=False, harm="abs", abs_us=1000.0)
st = Study.from_rows(rows_c, a)
calm = st.calm
base_c = baseline_means(rows_c)
far = ev.far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), a.far)
shape = calm["shape"].to_numpy()
res, oof = [], {}
for mode in ("global", "own"):
    score, thr = np.full(len(calm), np.nan), np.full(len(calm), np.nan)
    for _, tr, te in ev.folds(calm):
        sts = stats_of(calm, tr)
        s_tr = z4(calm[tr], sts, mode, base_c)
        score[te] = z4(calm[te], sts, mode, base_c)
        thr[te] = ev.threshold(s_tr, far[tr], a.fa)
    oof[mode] = (score, thr)
    m = ev.metrics(calm, st.events, score, thr, **st.kw)
    row = {"data": "control (held out by shape)", "reference": mode, "flagged": round(m["early_recall"] * m["events"]),
           "events": m["events"], "early_recall": m["early_recall"], "false_alarm": m["false_alarm"], "auc": m["auc"]}
    for sh in ["ramp", "saw", "step", "burst", "none", "cpu"]:
        ms = ev.metrics(calm, st.events, score, thr, mask=(shape == sh), **st.kw)
        row[sh] = f"{round(ms['early_recall'] * ms['events']) if ms['events'] else 0}/{ms['events']}, FA {ms['false_alarm'] * 100:.1f}%"
    res.append(row)

# real runs: frozen-style, everything from all control runs
rows_r, info_r = dataset.load_runs([os.path.join("pressure_score", "results", "real")], include_invalid=False,
                                   harm="abs", abs_us=1000.0)
calm_r = ev.calm_rows(rows_r)
base_r = baseline_means(rows_r)
far_r = ev.far_negative(calm_r["to_onset"].to_numpy(), calm_r["observed_s"].to_numpy(), a.far)
sts_all = stats_of(calm, np.ones(len(calm), bool))
thr_all = {}
for mode in ("global", "own"):
    s_c = z4(calm, sts_all, mode, base_c)
    thr_all[mode] = ev.threshold(s_c, far, a.fa)
    s_r = z4(calm_r, sts_all, mode, base_r)
    alarm = (s_r >= thr_all[mode]) & np.isfinite(s_r)
    calm_r[f"z4_{mode}"], calm_r[f"alarm_{mode}"] = s_r, alarm
    ph = calm_r["phase"].to_numpy()
    res.append({"data": "real (WildChat on 8B, 3 runs, 0 onsets)", "reference": mode, "flagged": 0, "events": 0,
                "early_recall": np.nan, "false_alarm": float(alarm[far_r].mean()), "auc": np.nan,
                "baseline_phase_alarm": float(alarm[ph == "baseline"].mean()),
                "pressure_phase_alarm": float(alarm[ph == "pressure"].mean())})
tab = pd.DataFrame(res)
tab.to_csv(os.path.join(out, "baseline_reference.csv"), index=False)
calm_r[["run", "t", "phase", "avail__now", "free__now", "free__d1", "free__d3", "z4_global", "z4_own",
        "alarm_global", "alarm_own"]].to_csv(os.path.join(out, "real_scores.csv"), index=False)
json.dump({"name": os.path.basename(out), "what": "Z4 with global vs own-baseline reference",
           "settings": vars(a), "thresholds_all_control": thr_all, "training_stats": sts_all,
           "real_baseline_means": base_r.round(4).to_dict(orient="index"),
           "control_baseline_means_median": base_c.median().round(4).to_dict()},
          open(os.path.join(out, "meta.json"), "w"), indent=2)

# figure: the three real runs
runs = sorted(calm_r["run"].unique())
fig, axes = plt.subplots(2, len(runs), figsize=(16, 6), sharex="col", dpi=150, gridspec_kw={"height_ratios": [1, 1.3]})
for j, run in enumerate(runs):
    r = rows_r[rows_r["run"] == run]
    c = calm_r[calm_r["run"] == run]
    t0 = r["t"].iloc[0]
    press = r.loc[r["phase"] == "pressure", "t"].min() - t0
    rec = r.loc[r["phase"] == "recovery", "t"].min() - t0
    a0, a1 = axes[0, j], axes[1, j]
    a0.plot(r["t"] - t0, r["avail__now"] * 100, color="#2B63C9", lw=1.5, label="avail")
    a0.plot(r["t"] - t0, r["free__now"] * 100, color="#D9822B", lw=1.5, label="free")
    a0.set_ylim(0, 80)
    a1.plot(c["t"] - t0, c["z4_global"], color="#9AA3AE", lw=1.1, label="score vs the average of an idle machine (frozen version)")
    a1.plot(c["t"] - t0, c["z4_own"], color="#1B2430", lw=1.3, label="score vs this run's own 20 s baseline")
    a1.axhline(thr_all["global"], color="#9AA3AE", ls="--", lw=1)
    a1.axhline(thr_all["own"], color="#B03A2E", ls="--", lw=1)
    for ax in (a0, a1):
        ax.axvline(press, color="#888888", lw=0.8, ls=":")
        ax.axvline(rec, color="#888888", lw=0.8, ls=":")
        ax.grid(color="#E3E0D8", lw=0.6)
    seed = run.split("_s")[1].split("_")[0]
    a0.set_title(f"real run, WildChat seed {seed} (safety stop at the second dotted line)", fontsize=10, loc="left")
    a1.set_xlabel("seconds since the baseline started")
axes[0, 0].set_ylabel("% of RAM")
axes[0, 0].legend(fontsize=8, loc="upper left")
axes[1, 0].set_ylabel("memory-pressure score")
axes[1, 0].legend(fontsize=8, loc="lower left")
fig.suptitle("Equal-weight memory-pressure score on the real runs: what counts as normal?\n"
             "score = average of four z-scores (how far below normal avail and free are, and how fast free is falling over 1 s and 3 s)\n"
             "dashed: each version's 5% alarm threshold; no slowdowns occurred, so every alarm is false",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_real_reference.png"))

pd.set_option("display.width", 250)
show = tab.copy()
for c in ["early_recall", "false_alarm", "auc", "baseline_phase_alarm", "pressure_phase_alarm"]:
    show[c] = show[c].astype(float).round(3)
print(show.to_string(index=False))
print("thresholds:", {k: round(v, 3) for k, v in thr_all.items()})
print("baseline means, real:", base_r.round(3).to_dict(orient="index"))
print("baseline means, control median:", base_c.median().round(3).to_dict())
