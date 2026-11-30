"""Equal-weight z scores for 1a, against the logistic S1 (descriptive, first-batch data).

    cd prototype && ../.venv/bin/python <this file> <out_dir>

score = mean over features of  -(x - mean) / std     (signs fixed: less memory, or memory falling,
                                                       gives a higher score; no fitted weights)
Held-out by pressure shape like the rest of 1a: mean, std and the 5% threshold come from the
training shapes only.  Same data and labels as the deck recheck: first batch only (freeze.training_runs, not results/stage0),
cut at the safety stop, 40 valid runs.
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

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
a = SimpleNamespace(horizon=3.0, lead=2.0, fa=0.05, far=10.0)
VARIANTS = {
    "Z4: avail, free, Δ1 free, Δ3 free": ["avail__now", "free__now", "free__d1", "free__d3"],
    "Z6: all six S1 features": ["avail__now", "avail__d1", "avail__d3", "free__now", "free__d1", "free__d3"],
    "Z levels: avail, free": ["avail__now", "free__now"],
    "Z speed: Δ1 free, Δ3 free": ["free__d1", "free__d3"],
}


def zscore(calm, cols, stats):
    z = np.column_stack([-(calm[c].to_numpy(float) - stats[c][0]) / stats[c][1] for c in cols])
    with np.errstate(all="ignore"):
        return np.nanmean(z, axis=1)


def stats_of(calm, cols, mask):
    return {c: (np.nanmean(calm.loc[mask, c]), np.nanstd(calm.loc[mask, c])) for c in cols}


from pressure_score.freeze import training_runs  # noqa: E402
rows, _ = dataset.load_runs(training_runs(), include_invalid=False, k=5.0, harm="abs", abs_us=1000.0)
st = Study.from_rows(rows, a)
calm = st.calm
far = ev.far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), a.far)
shape = calm["run"].str.extract(r"_control_([a-z]+)_")[0].to_numpy()

res, oof = [], {}
for name, cols in VARIANTS.items():
    score, thr = np.full(len(calm), np.nan), np.full(len(calm), np.nan)
    for _, tr, te in ev.folds(calm):
        sts = stats_of(calm, cols, tr)
        s_tr = zscore(calm[tr], cols, sts)
        score[te] = zscore(calm[te], cols, sts)
        thr[te] = ev.threshold(s_tr, far[tr], a.fa)
    oof[name] = (score, thr)
for name, kw in [("S1 logistic (avail + free)", {"groups": ["avail", "free"]}),
                 ("B_avail logistic (avail)", {"groups": ["avail"]})]:
    s, t, _ = st.run(**kw)
    oof[name] = (s, t)
calm["neg_avail"] = -calm["avail__now"]
oof["one avail level"] = ev.oof_scores(calm, fixed="neg_avail", y=st.y, fa=a.fa, far_s=a.far)

for name, (s, t) in oof.items():
    m = ev.metrics(calm, st.events, s, t, **st.kw)
    row = {"score": name, "flagged": round(m["early_recall"] * m["events"]), "events": m["events"],
           "early_recall": m["early_recall"], "false_alarm": m["false_alarm"], "auc": m["auc"]}
    for sh in ["ramp", "saw", "step", "burst"]:
        ms = ev.metrics(calm, st.events, s, t, mask=(shape == sh), **st.kw)
        row[f"{sh}"] = f"{round(ms['early_recall'] * ms['events'])}/{ms['events']}"
        row[f"{sh}_fa"] = ms["false_alarm"]
    res.append(row)
tab = pd.DataFrame(res)
tab.to_csv(os.path.join(out, "simple_vs_logistic.csv"), index=False)

# the Z4 formula fitted on every run (in-sample), for showing what the score looks like
cols = VARIANTS["Z4: avail, free, Δ1 free, Δ3 free"]
allm = np.ones(len(calm), bool)
sts = stats_of(calm, cols, allm)
z_all = zscore(calm, cols, sts)
thr_all = ev.threshold(z_all, far, a.fa)
recipe = {"score": "mean of -(x - mean) / std over the features below (missing features skipped)",
          "features": {c: {"mean": float(m), "std": float(s)} for c, (m, s) in sts.items()},
          "threshold": float(thr_all), "fitted_on": {"calm_rows": int(len(calm)), "runs": int(calm['run'].nunique())}}
json.dump(recipe, open(os.path.join(out, "z4_formula.json"), "w"), indent=2)
q = lambda x: np.round(np.nanpercentile(x, [5, 25, 50, 75, 95]), 2).tolist()
near = calm["to_onset"].to_numpy() <= 3
dist = {"far from any slowdown": q(z_all[far]), "within 3 s of a slowdown": q(z_all[near])}
json.dump({"name": os.path.basename(out), "what": "equal-weight z scores vs logistic S1, held out by shape",
           "settings": vars(a), "z4_percentiles_5_25_50_75_95": dist}, open(os.path.join(out, "meta.json"), "w"), indent=2)

RUNS = ["20261128T012634Z_1a_control_ramp_random_f1_v1024random_r2",
        "20261128T013704Z_1a_control_saw_random_f1_v1024mixed_r1",
        "20261128T013336Z_1a_control_step_random_f1_v1024mixed_r1"]
fig, axes = plt.subplots(2, 3, figsize=(16, 6), sharex="col", dpi=150, gridspec_kw={"height_ratios": [1, 1.3]})
for j, run in enumerate(RUNS):
    r, _ = dataset.load_run(os.path.join("pressure_score/results", run), harm="abs", abs_us=1000.0)
    t0 = r["t"].iloc[0]
    t = r["t"].to_numpy() - t0
    z = zscore(r, cols, sts)
    on = r.loc[r["onset"] == 1, "t"].to_numpy() - t0
    press = r.loc[r["phase"] == "pressure", "t"].min() - t0
    a0, a1 = axes[0, j], axes[1, j]
    a0.plot(t, r["avail__now"] * 100, color="#2B63C9", lw=1.5, label="avail")
    a0.plot(t, r["free__now"] * 100, color="#D9822B", lw=1.5, label="free")
    a0.set_ylim(0, 80)
    a1.plot(t, z, color="#1B2430", lw=1.2)
    a1.axhline(thr_all, color="#B03A2E", ls="--", lw=1)
    a1.fill_between(t, np.nanmin(z) - 0.2, np.nanmax(z) + 0.2, where=z >= thr_all, color="#B03A2E", alpha=0.12, step="mid", lw=0)
    for ax in (a0, a1):
        ax.axvline(press, color="#888888", lw=0.8, ls=":")
        for o in on:
            ax.axvline(o, color="#B03A2E", lw=1)
        ax.grid(color="#E3E0D8", lw=0.6)
    a0.set_title(run.split("_control_")[1].replace("_v1024", ", victim ").replace("_", " "), fontsize=10, loc="left")
    a1.set_xlabel("seconds since the baseline started")
axes[0, 0].set_ylabel("% of RAM")
axes[0, 0].legend(fontsize=8, loc="lower left")
axes[1, 0].set_ylabel("memory-pressure score")
fig.suptitle(f"Equal-weight memory-pressure score = average of four z-scores: avail, free, and how fast free fell over 1 s and 3 s   "
             f"(red lines: onsets; dotted: pressure starts; dashed: 5% threshold {thr_all:.2f}; in-sample)",
             fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_z4_timelines.png"))

pd.set_option("display.width", 220)
show = tab.copy()
for c in ["early_recall", "false_alarm", "auc", "ramp_fa", "saw_fa", "step_fa", "burst_fa"]:
    show[c] = show[c].round(3)
print(show.to_string(index=False))
print("Z4 recipe:", json.dumps(recipe, indent=1))
print("Z4 distribution:", dist)
