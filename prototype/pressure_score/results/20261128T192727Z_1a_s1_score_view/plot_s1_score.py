"""Timelines of the frozen S1 score (avail + free) on first-batch runs, with its inputs.

    cd prototype && ../.venv/bin/python <this file> <out_dir>
In-sample: S1 was fitted on these runs.  For seeing what the score does, not for its accuracy.
"""
import os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
sys.path.insert(0, os.getcwd())
from pressure_score import dataset, frozen

out = sys.argv[1]
spec = frozen.load()
S1 = spec["candidates"]["S1"]
RUNS = ["20261128T012634Z_1a_control_ramp_random_f1_v1024random_r2",
        "20261128T013704Z_1a_control_saw_random_f1_v1024mixed_r1",
        "20261128T013336Z_1a_control_step_random_f1_v1024mixed_r1"]
fig, axes = plt.subplots(3, len(RUNS), figsize=(16, 8), sharex="col", dpi=150,
                         gridspec_kw={"height_ratios": [1.2, 1, 1.4]})
rows_csv = []
for j, run in enumerate(RUNS):
    rows, info = dataset.load_run(os.path.join("pressure_score/results", run), harm="abs", abs_us=1000.0)
    t0 = rows["t"].iloc[0]
    t = rows["t"].to_numpy() - t0
    s, alarm = frozen.score(S1, rows)
    on = rows.loc[rows["onset"] == 1, "t"].to_numpy() - t0
    press = rows.loc[rows["phase"] == "pressure", "t"].min() - t0
    a0, a1, a2 = axes[0, j], axes[1, j], axes[2, j]
    a0.plot(t, rows["avail__now"] * 100, color="#2B63C9", lw=1.5, label="avail")
    a0.plot(t, rows["free__now"] * 100, color="#D9822B", lw=1.5, label="free")
    a0.set_ylim(0, 80)
    a1.semilogy(t, rows["p99_1s"] / 1000, color="#5F6B78", lw=1)
    a1.axhline(1, color="#B03A2E", ls="--", lw=1)
    a2.plot(t, s, color="#1B2430", lw=1.2)
    a2.axhline(S1["formula"]["threshold"], color="#B03A2E", ls="--", lw=1)
    a2.fill_between(t, 0, 1, where=alarm, color="#B03A2E", alpha=0.12, step="mid", lw=0)
    a2.set_ylim(0, 1.02)
    for a in (a0, a1, a2):
        a.axvline(press, color="#888888", lw=0.8, ls=":")
        for o in on:
            a.axvline(o, color="#B03A2E", lw=1)
        a.grid(color="#E3E0D8", lw=0.6)
    a0.set_title(run.split("_control_")[1].replace("_v1024", ", victim ").replace("_", " "), fontsize=10, loc="left")
    a2.set_xlabel("seconds since the baseline started")
    rows_csv.append(rows.assign(run=run, s1_score=s, s1_alarm=alarm)[["run", "t", "avail__now", "free__now", "p99_1s", "onset", "s1_score", "s1_alarm"]])
axes[0, 0].set_ylabel("% of RAM")
axes[0, 0].legend(fontsize=8, loc="lower left")
axes[1, 0].set_ylabel("victim 1 s p99 (ms)")
axes[2, 0].set_ylabel("S1 score")
fig.suptitle("Frozen S1 score (avail + free) on three first-batch runs   "
             f"(red lines: slowdown onsets; dotted: pressure starts; dashed: alarm threshold {S1['formula']['threshold']:.2f}; shaded: alarm on; in-sample)", fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(os.path.join(out, "fig_s1_score_timelines.png"))
import pandas as pd
pd.concat(rows_csv).to_csv(os.path.join(out, "s1_score_timelines.csv"), index=False)
print("ok")
