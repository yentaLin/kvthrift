"""avail + X table for experiment 1a, on the existing control runs.

Same settings as results/20261128T020049Z_1a_analysis (harm abs 1 ms, y_3, lead 2 s, FA 5%,
far 10 s, leave-one-shape-out folds via analyze.Study.run).  Also repeats it on runs that
started with <= 1 GiB swap.  Usage (from prototype/):
    ../.venv/bin/python <this file> <out_dir>
"""
import json
import os
import sys
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, os.getcwd())
from pressure_score import dataset  # noqa: E402
from pressure_score.analyze import Study  # noqa: E402
from pressure_score.features import GROUPS  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
a = SimpleNamespace(horizon=3.0, lead=2.0, fa=0.05, far=10.0)
rows, runs = dataset.load_runs(["pressure_score/results"], include_invalid=False, k=5.0, harm="abs", abs_us=1000.0)

start_swap = {}
for r in runs["run"]:
    try:
        m = json.load(open(os.path.join("pressure_score/results", r, "meta.json")))
        start_swap[r] = m["start_state"]["swap_used_mib"]
    except Exception:
        start_swap[r] = float("nan")

sets = [["avail"]] + [["avail", g] for g in GROUPS if g != "avail"] + [["avail", "free", "swap_used"],
                                                                       ["avail", "swap_used", "free", "swapout"]]
for name, mask_fn in [("all", lambda s: True), ("swap_le_1g", lambda s: s <= 1024)]:
    sub = rows[rows["run"].map(lambda r: mask_fn(start_swap.get(r, float("nan"))))]
    study = Study.from_rows(sub, a)
    res = []
    for s in sets:
        _, _, m = study.run(s)
        res.append({"signals": "+".join(s), **m, "recall_minus_fa": m["early_recall"] - m["false_alarm"]})
    df = pd.DataFrame(res)
    df.to_csv(os.path.join(out, f"avail_plus_x_{name}.csv"), index=False)
    print(f"\n== {name}: runs {sub['run'].nunique()}, calm rows {len(study.calm)}, onsets {len(study.events)}")
    print(df[["signals", "early_recall", "false_alarm", "recall_minus_fa", "auc", "median_lead_s"]]
          .round(3).to_string(index=False))
