"""Recompute every 1a number in the group deck under the old labels (no safety-stop cut, as in
20261128T020049Z_1a_analysis) and the current labels (c629a30: cut at the safety stop).

    cd prototype && ../.venv/bin/python <this file> <out_dir>

Settings as the deck: harm abs 1 ms, y_3, lead 2 s, FA 5%, far 10 s, leave-one-shape-out.
"""
import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from pressure_score import dataset  # noqa: E402
from pressure_score import evaluate as ev  # noqa: E402
from pressure_score.analyze import Study, forward, nested_selection, select  # noqa: E402
from pressure_score.features import GROUPS  # noqa: E402

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
a = SimpleNamespace(horizon=3.0, lead=2.0, fa=0.05, far=10.0)
cut = dataset.safety_stop_time
tables = {k: [] for k in ("workload", "single", "combined", "avail_by_shape", "avail_features", "conclusion")}
SHAPES = ["ramp", "saw", "step", "burst", "cpu", "none"]


def frac(m):
    return round(m["early_recall"] * m["events"]) if m["events"] else 0


for labels, fn in [("old", lambda d, m: None), ("new", cut)]:
    dataset.safety_stop_time = fn
    rows, runs = dataset.load_runs(["pressure_score/results"], include_invalid=False, k=5.0, harm="abs", abs_us=1000.0)
    st = Study.from_rows(rows, a)
    used = runs[runs.used].copy()
    used["shape"] = used["run"].str.extract(r"_control_([a-z]+)_")[0]
    shape_of = dict(zip(used["run"], used["shape"]))
    swap_of = dict(zip(used["run"], used["swap_at_start_mib"]))

    for s in SHAPES:
        u = used[used["shape"] == s]
        tables["workload"].append({"labels": labels, "shape": s, "runs": len(u), "events": int(u["onsets"].sum())})

    def row(name, m):
        return {"labels": labels, "model": name, "flagged": frac(m), "events": m["events"],
                "early_recall": m["early_recall"], "false_alarm": m["false_alarm"], "auc": m["auc"]}

    for g in GROUPS:
        tables["single"].append(row(g, st.run([g])[2]))
    tables["single"].append(row("old score (original)", st.run(fixed="old_score_orig")[2]))

    s_av, t_av, m_av = st.run(["avail"])
    s_nest, t_nest, _ = nested_selection(st, list(GROUPS))
    fwd = forward(st, list(GROUPS), verbose=False)
    chosen = select(fwd)
    for name, m in [("avail only", m_av),
                    ("combined (nested validation)", ev.metrics(st.calm, st.events, s_nest, t_nest, **st.kw)),
                    ("all 11 signals (logistic)", st.run(list(GROUPS))[2]),
                    ("avail+swap_used+free+swapout (deck's full-data pick)", st.run(["avail", "swap_used", "free", "swapout"])[2]),
                    (f"full-data pick with these labels: {'+'.join(chosen)}", st.run(chosen)[2]),
                    ("all 11 signals (trees)", st.run(list(GROUPS), kind="tree")[2])]:
        tables["combined"].append(row(name, m))

    shape_calm = st.calm["run"].map(shape_of)
    for s in SHAPES:
        m = ev.metrics(st.calm, st.events, s_av, t_av, mask=(shape_calm == s).to_numpy(), **st.kw)
        tables["avail_by_shape"].append({**row(s, m), "model": f"avail, {s}"})

    for name, cols in [("current value", ["avail__now"]), ("1 s change", ["avail__d1"]),
                       ("3 s change", ["avail__d3"]), ("current + 1 s change", ["avail__now", "avail__d1"]),
                       ("current + 1 s + 3 s (avail only)", GROUPS["avail"])]:
        sc, th = ev.oof_scores(st.calm, cols=cols, y=st.y, fa=a.fa, far_s=a.far)
        tables["avail_features"].append(row(name, ev.metrics(st.calm, st.events, sc, th, **st.kw)))

    s_old, t_old, _ = st.run(fixed="old_score_orig")
    hit_av = ev.event_table(st.calm, st.events, s_av >= t_av, lead_s=a.lead)
    hit_old = ev.event_table(st.calm, st.events, s_old >= t_old, lead_s=a.lead)
    ev_tab = hit_av[["run", "t"]].assign(avail=hit_av["hit"].to_numpy(), old=hit_old["hit"].to_numpy())
    ev_tab["shape"] = ev_tab["run"].map(shape_of)
    ev_tab["swap_le_1g"] = ev_tab["run"].map(swap_of) <= 1024
    ev_tab.to_csv(os.path.join(out, f"events_{labels}.csv"), index=False)
    sb = ev_tab["shape"].isin(["step", "burst"])
    lo = ev_tab["swap_le_1g"]
    tables["conclusion"].append({
        "labels": labels,
        "step+burst events": int(sb.sum()), "step+burst avail hits": int(ev_tab.loc[sb, "avail"].sum()),
        "step+burst old hits": int(ev_tab.loc[sb, "old"].sum()),
        "swap<=1GiB events": int(lo.sum()), "swap<=1GiB avail hits": int(ev_tab.loc[lo, "avail"].sum()),
        "swap<=1GiB old hits": int(ev_tab.loc[lo, "old"].sum()),
        "net extra avail hits": int(ev_tab["avail"].sum() - ev_tab["old"].sum()),
        "net extra from swap>1GiB runs": int(ev_tab.loc[~lo, "avail"].sum() - ev_tab.loc[~lo, "old"].sum())})

for k, rows_ in tables.items():
    pd.DataFrame(rows_).to_csv(os.path.join(out, f"{k}.csv"), index=False)
json.dump({"name": os.path.basename(out), "what": "deck numbers under old (no cut) and new (c629a30) labels",
           "settings": vars(a) | {"harm": "abs", "abs_us": 1000.0}}, open(os.path.join(out, "meta.json"), "w"), indent=2)

pd.set_option("display.width", 200)
for k, rows_ in tables.items():
    df = pd.DataFrame(rows_)
    for c in ("early_recall", "false_alarm", "auc"):
        if c in df:
            df[c] = df[c].round(3)
    print(f"\n== {k}\n{df.to_string(index=False)}")
