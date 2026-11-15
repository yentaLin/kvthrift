"""Is the return probability calibrated?  No model needed.

Fit the survival model on half of the WildChat conversations.  On the other half, for every
turn and every probe age a, given that the conversation is still silent after a seconds,
compare the predicted p_return(a) with what happened (returned within the horizon or not).
Also scores the built-in prior, to show what fitting buys.
"""

import numpy as np

from mzmac.thrift import SurvivalModel

from .common import fitted_survival, wildchat_gaps, write_csv

H = 1800.0
AGES = [5, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 14400]


def main():
    g = wildchat_gaps()
    fit, ev = g["fit"], g["eval"]
    print(f"fit: {len(fit['gaps'])} gaps, {fit['n_ended']} conversations; eval: {len(ev['gaps'])} gaps, {ev['n_ended']} conversations")
    q = np.quantile(fit["gaps"], [0.25, 0.5, 0.75, 0.9, 0.99])
    print("gap quantiles (s) 25/50/75/90/99%:", [round(float(x), 1) for x in q],
          " fraction of turns that are the last:", round(fit["n_ended"] / (fit["n_ended"] + len(fit["gaps"])), 3))
    models = {"fitted": fitted_survival(fit, H), "prior": SurvivalModel(horizon_s=H)}
    gaps = np.array(ev["gaps"])
    rows, curve = [], []
    for a in AGES:
        alive = gaps[gaps > a]                       # continuing conversations still silent at age a
        n = len(alive) + ev["n_ended"]               # plus every conversation that had already ended
        actual = float((alive <= a + H).sum()) / n
        for name, m in models.items():
            rows.append({"model": name, "age_s": a, "predicted": m.p_return(a), "actual": actual, "n": n})
    for name, m in models.items():
        r = [x for x in rows if x["model"] == name]
        err = np.average([abs(x["predicted"] - x["actual"]) for x in r], weights=[x["n"] for x in r])
        print(f"{name:7s} weighted |predicted - actual| = {err:.3f}")
    write_csv("exp3_calibration.csv", rows)
    for x in sorted(set(np.round(np.logspace(0, 4.5, 60)))):
        curve.append({"x_s": float(x), "S": models["fitted"].S(float(x)), "p_return": models["fitted"].p_return(float(x))})
    write_csv("exp3_survival_curve.csv", curve)


if __name__ == "__main__":
    main()
