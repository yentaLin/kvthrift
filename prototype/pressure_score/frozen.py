"""Apply the frozen 1a candidates (frozen/candidates.json, written by freeze.py) to rows from
dataset.load_runs.  Nothing here fits anything: every number comes from the file.

Candidate kinds:
    logistic   a formula from analyze.fit_formula: log1p, fill, standardise, logistic
    fixed      sign * <column>, alarm when >= threshold; with persist_s the value must have
               stayed at or above the threshold over the last persist_s seconds of the run
               (the old score's PressureMonitor: 2 polls 1 s apart)
    random     every calm row alarms with probability `rate`, independently (seeded)
    zmean      equal weights: the mean over `features` of sign * (x - mean) / std, missing
               features skipped; alarm when >= threshold.  Signs are fixed by hand, not fitted
"""

import json
import os

import numpy as np
import pandas as pd

from . import evaluate as ev

HERE = os.path.dirname(os.path.abspath(__file__))
FROZEN = os.path.join(HERE, "frozen", "candidates.json")


def load(path: str = FROZEN) -> dict:
    with open(path) as f:
        return json.load(f)


def _trailing_min(calm: pd.DataFrame, x: np.ndarray, window_s: float) -> np.ndarray:
    out = np.empty(len(x))
    for _, idx in calm.groupby("run", sort=False).indices.items():
        idx = np.sort(idx)
        s = pd.Series(x[idx], index=pd.to_datetime(calm["t"].to_numpy()[idx], unit="s"))
        out[idx] = s.rolling(f"{int(round(window_s * 1000))}ms", min_periods=1).min().to_numpy()
    return out


def zmean_score(features: list, calm: pd.DataFrame) -> np.ndarray:
    """Mean of sign * (x - mean) / std over `features`; NaN only where every feature is missing."""
    z = np.column_stack([f["sign"] * (calm[f["name"]].to_numpy(float) - f["mean"]) / f["std"] for f in features])
    n = np.isfinite(z).sum(axis=1)
    return np.where(n > 0, np.nansum(z, axis=1) / np.maximum(n, 1), np.nan)


def score(cand: dict, calm: pd.DataFrame) -> tuple:
    """(score per calm row, alarm per calm row).  calm must be sorted by run, t."""
    kind = cand["kind"]
    if kind == "logistic":
        s = ev.formula_score(cand["formula"], calm)
        return s, (s >= cand["formula"]["threshold"]) & np.isfinite(s)
    if kind == "fixed":
        s = cand.get("sign", 1.0) * calm[cand["column"]].to_numpy(float)
        held = _trailing_min(calm, s, cand["persist_s"]) if cand.get("persist_s") else s
        return s, (held >= cand["threshold"]) & np.isfinite(held)
    if kind == "zmean":
        s = zmean_score(cand["features"], calm)
        return s, (s >= cand["threshold"]) & np.isfinite(s)
    if kind == "random":
        rng = np.random.default_rng(cand["seed"])
        s = rng.random(len(calm))
        return s, s < cand["rate"]
    raise ValueError(f"unknown candidate kind {kind!r}")
