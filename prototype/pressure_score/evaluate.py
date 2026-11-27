"""Scoring for experiment 1a (design 5.1).

Only calm rows (the victim is fine now) are predicted.  For a score and a threshold:

    false alarm rate   share of far-negative calm rows (no onset within `far_s`, and those `far_s`
                       seconds observed) at or above it
    early recall       share of onsets whose decision row -- the last calm row at or before
                       onset - `lead_s`, at most `gap_s` before it -- is at or above it: at the last
                       moment a release could still finish in time, the score said "release".
                       No calm row in that half second counts as a miss.
    lead               for detected onsets, onset minus the start of the unbroken alarm run that
                       contains the decision row.  The run breaks where two calm rows are more than
                       `gap_s` apart (the victim was not calm in between), so an earlier, separate
                       alarm is not counted as part of this warning; it is capped at `window_s`.

"Any alarm in the 30 s before the onset" would not do: at a 5% false-alarm rate pure noise has
about a hundred chances in that window and "detects" nearly every onset (it did, 7 of 8, in the
synthetic test).
    AUC                calm rows, label y_<T>

The threshold is set on the training rows so that `fa` of their far negatives alarm, then applied
to the test rows.  Folds hold out whole runs: by shape when the data has at least two shapes
with onsets (leave one shape out), otherwise run by run.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import GROUPS, RATE_FEATURES


def calm_rows(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["calm"] == 1].sort_values(["run", "t"]).reset_index(drop=True)


def columns(groups) -> list:
    return [c for g in groups for c in GROUPS[g]]


def _prep(cols):
    """log1p for rate features (heavy tailed, never negative), identity otherwise."""
    rate_idx = [i for i, c in enumerate(cols) if c in RATE_FEATURES]

    def f(X):
        X = np.array(X, dtype=float, copy=True)
        if rate_idx:
            X[:, rate_idx] = np.log1p(np.clip(X[:, rate_idx], 0, None))
        return X
    return FunctionTransformer(f)


def make_model(cols, kind: str = "logistic"):
    if kind == "logistic":
        return make_pipeline(_prep(cols), SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"))
    if kind == "tree":
        return make_pipeline(_prep(cols), HistGradientBoostingClassifier(max_depth=3, max_iter=200,
                                                                          class_weight="balanced"))
    raise ValueError(kind)


def formula_score(formula: dict, df: pd.DataFrame) -> np.ndarray:
    """Apply an exported formula (analyze.fit_formula) with numpy only, step by step as its
    "recipe" says: log1p, fill missing, standardise, logistic."""
    z = np.zeros(len(df))
    for f in formula["features"]:
        x = df[f["name"]].to_numpy(float)
        if f["log1p"]:
            x = np.log1p(np.clip(x, 0, None))
        x = np.where(np.isfinite(x), x, f["fill_if_missing"])
        z += f["coef"] * (x - f["mean"]) / f["std"]
    return 1.0 / (1.0 + np.exp(-(formula["intercept"] + z)))


def folds(df: pd.DataFrame) -> list:
    """[(name, train mask, test mask)] over calm rows.  (Onset rows themselves are never calm, so
    a shape "has onsets" when some of its calm rows have a finite time to the next onset.)"""
    with_onsets = df.loc[np.isfinite(df["to_onset"]), "shape"].unique()
    key = "shape" if len(with_onsets) >= 2 else "run"
    return [(g, (df[key] != g).to_numpy(), (df[key] == g).to_numpy()) for g in sorted(df[key].unique())]


def far_negative(to_onset: np.ndarray, observed_s: np.ndarray, far_s: float) -> np.ndarray:
    """Calm rows with no onset within far_s, where those far_s seconds were actually observed."""
    return (to_onset > far_s) & (observed_s >= far_s)


def threshold(score: np.ndarray, far: np.ndarray, fa: float) -> float:
    """Lowest threshold at which at most `fa` of the far negatives alarm (score >= threshold).

    Any threshold in (v_k, v_k+1] between two observed negative scores alarms on the same
    training rows, so the lowest one that keeps the false-alarm budget sits just above the largest
    value whose "at or above" count exceeds the budget -- not at the next observed value, which
    would miss test scores in between.  Counts, not quantiles: scores with few distinct values
    (the old score) put whole groups of ties at a quantile, and every tie alarms (the false-alarm
    rate came out at 32% instead of 5%)."""
    neg = np.sort(score[far & np.isfinite(score)])
    if not len(neg):
        return np.inf
    values = np.unique(neg)
    n_at_or_above = len(neg) - np.searchsorted(neg, values, side="left")
    over = values[n_at_or_above > fa * len(neg) + 1e-9]          # these would alarm too often
    if not len(over):
        return float(values.min())                               # even the lowest score is allowed
    return float(np.nextafter(over.max(), np.inf))


def oof_scores(calm: pd.DataFrame, *, cols=None, fixed=None, kind="logistic", y="y_3", fa=0.05,
               far_s=10.0) -> tuple:
    """Out-of-fold (score, threshold) for every calm row.  Either fit a model on `cols`, or use
    the existing column `fixed` (e.g. an old score) and only set the threshold per fold."""
    score = np.full(len(calm), np.nan)
    thr = np.full(len(calm), np.nan)
    far = far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), far_s)
    for _, tr, te in folds(calm):
        if fixed is not None:
            s_tr = calm.loc[tr, fixed].to_numpy(float)
            score[te] = calm.loc[te, fixed].to_numpy(float)
        else:
            fit = tr & np.isfinite(calm[y].to_numpy())  # rows whose future was not observed: no label
            ytr = calm.loc[fit, y].to_numpy()
            if len(np.unique(ytr)) < 2:
                continue                              # no positive (or no negative) to learn from
            m = make_model(cols, kind).fit(calm.loc[fit, cols].to_numpy(float), ytr)
            s_tr = m.predict_proba(calm.loc[tr, cols].to_numpy(float))[:, 1]
            score[te] = m.predict_proba(calm.loc[te, cols].to_numpy(float))[:, 1]
        thr[te] = threshold(s_tr, far[tr], fa)
    return score, thr


def onset_events(df: pd.DataFrame) -> pd.DataFrame:
    """One row per onset: run, t, and the run's settings (from the full table, not only calm rows)."""
    keep = [c for c in ("run", "t", "shape", "method", "target_frac", "victim_mib", "victim_data") if c in df]
    return df.loc[df["onset"] == 1, keep].reset_index(drop=True)


def metrics(calm: pd.DataFrame, events: pd.DataFrame, score, thr, *, y="y_3", lead_s=2.0,
            window_s=30.0, far_s=10.0, gap_s=0.5, mask=None) -> dict:
    """mask: restrict to a subset of calm rows (and the events of the same runs/settings)."""
    score, thr = np.asarray(score, float), np.asarray(thr, float)
    sel = np.ones(len(calm), bool) if mask is None else np.asarray(mask, bool)
    alarm = (score >= thr) & np.isfinite(score)
    far = sel & far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), far_s) & np.isfinite(score)
    out = {"false_alarm": float(alarm[far].mean()) if far.any() else np.nan}
    yv = calm[y].to_numpy()
    ok = sel & np.isfinite(score) & np.isfinite(yv)
    out["auc"] = float(roc_auc_score(yv[ok], score[ok])) if ok.any() and len(np.unique(yv[ok])) == 2 else np.nan
    runs = set(calm.loc[sel, "run"])
    ev = events[events["run"].isin(runs)]
    detected, leads = 0, []
    t_all, run_all = calm["t"].to_numpy(), calm["run"].to_numpy()
    for run, te in zip(ev["run"], ev["t"]):
        # decision row: the last calm row at or before te - lead_s, and no more than gap_s before it
        idx = np.flatnonzero(sel & (run_all == run) & (t_all <= te - lead_s) & (t_all >= te - lead_s - gap_s))
        if not len(idx):
            continue                                  # no calm row at the decision time: missed
        j = idx[-1]                                   # calm rows are sorted by run, t
        if alarm[j]:
            detected += 1
            k = j                                     # walk back while the alarm is unbroken
            while (k - 1 >= 0 and run_all[k - 1] == run and alarm[k - 1]
                   and t_all[k] - t_all[k - 1] <= gap_s and te - t_all[k - 1] <= window_s):
                k -= 1
            leads.append(te - t_all[k])
    out.update(events=len(ev), early_recall=detected / len(ev) if len(ev) else np.nan,
               median_lead_s=float(np.median(leads)) if leads else np.nan)
    return out
