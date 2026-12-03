"""Analysis of the 1a control runs (design section 5): which signals make up the pressure score.

    python -m benchmarks.pressure.analyze results/pressure [more run dirs ...] \\
        [--k 5] [--harm p99|abs|slowfrac] [--abs-us 1000] [--horizon 3] [--lead 2] [--fa 0.05] [--include-invalid]

Writes results/pressure/<UTC time>_1a_analysis/:

    meta.json            inputs, parameters, commit
    runs.csv             every run found: used or not and why, stale share, onsets, baseline p99
    single.csv           each signal alone (fitted on its features)
    compare.csv          old score (original and avail-fixed), select-then-fit scored with
                         nested validation (the honest estimate for the chosen formula), best
                         single signal, the full-data selection (optimistic), all signals,
                         gradient-boosted trees (interaction check)
    nested_selection.csv which signals each outer fold selected, and its held-out score
    A_forward.csv        forward selection, one signal at a time           fig_A_forward.png
    B_ablation.csv       all signals minus one                              fig_B_ablation.png
    C_corr.csv           Spearman correlation of the signals on calm rows   fig_C_corr.png
    D_stability.csv      B per condition (shape, data, victim)              fig_D_stability.png
    E_response.csv       label rate per value bin of each signal            fig_E_response.png
    formula.json         the selected formula, fitted on all calm rows
    control.csv          victim p99 by load (none, cpu, memory fill, memory hold)  fig_control.png
    timeline_<run>.csv   per run: pressure, signals, victim p99, events, and the warning scores
                         (nested select-then-fit; old score, avail fixed) with their thresholds
                         and alarms                                         fig_timeline_<run>.png
    decision.csv         every onset: its decision row and whether each score alarmed there

Every figure is drawn from the CSV next to it.  Model: logistic regression on standardised
features (rates log1p first).  Folds hold out a whole shape (or a whole run when fewer than two
shapes have onsets); thresholds are set on the training folds (evaluate.py).
"""

import argparse
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

from . import dataset
from . import evaluate as ev
from .features import GROUPS, HAND_VALUES

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import RESULTS
REPRESENTATIVE = {g: (cols[1] if len(cols) > 1 and cols[1].endswith("__ma1") else cols[0]) for g, cols in GROUPS.items()}
CONDITIONS = ("shape", "method", "victim_data", "victim_mib", "target_frac")


def _dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def _round(d: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


class Study:
    def __init__(self, calm: pd.DataFrame, events: pd.DataFrame, a):
        self.a = a
        self.y = f"y_{a.horizon:g}"
        self.calm = calm.reset_index(drop=True)
        self.events = events
        self.kw = dict(y=self.y, lead_s=a.lead, far_s=a.far)

    @classmethod
    def from_rows(cls, rows: pd.DataFrame, a):
        return cls(ev.calm_rows(rows), ev.onset_events(rows), a)

    def subset(self, mask) -> "Study":
        calm = self.calm[np.asarray(mask, bool)]
        return Study(calm, self.events[self.events["run"].isin(set(calm["run"]))], self.a)

    def run(self, groups=None, fixed=None, kind="logistic"):
        cols = ev.columns(groups) if groups else None
        score, thr = ev.oof_scores(self.calm, cols=cols, fixed=fixed, kind=kind, y=self.y, fa=self.a.fa, far_s=self.a.far)
        return score, thr, ev.metrics(self.calm, self.events, score, thr, **self.kw)

    @staticmethod
    def better(m1: dict, m2: dict) -> bool:
        """m1 better than m2: higher early recall, then higher AUC."""
        key = lambda m: (np.nan_to_num(m["early_recall"], nan=-1), np.nan_to_num(m["auc"], nan=-1))
        return key(m1) > key(m2)


def forward(study: Study, groups: list, max_steps: int = None, verbose: bool = True) -> pd.DataFrame:
    chosen, rows = [], []
    left = list(groups)
    while left and (max_steps is None or len(chosen) < max_steps):
        best = None
        for g in left:
            _, _, m = study.run(chosen + [g])
            if best is None or study.better(m, best[1]):
                best = (g, m)
        chosen.append(best[0])
        left.remove(best[0])
        rows.append({"step": len(chosen), "added": best[0], "signals": "+".join(chosen), **best[1]})
        if verbose:
            print(f"  A forward {len(chosen):2d}: +{best[0]:<11s} early recall {best[1]['early_recall']:.3f}  auc {best[1]['auc']:.3f}", flush=True)
    return pd.DataFrame(rows)


def select(fwd: pd.DataFrame, tolerance: float = 0.02, cap: int = 4) -> list:
    """Smallest prefix within `tolerance` of the best early recall, at most `cap` signals."""
    best = fwd["early_recall"].max()
    ok = fwd[(fwd["early_recall"] >= best - tolerance) & (fwd["step"] <= cap)]
    row = ok.iloc[0] if len(ok) else fwd[fwd["step"] <= cap].sort_values("early_recall").iloc[-1]
    return row["signals"].split("+")


def nested_selection(study: Study, groups: list, cap: int = 4):
    """Selection inside the validation loop (design 5.1).  For each outer fold the held-out
    shape (or run) takes no part in choosing the signals: forward selection and `select` run on
    the other folds with their own inner folds, the chosen signals are fitted there, and only
    then is the held-out part scored.  The resulting (score, threshold) estimate how well the
    *procedure* "select, then fit" does on data it has not seen; the full-data selection (A) is
    descriptive and its scores are optimistic."""
    calm = study.calm
    score = np.full(len(calm), np.nan)
    thr = np.full(len(calm), np.nan)
    picks = []
    for name, tr, te in ev.folds(calm):
        inner = study.subset(tr)
        if not len(inner.events) or inner.calm[study.y].nunique() < 2:
            picks.append({"held_out": name, "selected": "", "why": "no onsets to select on"})
            continue
        chosen = select(forward(inner, groups, max_steps=cap, verbose=False), cap=cap)
        cols = ev.columns(chosen)
        fit = tr & np.isfinite(calm[study.y].to_numpy())
        m = ev.make_model(cols).fit(calm.loc[fit, cols].to_numpy(float), calm.loc[fit, study.y].to_numpy())
        s_tr = m.predict_proba(calm.loc[tr, cols].to_numpy(float))[:, 1]
        far = ev.far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), study.a.far)
        score[te] = m.predict_proba(calm.loc[te, cols].to_numpy(float))[:, 1]
        thr[te] = ev.threshold(s_tr, far[tr], study.a.fa)
        held = ev.metrics(calm, study.events, score, thr, mask=te, **study.kw)
        picks.append({"held_out": name, "selected": "+".join(chosen), "why": "", **held})
        print(f"  nested: held out {name!s:<8s} selected {'+'.join(chosen):<40s} early recall {held['early_recall']:.3f}", flush=True)
    return score, thr, pd.DataFrame(picks)


def condition_masks(calm: pd.DataFrame):
    for c in CONDITIONS:
        for v in sorted(calm[c].dropna().unique(), key=str):
            yield c, v, (calm[c] == v).to_numpy()


def fit_formula(study: Study, groups: list) -> dict:
    """The selected logistic model as a self-contained recipe (evaluate.formula_score applies it),
    fitted on every labelled calm row, with a check that the recipe reproduces the model."""
    import sklearn
    cols = ev.columns(groups)
    calm = study.calm
    fit = np.isfinite(calm[study.y].to_numpy())
    m = ev.make_model(cols).fit(calm.loc[fit, cols].to_numpy(float), calm.loc[fit, study.y].to_numpy())
    imp, scaler, lr = (m.named_steps["simpleimputer"], m.named_steps["standardscaler"],
                       m.named_steps["logisticregression"])
    X = calm[cols].to_numpy(float)
    score = m.predict_proba(X)[:, 1]
    far = ev.far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), study.a.far)
    formula = {
        "signals": groups,
        "features": [{"name": c, "log1p": c in ev.RATE_FEATURES, "fill_if_missing": float(fill),
                      "mean": float(mu), "std": float(sd), "coef": float(w)}
                     for c, fill, mu, sd, w in zip(cols, imp.statistics_, scaler.mean_, scaler.scale_, lr.coef_[0])],
        "intercept": float(lr.intercept_[0]),
        "threshold": ev.threshold(score, far, study.a.fa),
        "recipe": ["x = feature value (features.py); if log1p: x = log1p(max(x, 0))",
                   "if x is missing: x = fill_if_missing (median of the training rows, after log1p)",
                   "z = (x - mean) / std",
                   "score = 1 / (1 + exp(-(intercept + sum(coef * z))))",
                   "alarm when score >= threshold"],
        "fitted_on": {"calm_rows": int(fit.sum()), "runs": int(calm["run"].nunique()),
                      "label": study.y, "class_weight": "balanced", "C": 1.0},
        "threshold_rule": f"lowest score at which <= {study.a.fa:.0%} of far negatives (no onset within "
                          f"{study.a.far:g} s, observed) alarm",
        "sklearn": sklearn.__version__,
    }
    formula["reproduction_max_abs_diff"] = float(np.max(np.abs(ev.formula_score(formula, calm) - score)))
    return formula


def response_curves(calm: pd.DataFrame, y: str, bins: int = 10) -> pd.DataFrame:
    out = []
    for g, col in REPRESENTATIVE.items():
        x, yy = calm[col].to_numpy(float), calm[y].to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(yy)
        if ok.sum() < bins:
            continue
        edges = np.unique(np.quantile(x[ok], np.linspace(0, 1, bins + 1)))
        if len(edges) < 2:
            continue
        idx = np.clip(np.searchsorted(edges, x[ok], side="right") - 1, 0, len(edges) - 2)
        for b in range(len(edges) - 1):
            sel = idx == b
            if sel.any():
                out.append({"signal": g, "feature": col, "bin": b, "lo": edges[b], "hi": edges[b + 1],
                            "x_median": float(np.median(x[ok][sel])), "rate": float(yy[ok][sel].mean()),
                            "n": int(sel.sum()), "hand_value": HAND_VALUES.get(col, (None, np.nan))[1],
                            "hand_label": HAND_VALUES.get(col, (None, None))[0]})
    return pd.DataFrame(out)


TIMELINE_COLS = ["t", "t_run", "pressure_mib", "decompress__ma1", "compress__ma1", "swapout__ma1",
                 "avail__now", "p99_1s", "slow", "onset", "calm"]


def write_timelines(out: str, rows: pd.DataFrame, scored: pd.DataFrame = None, lead_s: float = 2.0):
    """timeline_<run>.csv.  With `scored` (calm rows with score_*/thr_* columns) the warning scores,
    their thresholds and alarms are added (rows that are not calm have no score: nothing is
    predicted there), and decision.csv lists every onset's decision row and whether it alarmed."""
    tl = rows[TIMELINE_COLS + ["run"]].copy()
    decisions = []
    if scored is not None:
        tl = tl.merge(scored, on=["run", "t"], how="left")
        for name in [c[len("score_"):] for c in scored.columns if c.startswith("score_")]:
            tl[f"alarm_{name}"] = (tl[f"score_{name}"] >= tl[f"thr_{name}"]).astype(float).where(tl[f"score_{name}"].notna())
        for run, r in tl.groupby("run"):
            for te, te_run in zip(r.loc[r["onset"] == 1, "t"], r.loc[r["onset"] == 1, "t_run"]):
                d = r[(r["calm"] == 1) & (r["t"] <= te - lead_s) & (r["t"] >= te - lead_s - 0.5)]
                row = {"run": run, "onset_t_run": te_run}
                if len(d):
                    last = d.iloc[-1]
                    row["decision_t_run"] = last["t_run"]
                    for name in [c[len("score_"):] for c in scored.columns if c.startswith("score_")]:
                        row[f"alarm_{name}"] = last[f"alarm_{name}"]
                decisions.append(row)
    for run, r in tl.groupby("run"):
        r.drop(columns=["run", "t"]).to_csv(os.path.join(out, f"timeline_{run}.csv"), index=False)
    if decisions:
        pd.DataFrame(decisions).to_csv(os.path.join(out, "decision.csv"), index=False)


def control_table(rows: pd.DataFrame) -> pd.DataFrame:
    def load(r):
        if r["phase"] == "baseline":
            return "baseline"
        if r["phase"] != "pressure":
            return None
        if r["shape"] in ("none", "cpu"):
            return r["shape"]
        return "memory: filling" if r["filling"] == 1 else "memory: holding"
    df = rows[["run", "shape", "phase", "filling", "p99_1s"]].copy()
    df["load"] = df.apply(load, axis=1)
    return df.dropna(subset=["load", "p99_1s"])[["run", "shape", "load", "p99_1s"]]


# ------------------------------------------------------------------ figures (from the CSVs)

def figures(out: str, runs: pd.DataFrame, rows: pd.DataFrame, a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(out, name), dpi=130)
        plt.close(fig)

    p = lambda n: os.path.join(out, n)
    if os.path.exists(p("A_forward.csv")):
        f = pd.read_csv(p("A_forward.csv"))
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(f["step"], f["early_recall"], "o-", label="early recall")
        ax.plot(f["step"], f["auc"], "s--", label="AUC")
        for s, g, r in zip(f["step"], f["added"], f["early_recall"]):
            ax.annotate("+" + g, (s, r), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        ax.set(xlabel="signals in the model", ylabel="held-out score", ylim=(0, 1.05),
               title=f"A. forward selection (FA {a.fa:.0%}, lead >= {a.lead:g} s)")
        ax.legend()
        save(fig, "fig_A_forward.png")
    if os.path.exists(p("B_ablation.csv")):
        f = pd.read_csv(p("B_ablation.csv")).sort_values("drop_early_recall")
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(f["dropped"], f["drop_early_recall"])
        ax.set(xlabel="early recall lost when the signal is removed", title="B. all signals minus one")
        save(fig, "fig_B_ablation.png")
    if os.path.exists(p("C_corr.csv")):
        c = pd.read_csv(p("C_corr.csv"), index_col=0)
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        im = ax.imshow(c.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(c)), c.columns, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(c)), c.index, fontsize=8)
        fig.colorbar(im, ax=ax, label="Spearman")
        ax.set_title("C. correlation between signals (calm rows)")
        save(fig, "fig_C_corr.png")
    if os.path.exists(p("D_stability.csv")):
        d = pd.read_csv(p("D_stability.csv"))
        if len(d):
            d["condition"] = d["condition"] + "=" + d["value"].astype(str)
            piv = d.pivot_table(index="dropped", columns="condition", values="drop_early_recall")
            fig, ax = plt.subplots(figsize=(max(6, 0.6 * piv.shape[1] + 3), 0.4 * len(piv) + 2))
            im = ax.imshow(piv.to_numpy(), cmap="Reds", vmin=0)
            ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=60, ha="right", fontsize=8)
            ax.set_yticks(range(len(piv)), piv.index, fontsize=8)
            fig.colorbar(im, ax=ax, label="early recall lost")
            ax.set_title("D. is a signal key in every condition?")
            save(fig, "fig_D_stability.png")
    if os.path.exists(p("E_response.csv")):
        e = pd.read_csv(p("E_response.csv"))
        sigs = list(dict.fromkeys(e["signal"]))
        if sigs:
            ncol = 4
            nrow = int(np.ceil(len(sigs) / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow), squeeze=False)
            for ax, g in zip(axes.flat, sigs):
                s = e[e["signal"] == g]
                ax.plot(s["x_median"], s["rate"], "o-")
                hv = s["hand_value"].iloc[0]
                if np.isfinite(hv):
                    ax.axvline(hv, color="gray", ls="--", lw=1, label=f"hand: {s['hand_label'].iloc[0]}")
                    ax.legend(fontsize=7)
                ax.set_title(s["feature"].iloc[0], fontsize=9)
                ax.set_ylim(0, 1)
            for ax in list(axes.flat)[len(sigs):]:
                ax.axis("off")
            fig.suptitle(f"E. share of calm rows followed by an onset within {a.horizon:g} s, by signal value")
            save(fig, "fig_E_response.png")
    if os.path.exists(p("compare.csv")):
        c = pd.read_csv(p("compare.csv"))
        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(c))
        ax.bar(x - 0.2, c["early_recall"], 0.4, label="early recall")
        ax.bar(x + 0.2, c["false_alarm"], 0.4, label="false alarm (held out)")
        ax.axhline(a.fa, color="gray", ls=":", lw=1)
        ax.set_xticks(x, c["model"], rotation=30, ha="right", fontsize=8)
        ax.set(ylim=(0, 1.05), title="old score vs the selected formula")
        ax.legend()
        save(fig, "fig_compare.png")
    if os.path.exists(p("control.csv")):
        c = pd.read_csv(p("control.csv"))
        order = [x for x in ("baseline", "none", "cpu", "memory: filling", "memory: holding") if x in set(c["load"])]
        if order:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.boxplot([c.loc[c["load"] == o, "p99_1s"] for o in order], tick_labels=order, showfliers=False)
            ax.set_yscale("log")
            ax.set(ylabel="victim p99 over 1 s (µs)", title="is the slowdown caused by memory?")
            save(fig, "fig_control.png")
    for run in runs.loc[runs["used"], "run"].head(a.max_timelines):
        tl = pd.read_csv(p(f"timeline_{run}.csv"))
        base = float(runs.loc[runs["run"] == run, "base_p99_us"].iloc[0])
        scored = "score_selected" in tl
        fig, ax = plt.subplots(4 if scored else 3, 1, figsize=(9, 9 if scored else 7), sharex=True)
        ax[0].plot(tl["t_run"], tl["pressure_mib"], color="k")
        ax[0].set_ylabel("stress-ng MiB")
        for col in ("decompress__ma1", "compress__ma1", "swapout__ma1"):
            ax[1].plot(tl["t_run"], tl[col] + 1, label=col.split("__")[0])
        ax[1].set_yscale("log")
        ax[1].set_ylabel("pages/s (+1)")
        tw = ax[1].twinx()
        tw.plot(tl["t_run"], tl["avail__now"], color="gray", ls="--", label="avail")
        tw.set_ylabel("avail")
        ax[1].legend(fontsize=7, loc="upper left")
        ax[2].plot(tl["t_run"], tl["p99_1s"], color="tab:red")
        ax[2].axhline(a.k * base, color="tab:red", ls=":", lw=1)
        ax[2].set_yscale("log")
        ax[2].set_ylabel("victim p99 1 s (µs)")
        if scored:
            for name, color in (("selected", "tab:blue"), ("old", "tab:gray")):
                ax[3].plot(tl["t_run"], tl[f"score_{name}"], color=color, lw=1,
                           label="select then fit (nested)" if name == "selected" else "old score (avail fixed)")
                ax[3].step(tl["t_run"], tl[f"thr_{name}"], color=color, ls=":", lw=1, where="post")
            for t0, al in zip(tl["t_run"], tl["alarm_selected"]):
                if al == 1:
                    ax[3].axvspan(t0 - 0.125, t0 + 0.125, color="tab:blue", alpha=0.12, lw=0)
            if os.path.exists(p("decision.csv")):
                dec = pd.read_csv(p("decision.csv"))
                for _, d in dec[(dec["run"] == run) & dec["decision_t_run"].notna()].iterrows():
                    hit = d.get("alarm_selected") == 1
                    ax[3].plot(d["decision_t_run"], 1.02, marker="v", color="tab:green" if hit else "k", clip_on=False)
            ax[3].set(ylabel="warning score", ylim=(0, 1.05))
            ax[3].legend(fontsize=7, loc="upper left")
        for t0, sl in zip(tl["t_run"], tl["slow"]):
            if sl == 1:
                for x in ax:
                    x.axvspan(t0 - 0.125, t0 + 0.125, color="tab:red", alpha=0.08, lw=0)
        for t0 in tl.loc[tl["onset"] == 1, "t_run"]:
            for x in ax:
                x.axvline(t0, color="tab:red", lw=1)
        ax[-1].set_xlabel("seconds since the baseline started   (red line: onset; triangle: decision point, green = alarmed in time)")
        ax[0].set_title(run, fontsize=8)
        save(fig, f"fig_timeline_{run}.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--k", type=float, default=5.0, help="slow: p99 over 1 s > k x baseline")
    ap.add_argument("--harm", choices=["p99", "abs", "slowfrac"], default="p99",
                    help="p99: p99 over 1 s > k x baseline; abs: p99 over 1 s > --abs-us; slowfrac: share of touches > 100 us")
    ap.add_argument("--abs-us", type=float, default=1000.0)
    ap.add_argument("--horizon", type=float, default=3.0, choices=[1.0, 3.0, 5.0, 10.0])
    ap.add_argument("--lead", type=float, default=2.0, help="warning must hold this long before the onset")
    ap.add_argument("--fa", type=float, default=0.05)
    ap.add_argument("--far", type=float, default=10.0, help="far negative: no onset within this many s")
    ap.add_argument("--include-invalid", action="store_true")
    ap.add_argument("--max-timelines", type=int, default=12)
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "pressure"))
    a = ap.parse_args()

    rows, runs = dataset.load_runs(a.paths, include_invalid=a.include_invalid, k=a.k, harm=a.harm,
                                    abs_us=a.abs_us)
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1a_analysis")
    os.makedirs(out)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    meta = {"name": os.path.basename(out), "params": vars(a), "commit": commit,
            "runs_found": len(runs), "runs_used": int(runs["used"].sum()) if len(runs) else 0}
    runs.to_csv(os.path.join(out, "runs.csv"), index=False)
    print(f"runs: {meta['runs_used']} used of {meta['runs_found']} found -> {out}")
    if rows.empty:
        meta["result"] = "no usable runs"
        _dump(meta, os.path.join(out, "meta.json"))
        return

    write_timelines(out, rows)
    control_table(rows).to_csv(os.path.join(out, "control.csv"), index=False)

    study = Study.from_rows(rows, a)
    n_events = len(study.events)
    meta.update(calm_rows=len(study.calm), onsets=n_events, label=study.y)
    print(f"calm rows {len(study.calm)}, onsets {n_events}")
    if n_events == 0 or study.calm[study.y].nunique() < 2:
        meta["result"] = "no onsets: nothing to predict (only timelines and control written)"
        _dump(meta, os.path.join(out, "meta.json"))
        figures(out, runs, rows, a)
        print(meta["result"])
        return

    groups = list(GROUPS)
    single = []
    for g in groups:
        _, _, m = study.run([g])
        single.append({"signal": g, **m})
    single = pd.DataFrame(single).sort_values(["early_recall", "auc"], ascending=False)
    single.to_csv(os.path.join(out, "single.csv"), index=False)

    fwd = forward(study, groups)
    fwd.to_csv(os.path.join(out, "A_forward.csv"), index=False)
    chosen = select(fwd)

    s_full, t_full, m_full = study.run(groups)
    abl, stab, scores = [], [], {}
    for g in groups:
        s, t, m = study.run([x for x in groups if x != g])
        scores[g] = (s, t)
        abl.append({"dropped": g, **m, "drop_early_recall": m_full["early_recall"] - m["early_recall"],
                    "drop_auc": m_full["auc"] - m["auc"]})
    pd.DataFrame(abl).to_csv(os.path.join(out, "B_ablation.csv"), index=False)
    for c, v, mask in condition_masks(study.calm):
        full = ev.metrics(study.calm, study.events, s_full, t_full, mask=mask, **study.kw)
        for g, (s, t) in scores.items():
            m = ev.metrics(study.calm, study.events, s, t, mask=mask, **study.kw)
            stab.append({"condition": c, "value": v, "dropped": g, "events": m["events"],
                         "drop_early_recall": full["early_recall"] - m["early_recall"]})
    pd.DataFrame(stab).to_csv(os.path.join(out, "D_stability.csv"), index=False)

    reps = [REPRESENTATIVE[g] for g in groups]
    corr = study.calm[reps].rank().corr()
    corr.index = corr.columns = groups
    corr.to_csv(os.path.join(out, "C_corr.csv"))
    response_curves(study.calm, study.y).to_csv(os.path.join(out, "E_response.csv"), index=False)

    cmp_rows = []
    for name, kw in [("old score (original)", {"fixed": "old_score_orig"}),
                     ("old score (avail fixed)", {"fixed": "old_score_fixed"}),
                     (f"best single: {single.iloc[0]['signal']}", {"groups": [single.iloc[0]["signal"]]}),
                     (f"selected on all data: {'+'.join(chosen)} (optimistic)", {"groups": chosen}),
                     ("all signals", {"groups": groups}),
                     ("all signals, trees", {"groups": groups, "kind": "tree"})]:
        _, _, m = study.run(**kw)
        cmp_rows.append({"model": name, **m})
    s_nest, t_nest, picks = nested_selection(study, groups)
    picks.to_csv(os.path.join(out, "nested_selection.csv"), index=False)
    cmp_rows.insert(2, {"model": "select then fit (nested)",
                        **ev.metrics(study.calm, study.events, s_nest, t_nest, **study.kw)})
    pd.DataFrame(cmp_rows).to_csv(os.path.join(out, "compare.csv"), index=False)
    s_old, t_old, _ = study.run(fixed="old_score_fixed")
    scored = pd.DataFrame({"run": study.calm["run"], "t": study.calm["t"], "score_selected": s_nest,
                           "thr_selected": t_nest, "score_old": s_old, "thr_old": t_old})
    write_timelines(out, rows, scored, lead_s=a.lead)
    formula = fit_formula(study, chosen)
    _dump(formula, os.path.join(out, "formula.json"))

    meta["selected"] = chosen
    meta["compare"] = [_round(r) for r in cmp_rows]
    _dump(meta, os.path.join(out, "meta.json"))
    figures(out, runs, rows, a)
    print("\nselected signals:", " + ".join(chosen))
    print(pd.DataFrame(cmp_rows)[["model", "early_recall", "false_alarm", "auc", "median_lead_s", "events"]]
          .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
