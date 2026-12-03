"""Confirmation analysis for 1a: apply the frozen candidates to new runs.

    python -m benchmarks.pressure.confirm [results/pressure/confirm]
    python -m benchmarks.pressure.confirm results/pressure/real --primary llm     real-workload runs

Reads benchmarks/pressure/frozen/candidates.json and fits nothing: labels, decision points, false-alarm
definitions, thresholds and hypotheses all come from that file.  Runs count when complete and
started with <= 1 GiB of swap in use.  Writes results/<UTC>_1a_confirm/:

    meta.json         candidates sha, rules, runs used, verdicts
    runs.csv          every run found, eligible or not and why
    events.csv        one row per event: hit by each candidate, warnable, cluster, first run after boot
    summary.csv       per candidate x population: recall, recall of warnable events, false alarms
                      (share of far-negative rows; false episodes per hour), lead, AUC
    tests.csv         the pre-registered comparisons: difference, 95% cluster-bootstrap interval,
                      exact McNemar counts and p, verdict
    lead_curve.csv    recall at decision leads 1, 2, 3, 5 s with the frozen thresholds
    calibration.csv   observed y_3 rate per score decile (axis: score, not probability: the
                      models were fitted with balanced class weights)
    fig_events.png  fig_false_alarm.png  fig_lead.png  fig_calibration.png
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from . import dataset
from . import evaluate as ev
from . import frozen

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import RESULTS
MAX_START_SWAP_MIB = 1024.0


def load(paths, rules):
    rows, info = dataset.load_runs(paths, include_invalid=True, harm=rules["harm"], abs_us=rules["abs_us"])
    if info.empty:
        raise SystemExit("no runs found")
    swap = pd.to_numeric(info.get("swap_at_start_mib"), errors="coerce")
    info["eligible"] = info["used"] & (swap <= MAX_START_SWAP_MIB)
    info["why_not"] = np.where(info["eligible"], "",
                               np.where(~info["used"], info["why"], "swap at start > 1 GiB"))
    order = info.sort_values("run").groupby(info["boot"].fillna(info["run"]), sort=False).cumcount()
    info["first_in_boot"] = order.reindex(info.index) == 0
    info["cluster"] = [f"block{int(b)}" if pd.notna(b) else r for b, r in zip(info.get("block", np.nan), info["run"])]
    keep = set(info.loc[info["eligible"], "run"])
    rows = rows[rows["run"].isin(keep)].reset_index(drop=True)
    return rows, info


def score_all(cands, calm):
    return {name: frozen.score(c, calm) for name, c in cands.items()}


def events_frame(rows, calm, scores, info, rules, lead_s=None):
    lead_s = rules["lead_s"] if lead_s is None else lead_s
    events = ev.onset_events(rows)
    t_press = rows[rows["phase"] == "pressure"].groupby("run")["t"].min()
    out = events.copy()
    for name, (_, alarm) in scores.items():
        tab = ev.event_table(calm, events, alarm, lead_s=lead_s, gap_s=rules["gap_s"], window_s=rules["lead_window_s"])
        out[name] = tab["hit"].to_numpy()
        out[f"{name}__lead"] = tab["lead_s"].to_numpy()
    out["warnable"] = (out["t"] - lead_s) >= out["run"].map(t_press).to_numpy()
    meta = info.set_index("run")
    for col in ("cluster", "first_in_boot", "swap_at_start_mib", "block"):
        out[col] = out["run"].map(meta[col]) if col in meta else np.nan
    return out


class Boot:
    """Cluster bootstrap over the clusters of the calm rows (and the events in them)."""

    def __init__(self, clusters_rows, clusters_events, reps, seed):
        self.ids = np.array(sorted(set(clusters_rows) | set(clusters_events)))
        self.r = pd.Index(self.ids).get_indexer(clusters_rows)
        self.e = pd.Index(self.ids).get_indexer(clusters_events)
        k = len(self.ids)
        rng = np.random.default_rng(seed)
        self.w = np.stack([np.bincount(rng.integers(0, k, k), minlength=k) for _ in range(reps)]) if k else np.zeros((0, 0))

    def _ratio(self, num_idx, num, den):
        k = len(self.ids)
        n = np.bincount(num_idx, weights=num, minlength=k)
        d = np.bincount(num_idx, weights=den, minlength=k)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (self.w @ n) / (self.w @ d)

    def recall(self, hit, mask):
        return self._ratio(self.e[mask], hit[mask].astype(float), np.ones(mask.sum()))

    def fa(self, alarm, far):
        return self._ratio(self.r[far], alarm[far].astype(float), np.ones(far.sum()))


def ci(x, level=0.95):
    x = x[np.isfinite(x)]
    if not len(x):
        return np.nan, np.nan
    a = (1 - level) / 2
    return float(np.quantile(x, a)), float(np.quantile(x, 1 - a))


def mcnemar(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else np.nan
    return n10, n01, p


def summary(calm, ev_tab, scores, rules, populations, cands):
    far_all = ev.far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), rules["far_s"])
    y = calm[rules["label"]].to_numpy()
    dt = float(np.median(np.diff(calm["t"].to_numpy()))) if len(calm) > 1 else 0.25
    out = []
    for pop, shapes in populations.items():
        rmask = calm["shape"].isin(shapes).to_numpy()
        emask = ev_tab["shape"].isin(shapes).to_numpy()
        hours = rmask.sum() * dt / 3600
        for name, (s, alarm) in scores.items():
            far = far_all & rmask
            ep = ev.alarm_episodes(calm[rmask], alarm[rmask], gap_s=rules["gap_s"], far_s=rules["far_s"])
            ok = rmask & np.isfinite(y) & np.isfinite(s)
            hit = ev_tab.loc[emask, name].to_numpy(bool)
            warn = ev_tab.loc[emask, "warnable"].to_numpy(bool)
            out.append({
                "population": pop, "candidate": name, "role": cands[name]["role"],
                "events": int(emask.sum()), "warnable": int(warn.sum()),
                "recall": hit.mean() if len(hit) else np.nan,
                "recall_of_warnable": hit[warn].mean() if warn.any() else np.nan,
                "false_alarm_rows": alarm[far].mean() if far.any() else np.nan,
                "false_episodes_per_hour": (ep["kind"] == "false").sum() / hours if hours else np.nan,
                "median_lead_s": float(np.nanmedian(ev_tab.loc[emask, f"{name}__lead"])) if hit.any() else np.nan,
                "auc": roc_auc_score(y[ok], s[ok]) if ok.any() and len(np.unique(y[ok])) == 2 else np.nan,
                "calm_hours": hours})
    return pd.DataFrame(out)


def comparisons(calm, ev_tab, scores, rules, mask_events, mask_rows, label):
    """The pre-registered differences on one subset of events and rows."""
    b = rules["bootstrap"]
    boot = Boot(calm["cluster"].to_numpy(), ev_tab["cluster"].to_numpy(), b["reps"], b["seed"])
    far = mask_rows & ev.far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), rules["far_s"])
    hits = {n: ev_tab[n].to_numpy(bool) for n in scores}
    pairs = [("H1a", "S1", "B_level"), ("H1b", "S1", "B_avail"), ("H1b (one level)", "S1", "B_avail_thr"),
             ("H1b (untuned)", "S1", "B_avail10"), ("H5", "S2", "S1"), ("H5", "S3", "S1"),
             ("H5", "S4", "S1"), ("H5", "S5", "S1"), ("reference", "S1", "R_old_cal"), ("reference", "S1", "R_old_op")]
    out = []
    for h, a, c in pairs:
        if a not in hits or c not in hits:
            continue
        m = mask_events
        d = boot.recall(hits[a], m) - boot.recall(hits[c], m)
        lo, hi = ci(d, b["ci"])
        n10, n01, p = mcnemar(hits[a][m], hits[c][m])
        out.append({"subset": label, "hypothesis": h, "a": a, "b": c, "events": int(m.sum()),
                    "recall_a": hits[a][m].mean() if m.any() else np.nan,
                    "recall_b": hits[c][m].mean() if m.any() else np.nan,
                    "diff": (hits[a][m].mean() - hits[c][m].mean()) if m.any() else np.nan,
                    "ci_low": lo, "ci_high": hi, "only_a": n10, "only_b": n01, "mcnemar_p": p})
    # S1 against random alarms at S1's own false-alarm rate: expected recall = that rate
    alarm = scores["S1"][1]
    d = boot.recall(hits["S1"], mask_events) - boot.fa(alarm, far)
    lo, hi = ci(d, b["ci"])
    fa = alarm[far].mean() if far.any() else np.nan
    out.append({"subset": label, "hypothesis": "H1a", "a": "S1", "b": "random at S1's FA",
                "events": int(mask_events.sum()), "recall_a": hits["S1"][mask_events].mean() if mask_events.any() else np.nan,
                "recall_b": fa, "diff": (hits["S1"][mask_events].mean() - fa) if mask_events.any() else np.nan,
                "ci_low": lo, "ci_high": hi})
    lo, hi = ci(boot.fa(alarm, far), b["ci"])
    out.append({"subset": label, "hypothesis": "H2", "a": "S1", "b": "false-alarm rows",
                "recall_a": fa, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(out)


def verdicts(tests: pd.DataFrame) -> dict:
    t = tests[tests["subset"] == "primary"].set_index(["hypothesis", "a", "b"])

    def row(h, b, a="S1"):
        return t.loc[(h, a, b)] if (h, a, b) in t.index else None

    def interval(r):
        return None if r is None else (r["ci_low"], r["ci_high"])

    out = {}
    lv, rd = row("H1a", "B_level"), row("H1a", "random at S1's FA")
    if lv is None or rd is None or not np.isfinite(lv["ci_low"]):
        out["H1a"] = "no data"
    elif lv["ci_low"] > 0 and rd["ci_low"] > 0:
        out["H1a"] = "supported"
    elif (lv["ci_low"] <= 0 <= lv["ci_high"] and lv["ci_high"] - lv["ci_low"] > 0.4):
        out["H1a"] = "not enough data"
    else:
        out["H1a"] = "not supported"
    r = row("H1b", "B_avail")
    if r is None or not np.isfinite(r["ci_low"]):
        out["H1b"] = "no data"
    elif r["ci_low"] > 0:
        out["H1b"] = "S1 adds to avail alone"
    elif r["ci_high"] < 0:
        out["H1b"] = "avail alone is better"
    else:
        out["H1b"] = "not enough data" if r["ci_high"] - r["ci_low"] > 0.4 else "no evidence S1 adds to avail alone"
    h2 = row("H2", "false-alarm rows")
    out["H2"] = "no data" if h2 is None or not np.isfinite(h2["recall_a"]) else \
        ("holds" if h2["recall_a"] <= 0.075 else "does not hold")
    return out


def lead_curve(rows, calm, scores, info, rules, populations):
    out = []
    for lead in rules["lead_curve_s"]:
        tab = events_frame(rows, calm, scores, info, rules, lead_s=lead)
        for pop, shapes in populations.items():
            m = tab["shape"].isin(shapes)
            for name in scores:
                out.append({"lead_s": lead, "population": pop, "candidate": name, "events": int(m.sum()),
                            "recall": tab.loc[m, name].mean() if m.any() else np.nan})
    return pd.DataFrame(out)


def calibration(calm, scores, rules, names=("S1", "S2", "S3", "S4", "S5", "B_avail"), bins=10):
    y = calm[rules["label"]].to_numpy()
    out = []
    for name in names:
        if name not in scores:
            continue
        s = scores[name][0]
        ok = np.isfinite(s) & np.isfinite(y)
        if ok.sum() < bins:
            continue
        edges = np.unique(np.quantile(s[ok], np.linspace(0, 1, bins + 1)))
        b = np.clip(np.searchsorted(edges, s[ok], side="right") - 1, 0, len(edges) - 2)
        for k in range(len(edges) - 1):
            m = b == k
            if m.any():
                out.append({"candidate": name, "bin": k, "score_mean": s[ok][m].mean(), "rows": int(m.sum()),
                            "observed_rate": y[ok][m].mean()})
    return pd.DataFrame(out)


def figures(out, ev_tab, summ, curve, cal, cands, rules):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(cands)

    prim = ev_tab[ev_tab["shape"].isin(rules["primary_shapes"])].sort_values(["shape", "run", "t"])
    if len(prim):
        fig, ax = plt.subplots(figsize=(1.2 + 0.25 * len(prim), 0.45 * len(names) + 1.5))
        m = prim[names].to_numpy(float).T
        ax.imshow(m, aspect="auto", cmap="Greens", vmin=0, vmax=1)
        ax.set_yticks(range(len(names)), names)
        ax.set_xticks(range(len(prim)), [f"{s[0]}{'' if w else '*'}" for s, w in zip(prim["shape"], prim["warnable"])], fontsize=7)
        ax.set_title("primary events (ramp r / saw s): caught 2 s ahead in green; * = not warnable")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_events.png"), dpi=130)
        plt.close(fig)

    s = summ[summ["population"] != "all"]
    pops = list(dict.fromkeys(s["population"]))
    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.8 / max(1, len(names))
    for i, n in enumerate(names):
        v = [s.loc[(s["population"] == p) & (s["candidate"] == n), "false_alarm_rows"].mean() for p in pops]
        ax.bar(np.arange(len(pops)) + i * w, v, w, label=n)
    ax.axhline(rules["fa_target"], color="k", ls="--", lw=1)
    ax.set_xticks(np.arange(len(pops)) + 0.4 - w / 2, pops)
    ax.set_ylabel("false-alarm rows")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_false_alarm.png"), dpi=130)
    plt.close(fig)

    c = curve[curve["population"] == "primary"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for n in names:
        d = c[c["candidate"] == n]
        ax.plot(d["lead_s"], d["recall"], marker="o", label=n)
    ax.set_xlabel("decision lead (s)")
    ax.set_ylabel("recall, primary events")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_lead.png"), dpi=130)
    plt.close(fig)

    if len(cal):
        fig, ax = plt.subplots(figsize=(5, 4))
        for n, d in cal.groupby("candidate"):
            ax.plot(d["score_mean"], d["observed_rate"], marker="o", label=n)
        ax.set_xlabel("score (balanced weights: not a probability)")
        ax.set_ylabel(f"observed {rules['label']} rate")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "fig_calibration.png"), dpi=130)
        plt.close(fig)


def analyse(paths, frozen_path=frozen.FROZEN, primary=None):
    spec = frozen.load(frozen_path)
    rules, cands = spec["rules"], spec["candidates"]
    rows, info = load(paths, rules)
    if rows.empty:
        raise SystemExit("no eligible runs")
    calm = ev.calm_rows(rows)
    calm["cluster"] = calm["run"].map(info.set_index("run")["cluster"])
    scores = score_all(cands, calm)
    tab = events_frame(rows, calm, scores, info, rules)
    primary = primary or rules["primary_shapes"]
    shapes = sorted(rows["shape"].unique())
    populations = {"primary": primary, "all": shapes, **{s: [s] for s in shapes}}
    summ = summary(calm, tab, scores, rules, populations, cands)
    rmask = calm["shape"].isin(primary).to_numpy()
    emask = tab["shape"].isin(primary).to_numpy()
    first = tab["first_in_boot"].fillna(False).to_numpy(bool)
    first_rows = calm["run"].map(info.set_index("run")["first_in_boot"]).fillna(False).to_numpy(bool)
    med = np.nanmedian(info.loc[info["eligible"], "swap_at_start_mib"].astype(float))
    low_e = tab["swap_at_start_mib"].astype(float).to_numpy() <= med
    low_r = calm["run"].map(info.set_index("run")["swap_at_start_mib"]).astype(float).to_numpy() <= med
    tests = pd.concat([
        comparisons(calm, tab, scores, rules, emask, rmask, "primary"),
        comparisons(calm, tab, scores, rules, emask & tab["warnable"].to_numpy(bool), rmask, "primary, warnable"),
        comparisons(calm, tab, scores, rules, emask & first, rmask & first_rows, "H4: first run after boot"),
        comparisons(calm, tab, scores, rules, emask & low_e, rmask & low_r, f"H4: start swap <= {med:.0f} MiB"),
        comparisons(calm, tab, scores, rules, emask & ~low_e, rmask & ~low_r, f"H4: start swap > {med:.0f} MiB"),
    ], ignore_index=True)
    return dict(spec=spec, info=info, tab=tab, summ=summ, tests=tests, verdicts=verdicts(tests),
                curve=lead_curve(rows, calm, scores, info, rules, populations),
                cal=calibration(calm, scores, rules))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[os.path.join(RESULTS, "pressure", "confirm")])
    ap.add_argument("--frozen", default=frozen.FROZEN)
    ap.add_argument("--primary", nargs="+", default=None,
                    help="shapes scored as the primary population (default: the frozen rules' ramp, saw)")
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "pressure"))
    a = ap.parse_args()
    r = analyse(a.paths, a.frozen, a.primary)
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1a_confirm")
    os.makedirs(out)
    r["info"].to_csv(os.path.join(out, "runs.csv"), index=False)
    r["tab"].to_csv(os.path.join(out, "events.csv"), index=False)
    r["summ"].to_csv(os.path.join(out, "summary.csv"), index=False)
    r["tests"].to_csv(os.path.join(out, "tests.csv"), index=False)
    r["curve"].to_csv(os.path.join(out, "lead_curve.csv"), index=False)
    r["cal"].to_csv(os.path.join(out, "calibration.csv"), index=False)
    spec = r["spec"]
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"experiment": "1a_confirm", "paths": a.paths, "frozen": a.frozen,
                   "candidates_sha": spec.get("candidates_sha"), "frozen_commit": spec.get("commit"),
                   "runs_found": int(len(r["info"])), "runs_eligible": int(r["info"]["eligible"].sum()),
                   "verdicts": r["verdicts"], "rules": spec["rules"]}, f, indent=2)
    figures(out, r["tab"], r["summ"], r["curve"], r["cal"], spec["candidates"], spec["rules"])
    p = r["summ"][r["summ"]["population"] == "primary"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(p[["candidate", "events", "warnable", "recall", "recall_of_warnable", "false_alarm_rows",
                 "false_episodes_per_hour"]].round(3).to_string(index=False))
        t = r["tests"][r["tests"]["subset"] == "primary"]
        print(t[["hypothesis", "a", "b", "events", "recall_a", "recall_b", "diff", "ci_low", "ci_high"]].round(3).to_string(index=False))
    print("verdicts:", r["verdicts"])
    print(f"written: {out}")


if __name__ == "__main__":
    main()
