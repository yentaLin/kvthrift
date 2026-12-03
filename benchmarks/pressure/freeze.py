"""Freeze the 1a candidates and the evaluation rules before the confirmation round.

    python -m benchmarks.pressure.freeze                  fit on the first batch, write frozen/candidates.json
    python -m benchmarks.pressure.freeze --check          refit and compare with the committed file

Fitted on every complete run of the first batch (results/pressure/*_1a_control_*, the
2026-11-27/28 runs; not results/stage0 or results/confirm), labels cut at safety stops, harm =
p99 over 1 s above 1 ms.  The first batch's validity flags used a 4 GiB swap limit (run_batch
docstring), so they are ignored here: this is training data, used as it is.

Commit the file before the first confirmation run; confirm.py reads only that file and fits
nothing.
"""

import argparse
import glob
import hashlib
import json
import os
import subprocess
from types import SimpleNamespace

import numpy as np

from . import analyze, dataset
from . import evaluate as ev
from . import frozen

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import RESULTS

RULES = {
    "harm": "abs", "abs_us": 1000.0, "p99_window_s": 1.0, "min_touches": 100, "calm_s": 3.0,
    "label": "y_3", "lead_s": 2.0, "gap_s": 0.5, "lead_window_s": 30.0, "far_s": 10.0,
    "fa_target": 0.05, "truncate_at_safety_stop": True,
    "eligible_run": "complete and swap in use at start <= 1024 MiB (meta start_state)",
    "primary_shapes": ["ramp", "saw"],
    "warnable_event": "decision time (onset - lead_s) at or after the start of the pressure phase",
    "false_alarm_rows": "calm rows with no onset within far_s and far_s observed; share that alarm",
    "false_alarm_episodes": "unbroken alarm runs (gap <= gap_s) with no onset within far_s of their end "
                            "and far_s observed; reported per hour of calm, observed time",
    "bootstrap": {"cluster": "block (run when a run has no block)", "reps": 2000, "seed": 20261128, "ci": 0.95},
    "lead_curve_s": [1.0, 2.0, 3.0, 5.0],
}

HYPOTHESES = {
    "H1a": "S1 (Z4, equal-weight z score) catches more primary events than the OS level (B_level) and "
           "than random alarms at S1's own false-alarm rate: the lower 95% bound of recall(S1) - "
           "recall(B_level) and of recall(S1) - FA(S1) both > 0",
    "H1b": "S1 against avail alone with its 1 s / 3 s changes, logistic (B_avail): report "
           "recall(S1) - recall(B_avail) with its 95% interval.  Above 0: S1 adds something.  Interval "
           "holding 0: no evidence it does.  Below 0: use avail alone.  S1 - B_avail_thr (one tuned avail "
           "level) is reported beside it, not used for the verdict",
    "H2": "the frozen S1 threshold holds: pooled primary false-alarm row rate <= 0.075 (1.5 x the "
          "5% target), reported with its 95% interval and per shape",
    "H3": "share of all events (each shape) that are warnable at all, i.e. the ceiling of any score",
    "H4": "H1a/H1b recomputed on the first run after each reboot, and split by swap at start (median)",
    "H5 (secondary)": "S2 - S1 (Z6: equal weights over all six avail/free features), S3 - S1 (logistic "
                      "avail + free: do fitted weights help?), S4 - S1 (logistic avail + compressor), "
                      "S5 - S1 (logistic avail + free + compressor); intervals and false-alarm rates only, "
                      "not used for a decision",
    "references": "R_old_cal, R_old_op: the old score, listed, not used for a decision",
    "insufficient": "if an interval of H1a/H1b holds 0 and spans more than 0.4, the result is 'not enough data'",
    "changed": "2026-11-28, before any confirmation run (stage 0 only picks loads and scores nothing).  "
               "First change: S1 was avail alone (now B_avail), S2 avail + free, S3 avail + free + "
               "swap_used + swapout (dropped): avail + free flagged 11/28 at 8.3% held-out false alarms "
               "against 9/28 at 10.7% for avail alone (results/20261128T172502Z_1a_avail_plus_x).  Second "
               "change: S1 is the equal-weight Z4 instead of logistic avail + free (now S3): no fitted "
               "weights, signs fixed by hand, so fewer numbers learned from one machine's synthetic runs; "
               "it flagged 9/28 at 4.4% held-out false alarms, Z6 11/28 at 6.2%, logistic avail + free "
               "11/28 at 8.3% (results/20261128T194434Z_1a_simple_score)",
}

# Equal-weight z scores: sign -1 = less memory, or memory falling, raises the score
ZMEAN = {"S1": ["avail__now", "free__now", "free__d1", "free__d3"],
         "S2": ["avail__now", "avail__d1", "avail__d3", "free__now", "free__d1", "free__d3"]}
LOGISTIC = {"S3": ["avail", "free"], "S4": ["avail", "compressor"], "S5": ["avail", "free", "compressor"],
            "B_avail": ["avail"]}
ROLES = {"S1": "primary candidate: Z4, equal-weight z of avail, free, 1 s and 3 s change of free",
         "S2": "secondary candidate: Z6, equal-weight z of the six avail/free features",
         "S3": "secondary candidate: logistic avail + free", "S4": "secondary candidate: logistic avail + compressor",
         "S5": "secondary candidate: logistic avail + free + compressor",
         "B_avail": "baseline: avail alone, logistic"}


def zmean_candidate(calm, far, cols) -> dict:
    feats = [{"name": c, "sign": -1.0, "mean": float(np.nanmean(calm[c])), "std": float(np.nanstd(calm[c]))}
             for c in cols]
    s = frozen.zmean_score(feats, calm)
    return {"features": feats, "threshold": ev.threshold(s, far, RULES["fa_target"]),
            "recipe": ["z = sign * (x - mean) / std for each feature (features.py)",
                       "score = mean of z over the features that are not missing",
                       "alarm when score >= threshold"],
            "fitted_on": {"calm_rows": int(len(calm)), "runs": int(calm["run"].nunique())},
            "threshold_rule": f"lowest score at which <= {RULES['fa_target']:.0%} of far negatives "
                              f"(no onset within {RULES['far_s']:g} s, observed) alarm"}


def training_runs() -> list:
    return sorted(os.path.dirname(m) for m in glob.glob(os.path.join(RESULTS, "pressure", "*_1a_control_*", "meta.json")))


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=HERE, capture_output=True, text=True).stdout.strip()


def build(runs: list) -> dict:
    rows, info = dataset.load_runs(runs, include_invalid=True, harm=RULES["harm"], abs_us=RULES["abs_us"])
    a = SimpleNamespace(horizon=3.0, lead=RULES["lead_s"], far=RULES["far_s"], fa=RULES["fa_target"])
    study = analyze.Study.from_rows(rows, a)
    calm = study.calm
    far = ev.far_negative(calm["to_onset"].to_numpy(), calm["observed_s"].to_numpy(), RULES["far_s"])
    cands = {}
    for name, cols in ZMEAN.items():
        cands[name] = {"kind": "zmean", "role": ROLES[name], **zmean_candidate(calm, far, cols)}
    for name, groups in LOGISTIC.items():
        cands[name] = {"kind": "logistic", "role": ROLES[name], "formula": analyze.fit_formula(study, groups)}
    cands["B_level"] = {"kind": "fixed", "role": "baseline: the OS's own judgment", "column": "level__now",
                        "threshold": 2.0, "note": "alarm at warn (2) or critical (4); not tuned"}
    cands["B_avail10"] = {"kind": "fixed", "role": "baseline: common practice, not tuned", "column": "avail__now",
                          "sign": -1.0, "threshold": -0.10,
                          "note": "alarm when (free + inactive) / total <= 10%, after earlyoom's default memory "
                                  "limit (earlyoom also requires swap <= 10% free, which has no macOS counterpart)"}
    neg_avail = -calm["avail__now"].to_numpy(float)
    cands["B_avail_thr"] = {"kind": "fixed", "role": "baseline: one tuned number", "column": "avail__now",
                            "sign": -1.0, "threshold": ev.threshold(neg_avail, far, RULES["fa_target"]),
                            "note": "alarm when avail is at or below one level, set on the training rows at 5%. "
                                    "B_avail10 never fires on this machine (avail never fell below 11.7% in "
                                    "the first batch: macOS keeps many inactive pages), so H1b compares with this"}
    cands["B_random"] = {"kind": "random", "role": "baseline: no information", "rate": RULES["fa_target"], "seed": 7}
    old = calm["old_score_fixed"].to_numpy(float)
    cands["R_old_cal"] = {"kind": "fixed", "role": "reference", "column": "old_score_fixed",
                          "threshold": ev.threshold(old, far, RULES["fa_target"]),
                          "note": "old score (avail fixed), threshold set on the training rows at 5%"}
    cands["R_old_op"] = {"kind": "fixed", "role": "reference", "column": "old_score_fixed", "threshold": 0.6,
                         "persist_s": 1.0, "note": "old score as PressureMonitor uses it: >= 0.6 for 2 polls 1 s apart"}
    training = {}
    for name, c in cands.items():
        s, alarm = frozen.score(c, calm)
        thr = np.where(alarm, -np.inf, np.inf)            # metrics() wants a threshold: encode the alarm
        m = ev.metrics(calm, study.events, np.zeros(len(calm)), thr, y=study.y, lead_s=RULES["lead_s"], far_s=RULES["far_s"])
        m.pop("auc")
        training[name] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
    return {
        "rules": RULES, "hypotheses": HYPOTHESES, "candidates": cands,
        "training": {"runs": [os.path.basename(r) for r in runs], "used": int(info["used"].sum()),
                     "events": int(len(study.events)), "calm_rows": int(len(calm)),
                     "in_sample_metrics": training,
                     "note": "in-sample: these numbers are optimistic and are not the result"},
        "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "--", ".")),
    }


def digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=frozen.FROZEN)
    ap.add_argument("--check", action="store_true", help="refit and compare with the existing file")
    a = ap.parse_args()
    out = build(training_runs())
    if a.check:
        old = frozen.load(a.out)
        same = digest(old["candidates"]) == digest(out["candidates"])
        print("candidates match the frozen file" if same else "candidates DIFFER from the frozen file")
        raise SystemExit(0 if same else 1)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out["candidates_sha"] = digest(out["candidates"])
    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {a.out}  ({out['training']['used']} runs, {out['training']['events']} events, "
          f"candidates sha {out['candidates_sha']})")
    for name, m in out["training"]["in_sample_metrics"].items():
        print(f"  {name:10s} recall {m['early_recall']:.3f}  FA {m['false_alarm']:.3f}   (in-sample)")


if __name__ == "__main__":
    main()
