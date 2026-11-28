"""Load 1a control runs into one table: features (features.py) and labels (labels.py) on the
sampler's time grid, plus the run's settings and phase."""

import glob
import json
import os

import numpy as np
import pandas as pd

from . import features, labels

SETTINGS = ("shape", "method", "target_frac", "victim_mib", "victim_data", "rep")


def find_runs(paths) -> list:
    """Run directories under the given paths (a path may itself be a run directory).  Only
    directories with a signals.csv count: analysis outputs also have a meta.json."""
    out = []
    for p in paths:
        cands = [p] if os.path.exists(os.path.join(p, "meta.json")) else \
            sorted(os.path.dirname(m) for m in glob.glob(os.path.join(p, "**", "meta.json"), recursive=True))
        out += [d for d in cands if os.path.exists(os.path.join(d, "signals.csv"))]
    return out


def safety_stop_time(run_dir: str, meta: dict):
    """Monotonic time of the safety stop, or None.  Runs before 2026-11-28 did not record it:
    the stop came on the last tick of pressure.csv."""
    if not meta.get("abort_reason"):
        return None
    if meta.get("abort_t_mono") is not None:
        return float(meta["abort_t_mono"])
    p = os.path.join(run_dir, "pressure.csv")
    if os.path.exists(p) and os.path.getsize(p) > 0:
        t = pd.read_csv(p)["t_mono"]
        if len(t):
            return float(t.max())
    raise ValueError("safety stop without a recorded time")


def load_run(run_dir: str, *, k: float = 5.0, harm: str = "p99", abs_us: float = 1000.0,
             horizons=(1.0, 3.0, 5.0, 10.0)):
    """(rows, info).  rows: one row per sampler row.  info: one dict describing the run."""
    with open(os.path.join(run_dir, "meta.json")) as f:
        meta = json.load(f)
    sig = pd.read_csv(os.path.join(run_dir, "signals.csv"))
    touches = pd.read_csv(os.path.join(run_dir, "touches.csv"))
    phases = pd.read_csv(os.path.join(run_dir, "phases.csv"))
    feat = features.compute(sig)
    t = feat["t"].to_numpy()
    ph = dict(zip(phases["phase"], phases["t_mono"]))
    t_stop = safety_stop_time(run_dir, meta)
    lab, onsets, base = labels.label_run(t, touches["t_mono"].to_numpy(), touches["lat_us"].to_numpy(),
                                         (ph["baseline"], ph["pressure"]), k=k, harm=harm, abs_us=abs_us,
                                         horizons=horizons, t_end=t_stop)
    rows = pd.concat([feat, lab.drop(columns=["t"])], axis=1)
    order = [p for p in ("baseline", "pressure", "recovery", "end") if p in ph]
    rows["phase"] = pd.cut(t, bins=[ph[p] for p in order] + [np.inf], labels=order[:len(order)], right=False)
    rows["phase"] = rows["phase"].astype(str).replace("nan", "before")
    rows["t_run"] = t - ph["baseline"]
    pressure_csv = os.path.join(run_dir, "pressure.csv")
    if os.path.exists(pressure_csv) and os.path.getsize(pressure_csv) > 0:
        p = pd.read_csv(pressure_csv).sort_values("t_mono")
        if len(p):
            p["filling"] = (p["footprint_mib"].diff(4).fillna(p["footprint_mib"]) > 16).astype(int)   # grew > 16 MiB in 1 s
            m = pd.merge_asof(rows[["t"]].reset_index(), p.rename(columns={"t_mono": "t"})[["t", "running", "footprint_mib", "filling"]],
                              on="t", direction="backward", tolerance=0.5).set_index("index")
            rows["pressure_running"] = m["running"].to_numpy()
            rows["pressure_mib"] = m["footprint_mib"].to_numpy()
            rows["filling"] = m["filling"].to_numpy()
    for col in ("pressure_running", "pressure_mib", "filling"):
        if col not in rows:
            rows[col] = np.nan
    s = meta["settings"]
    run = os.path.basename(os.path.normpath(run_dir))
    rows["run"] = run
    for key in SETTINGS:
        rows[key] = s.get(key)
    info = {"run": run, **{key: s.get(key) for key in SETTINGS}, "valid": meta.get("valid"),
            "complete": meta.get("complete"), "abort_reason": meta.get("abort_reason"),
            "n_instances": meta.get("n_instances"), "rows": len(rows),
            "stale_frac": float(rows["stale"].mean()), "base_p99_us": base, "onsets": len(onsets),
            "swap_at_start_mib": meta.get("start_state", {}).get("swap_used_mib"),
            "t_stop_run": None if t_stop is None else t_stop - ph["baseline"],
            "block": s.get("block"), "position": s.get("position"), "boot": meta.get("boot"),
            "invalid_reasons": "; ".join(meta.get("invalid_reasons", []))}
    return rows, info


def load_runs(paths, *, include_invalid: bool = False, **kw):
    """(rows of every usable run, table of every run found with why it was used or not)."""
    frames, infos = [], []
    for d in find_runs(paths):
        try:
            rows, info = load_run(d, **kw)
        except Exception as ex:                     # a broken run is reported, not fatal
            infos.append({"run": os.path.basename(d), "used": False, "why": f"error: {ex}"})
            continue
        use = info["complete"] and (info["valid"] or include_invalid)
        info["used"] = bool(use)
        info["why"] = "" if use else ("incomplete" if not info["complete"] else "invalid: " + info["invalid_reasons"])
        infos.append(info)
        if use:
            frames.append(rows)
    rows = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return rows, pd.DataFrame(infos)
