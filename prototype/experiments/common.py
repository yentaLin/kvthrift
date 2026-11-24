"""Shared helpers for the experiment scripts (run from Mac_mzcache/: python -m experiments.<name>)."""

import csv
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
WILDCHAT = os.environ.get("WILDCHAT_PARQUET", os.path.join(
    ROOT, "..", "data", "wildchat", "data", "train-00000-of-00014.parquet"
))
MiB = 2**20


def write_csv(name: str, rows: list):
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, name)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("wrote", path, f"({len(rows)} rows)")
    return path


def shared_profile(model: str):
    """One device profile per model, measured once and reused by every experiment.

    The engine otherwise re-measures on each start, and the SSD speed it sees varies from run
    to run (0.7-2.9 GB/s write on this machine).  Decisions near V = 0 then flip between runs:
    the same experiment wrote 24 MiB in one run and 56 MiB in another.  Returns None if the
    file does not exist yet; create it with  python -m experiments.make_profile --model REPO
    """
    from mzmac.profile import load_profile
    return load_profile(os.path.join(RESULTS, f"device_profile_{model.split('/')[-1]}.json"))


def env_note() -> dict:
    """State of the machine when the run started; saved next to every result."""
    from mzmac import osmem
    vm = osmem.vm_stats()
    return {"pressure_level": osmem.pressure_level(), "swap_used_mib": osmem.swap_used() / MiB,
            "free_mib": vm["free_count"] * osmem.PAGE / MiB}


def wildchat_gaps(cache: bool = True) -> dict:
    """Inter-turn gaps from WildChat: seconds between consecutive assistant timestamps of one
    conversation (user turns carry no timestamp, so a gap = think time + the next generation).
    Returns {"fit": {"gaps": [...], "n_ended": n}, "eval": {...}}, split by conversation."""
    path = os.path.join(RESULTS, "wildchat_gaps.json")
    if cache and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    import numpy as np
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    t = pq.read_table(WILDCHAT, columns=["conversation"])
    conv = t["conversation"].combine_chunks()
    flat = conv.flatten()
    ts = pc.struct_field(flat, "timestamp").cast("int64").to_numpy(zero_copy_only=False).astype("float64") / 1e6
    role = pc.struct_field(flat, "role").to_pylist()
    parent = pc.list_parent_indices(conv).to_numpy()
    out = {"fit": {"gaps": [], "n_ended": 0}, "eval": {"gaps": [], "n_ended": 0}}
    prev_c, prev_t = -1, None
    for c, r, x in zip(parent, role, ts):
        if r != "assistant" or np.isnan(x):
            continue
        part = out["fit" if c % 2 == 0 else "eval"]
        if c != prev_c:
            part["n_ended"] += 1          # every conversation has exactly one last turn
        elif x >= prev_t:
            part["gaps"].append(float(x - prev_t))
        prev_c, prev_t = c, x
    os.makedirs(RESULTS, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f)
    return out


# Reuse term fitted on WildChat by experiments/exp8_history_fit.py; evict_c is not fitted (no
# evictions in WildChat): 2 pseudo-counts means one observed return moves p a third of the way to 1.
HISTORY = dict(reuse_k=0.90, pi0_first=0.488, pi0_floor=0.195, evict_c=2.0)


def fitted_survival(part: dict, horizon_s: float = 1800.0, history: bool = False):
    from mzmac.thrift import SurvivalModel
    m = SurvivalModel(horizon_s=horizon_s, min_samples=1, **(HISTORY if history else {}))
    m.gaps = sorted(part["gaps"])
    m.n_ended = part["n_ended"]
    return m
