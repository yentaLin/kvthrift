"""Shared helpers for the experiment scripts (run from prototype/: python -m experiments.<name>)."""

import csv
import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
_SHARD = os.path.join("data", "wildchat", "data", "train-00000-of-00014.parquet")
WILDCHAT = next((p for p in (os.path.join(ROOT, "..", _SHARD), os.path.join(ROOT, "..", "kv-profiling", _SHARD))
                 if os.path.exists(p)), os.path.join(ROOT, "..", _SHARD))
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


def fitted_survival(part: dict, horizon_s: float = 1800.0):
    from mzmac.thrift import SurvivalModel
    m = SurvivalModel(horizon_s=horizon_s, min_samples=1)
    m.gaps = sorted(part["gaps"])
    m.n_ended = part["n_ended"]
    return m
