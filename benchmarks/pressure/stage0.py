"""Stage 0 of the 1a confirmation round: pick the loads.

    python -m benchmarks.pressure.stage0 [results/pressure/stage0]

For every stage-0 run: swap in use at the start and the end, swap written during the run
(cumulative swap-out counter), whether and when the safety stop fired, and whether the victim
was harmed (onsets under the frozen 1 ms definition) and how soon after the pressure started.

A load qualifies for a family (sudden = step and burst, gradual = ramp and saw) when both its
runs at that load
    have no safety stop                    the run measures the shape, not the stop
    have at least one onset                the load still harms the victim (else it tests nothing)
The recommended --sudden-frac / --gradual-frac is the largest qualifying load of each family.

Swap left behind decides how many reboots a block needs: a block (ramp x2, saw x2, step, burst,
a control) is estimated to add 2 x ramp + 2 x saw + step + burst of swap growth (end - start),
and a run may only start below 1 GiB.  Writes results/<UTC>_1a_stage0/ with meta.json and
stage0.csv.
"""

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

from . import dataset

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import RESULTS
MiB = 2**20


def run_summary(run_dir: str) -> dict:
    with open(os.path.join(run_dir, "meta.json")) as f:
        meta = json.load(f)
    s = meta["settings"]
    sig = pd.read_csv(os.path.join(run_dir, "signals.csv"))
    ph = pd.read_csv(os.path.join(run_dir, "phases.csv"))
    t_pressure = float(ph.loc[ph["phase"] == "pressure", "t_mono"].iloc[0])
    page = float(sig["page_size"].iloc[0])
    written = (sig["swapouts"].max() - sig["swapouts"].min()) * page / MiB
    stop = dataset.safety_stop_time(run_dir, meta)
    rows, info = dataset.load_run(run_dir, harm="abs", abs_us=1000.0)
    onsets = rows.loc[rows["onset"] == 1, "t"].to_numpy()
    return {"run": meta["name"], "shape": s["shape"], "target_frac": s["target_frac"],
            "n_instances": meta.get("n_instances"),
            "swap_start_mib": meta["start_state"]["swap_used_mib"],
            "swap_end_mib": meta.get("end_state", {}).get("swap_used_mib"),
            "swap_written_mib": float(written),
            "safety_stop": meta.get("abort_reason") or "",
            "stop_s_into_pressure": None if stop is None else stop - t_pressure,
            "onsets": int(len(onsets)),
            "first_onset_s_into_pressure": float(onsets.min() - t_pressure) if len(onsets) else np.nan,
            "complete": meta.get("complete")}


FAMILIES = {"sudden": ("step", "burst"), "gradual": ("ramp", "saw")}
BLOCK = {"ramp": 2, "saw": 2, "step": 1, "burst": 1}


def recommend(table: pd.DataFrame) -> tuple:
    """({family: largest qualifying target_frac or None}, table with `qualifies` and `growth_mib`)."""
    t = table.copy()
    t["qualifies"] = (t["safety_stop"] == "") & (t["onsets"] >= 1) & t["complete"].astype(bool)
    t["growth_mib"] = t["swap_end_mib"] - t["swap_start_mib"]
    best = {}
    for fam, shapes in FAMILIES.items():
        sub = t[t["shape"].isin(shapes)]
        ok = sub.groupby("target_frac").apply(
            lambda g: set(g.loc[g["qualifies"], "shape"]) == set(shapes), include_groups=False)
        good = [f for f, q in ok.items() if q]
        best[fam] = max(good) if good else None
    return best, t


def block_growth(table: pd.DataFrame, best: dict):
    """Estimated swap growth of one confirmation block at the recommended loads (MiB), or None."""
    if None in best.values():
        return None
    total = 0.0
    for shape, n in BLOCK.items():
        fam = "sudden" if shape in FAMILIES["sudden"] else "gradual"
        g = table.loc[(table["shape"] == shape) & np.isclose(table["target_frac"], best[fam]), "growth_mib"]
        if not len(g):
            return None
        total += n * max(0.0, float(g.mean()))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", default=[os.path.join(RESULTS, "pressure", "stage0")])
    ap.add_argument("--out-root", default=os.path.join(RESULTS, "pressure"))
    a = ap.parse_args()
    runs = dataset.find_runs(a.paths)
    if not runs:
        raise SystemExit("no stage-0 runs found")
    best, table = recommend(pd.DataFrame([run_summary(d) for d in runs]))
    growth = block_growth(table, best)
    table = table.sort_values(["shape", "target_frac"])
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "_1a_stage0")
    os.makedirs(out)
    table.to_csv(os.path.join(out, "stage0.csv"), index=False)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump({"experiment": "1a_stage0", "runs": [os.path.basename(d) for d in runs],
                   "recommended": best, "block_growth_mib": growth}, f, indent=2)
    cols = ["shape", "target_frac", "n_instances", "swap_start_mib", "swap_end_mib", "swap_written_mib",
            "growth_mib", "stop_s_into_pressure", "onsets", "first_onset_s_into_pressure", "qualifies"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table[cols].round(1).to_string(index=False))
    for fam, f in best.items():
        print(f"\n{fam}: " + (f"recommended target-frac {f:g}" if f is not None else
                              "no load qualifies (every load stopped early or did no harm)"))
    if growth is not None:
        print(f"one block adds about {growth:.0f} MiB of swap: about {int(growth // 1024)} extra reboot(s) per block")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
