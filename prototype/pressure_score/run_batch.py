"""Run the remaining 1a control runs one after another (README: "還要補的實驗").

    python -m pressure_score.run_batch              run what is left, stop when a reboot is needed
    python -m pressure_score.run_batch --dry-run    show the plan and what is done

The plan (PLAN below) is fixed and shuffled once with a fixed seed, so the four shapes are
interleaved and slow drift (swap piling up over a day) is not confounded with the shape.  A run
counts as done when a complete, valid run with the same settings and rep exists in the results
folder, so the command can be repeated after a reboot or an interruption and picks up where it
stopped.  Runs made before this script (e.g. the calibration runs) count too.

Before every run:
    swap in use > --valid-swap-gib (default 4)   stop and ask for a reboot
    not on AC power                              stop
    pressure level not normal                    wait up to 60 s for it to settle, else stop
After every run it waits --cooldown-s (default 15) so the machine settles.

Each run is one `python -m pressure_score.run_control ...` of about 105 s; this script only
starts them in turn.  Ctrl-C stops the current run cleanly (its pressure processes are stopped)
and ends the batch; the next call resumes.
"""

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import time

from mzmac import osmem

from .run_control import on_ac

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOTYPE = os.path.dirname(HERE)
GiB = 2**30
SEED = 20261127


def _run(shape, method="random", frac=1.0, victim_data="mixed", rep=1, victim_mib=1024, why=""):
    return {"shape": shape, "method": method, "target_frac": frac, "victim_mib": victim_mib,
            "victim_data": victim_data, "rep": rep, "why": why}


def build_plan() -> list:
    main = [_run(s, victim_data=v, rep=r, why="main: does the warning hold across shapes")
            for s in ("step", "ramp", "burst", "saw") for v in ("mixed", "random") for r in (1, 2, 3)]
    controls = ([_run("none", rep=r, why="control: idle noise and false alarms") for r in (1, 2, 3)]
                + [_run("cpu", rep=r, why="control: slowdown from CPU, not memory") for r in (1, 2, 3)]
                + [_run("ramp", frac=0.8, rep=r, why="control: pressure without swap must not alarm") for r in (1, 2, 3)]
                + [_run("step", method="lfsr32", frac=1.2, rep=r, why="control: sudden compressible pressure") for r in (1, 2)])
    plan = main + controls
    random.Random(SEED).shuffle(plan)
    return plan


def same(run: dict, settings: dict) -> bool:
    """Do these run_control settings match the planned run?  For none and cpu the method and
    target fraction do nothing, so they are not compared."""
    keys = ["shape", "victim_mib", "victim_data", "rep"]
    if run["shape"] not in ("none", "cpu"):
        keys += ["method", "target_frac"]
    for k in keys:
        a, b = run[k], settings.get(k)
        if isinstance(a, float) or isinstance(b, float):
            if b is None or abs(float(a) - float(b)) > 1e-9:
                return False
        elif a != b:
            return False
    return True


def done_runs(results: str) -> list:
    """(settings, run name) of every complete and valid run in the results folder."""
    out = []
    for meta in glob.glob(os.path.join(results, "*_1a_control_*", "meta.json")):
        try:
            with open(meta) as f:
                m = json.load(f)
        except (OSError, ValueError):
            continue
        if m.get("complete") and m.get("valid"):
            out.append((m["settings"], m["name"]))
    return out


def status(plan: list, results: str) -> list:
    """[(planned run, name of the run that covers it or None)]; each existing run covers one slot."""
    left = done_runs(results)
    out = []
    for run in plan:
        hit = next((i for i, (s, _) in enumerate(left) if same(run, s)), None)
        out.append((run, left.pop(hit)[1] if hit is not None else None))
    return out


def args_for(run: dict, valid_swap_gib: float) -> list:
    return ["--shape", run["shape"], "--method", run["method"], "--target-frac", f"{run['target_frac']:g}",
            "--victim-mib", str(run["victim_mib"]), "--victim-data", run["victim_data"],
            "--rep", str(run["rep"]), "--valid-swap-gib", f"{valid_swap_gib:g}"]


def label(run: dict) -> str:
    load = "-        -    " if run["shape"] in ("none", "cpu") else f"{run['method']:<8s} f{run['target_frac']:<4g}"
    return f"{run['shape']:<5s} {load} victim {run['victim_mib']} {run['victim_data']:<6s} rep {run['rep']}"


def wait_normal(timeout_s: float = 60.0) -> bool:
    start = time.monotonic()
    while osmem.pressure_level() != 1:
        if time.monotonic() - start > timeout_s:
            return False
        time.sleep(2)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    ap.add_argument("--valid-swap-gib", type=float, default=4.0)
    ap.add_argument("--cooldown-s", type=float, default=15.0)
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many runs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    st = status(build_plan(), a.results)
    todo = [r for r, name in st if name is None]
    print(f"plan: {len(st)} runs, {len(st) - len(todo)} done, {len(todo)} left "
          f"(about {len(todo) * (105 + a.cooldown_s) / 60:.0f} min of runs, plus reboots)")
    if a.dry_run:
        for i, (run, name) in enumerate(st, 1):
            print(f"  {i:2d}. {'done' if name else 'todo':4s}  {label(run)}   {name or run['why']}")
        return
    ran = 0
    for i, run in enumerate(todo, 1):
        if a.max_runs is not None and ran >= a.max_runs:
            print(f"stopped after --max-runs {a.max_runs}")
            break
        swap = osmem.swap_used(default=0) / GiB
        if swap > a.valid_swap_gib:
            print(f"\nswap in use {swap:.2f} GiB > {a.valid_swap_gib:g} GiB: reboot, then run the same command again "
                  f"({len(todo) - i + 1} runs left)")
            sys.exit(2)
        if not on_ac():
            print("\nnot on AC power: plug in, then run the same command again")
            sys.exit(2)
        if not wait_normal():
            print("\npressure level did not return to normal within 60 s: reboot or close apps, then run again")
            sys.exit(2)
        print(f"\n[{i}/{len(todo)}] {label(run)}   swap {swap:.2f} GiB   ({run['why']})", flush=True)
        cmd = [sys.executable, "-m", "pressure_score.run_control"] + args_for(run, a.valid_swap_gib)
        try:
            code = subprocess.run(cmd, cwd=PROTOTYPE, env={**os.environ, "PYTHONPATH": PROTOTYPE}).returncode
        except KeyboardInterrupt:
            print("\ninterrupted: the batch stops here; run the same command to resume")
            sys.exit(130)
        if code != 0:
            print(f"\nrun_control exited with code {code}: the batch stops here")
            sys.exit(code)
        ran += 1
        if i < len(todo):
            time.sleep(a.cooldown_s)
    left = sum(1 for _, name in status(build_plan(), a.results) if name is None)
    print(f"\nbatch finished: {ran} runs this time, {left} still to do"
          + (" (a run that ended invalid is retried next time)" if left else ""))


if __name__ == "__main__":
    main()
