"""Run a fixed plan of 1a control runs one after another.

    python -m benchmarks.pressure.run_batch --plan explore              the first batch (done 2026-11-28)
    python -m benchmarks.pressure.run_batch --plan stage0               load calibration
    python -m benchmarks.pressure.run_batch --plan confirm --sudden-frac F --gradual-frac G
                                                                   the confirmation round
    ... --dry-run                                                  show the plan and what is done

Each plan writes to its own folder (results/, results/stage0/, results/confirm/), so runs of one
plan never count for another and the first batch never counts as confirmation data.  A planned
run counts as done when a complete, valid run with the same settings exists in that folder, so
the command can be repeated after a reboot or an interruption and picks up where it stopped.

    explore   the 35-run batch of 2026-11-27/28, shuffled once (seed 20261127)
    stage0    step, burst, ramp and saw at target-frac 0.7, 0.8, 0.9: how much each writes to
              swap, whether it trips the safety stop, whether it still harms the victim.  At 1.0
              the first batch says enough: every saw stopped in its first cycle (about 20 s in)
              and most ramps at 40-45 s
    confirm   blocks of 7 runs: ramp x2, saw x2 (victim mixed and random), step, burst, and
              none or cpu (alternating).  Order shuffled within each block (seed 20261128 + block).
              A block starts on a fresh boot: after it, or when another block already ran in the
              current boot, the script stops and asks for a reboot.  rep = block number.

Before every run:
    swap in use > --valid-swap-gib (default 1)   stop and ask for a reboot.  This is the same
                                                 limit run_control uses to mark a run valid, so
                                                 every run that starts is a valid run.
    not on AC power                              stop
    pressure level not normal                    wait up to 60 s for it to settle, else stop
After every run it waits --cooldown-s (default 15) so the machine settles.

Until 2026-11-28 this script passed its reboot limit (4 GiB) to run_control as the validity
limit, so the first batch's runs were marked valid up to 4 GiB of swap at start, not 1 GiB:
26 of its 40 runs started above 1 GiB.  The two limits are now the same number.
"""

import argparse
import glob
import json
import os
import random
import subprocess
import sys
import time

from engine import osmem

from .run_control import on_ac

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import RESULTS, ROOT
GiB = 2**30
SEED = 20261127
CONFIRM_SEED = 20261128
CONFIRM_BLOCKS = 10
STAGE0_FRACS = (0.7, 0.8, 0.9)
PLANS = ("explore", "stage0", "confirm")


def _run(shape, method="random", frac=1.0, victim_data="mixed", rep=1, victim_mib=1024, why="", block=None, position=None):
    return {"shape": shape, "method": method, "target_frac": frac, "victim_mib": victim_mib,
            "victim_data": victim_data, "rep": rep, "why": why, "block": block, "position": position}


def build_plan() -> list:
    """The first (exploratory) batch, kept so its runs can be listed and resumed as they were."""
    main = [_run(s, victim_data=v, rep=r, why="main: does the warning hold across shapes")
            for s in ("step", "ramp", "burst", "saw") for v in ("mixed", "random") for r in (1, 2, 3)]
    controls = ([_run("none", rep=r, why="control: idle noise and false alarms") for r in (1, 2, 3)]
                + [_run("cpu", rep=r, why="control: slowdown from CPU, not memory") for r in (1, 2, 3)]
                + [_run("ramp", frac=0.8, rep=r, why="control: pressure without swap must not alarm") for r in (1, 2, 3)]
                + [_run("step", method="lfsr32", frac=1.2, rep=r, why="control: sudden compressible pressure") for r in (1, 2)])
    plan = main + controls
    random.Random(SEED).shuffle(plan)
    return plan


def build_stage0_plan() -> list:
    plan = [_run(s, frac=f, why="stage 0: swap written, safety stop, harm")
            for s in ("step", "burst", "ramp", "saw") for f in STAGE0_FRACS]
    random.Random(CONFIRM_SEED).shuffle(plan)
    return plan


def build_confirm_plan(sudden_frac: float, gradual_frac: float, blocks: int = CONFIRM_BLOCKS) -> list:
    plan = []
    for b in range(1, blocks + 1):
        other = "random" if b % 2 else "mixed"           # step and burst alternate the victim's data
        block = [_run("ramp", frac=gradual_frac, victim_data="mixed", rep=b),
                 _run("ramp", frac=gradual_frac, victim_data="random", rep=b),
                 _run("saw", frac=gradual_frac, victim_data="mixed", rep=b),
                 _run("saw", frac=gradual_frac, victim_data="random", rep=b),
                 _run("step", frac=sudden_frac, victim_data="mixed" if b % 2 else "random", rep=b),
                 _run("burst", frac=sudden_frac, victim_data=other, rep=b),
                 _run("none" if b % 2 else "cpu", rep=b)]
        random.Random(CONFIRM_SEED + b).shuffle(block)
        for pos, r in enumerate(block, 1):
            r.update(block=b, position=pos, why=f"confirm block {b}")
        plan += block
    return plan


def same(run: dict, settings: dict) -> bool:
    """Do these run_control settings match the planned run?  For none and cpu the method and
    target fraction do nothing, so they are not compared."""
    keys = ["shape", "victim_mib", "victim_data", "rep"]
    if run["shape"] not in ("none", "cpu"):
        keys += ["method", "target_frac"]
    if run.get("block") is not None:
        keys += ["block"]
    for k in keys:
        a, b = run[k], settings.get(k)
        if isinstance(a, float) or isinstance(b, float):
            if b is None or abs(float(a) - float(b)) > 1e-9:
                return False
        elif a != b:
            return False
    return True


def read_metas(results: str) -> list:
    out = []
    for path in glob.glob(os.path.join(results, "*_1a_control_*", "meta.json")):
        try:
            with open(path) as f:
                out.append(json.load(f))
        except (OSError, ValueError):
            continue
    return out


def done_runs(results: str) -> list:
    """(settings, run name) of every complete and valid run in the results folder."""
    return [(m["settings"], m["name"]) for m in read_metas(results) if m.get("complete") and m.get("valid")]


def status(plan: list, results: str) -> list:
    """[(planned run, name of the run that covers it or None)]; each existing run covers one slot."""
    left = done_runs(results)
    out = []
    for run in plan:
        hit = next((i for i, (s, _) in enumerate(left) if same(run, s)), None)
        out.append((run, left.pop(hit)[1] if hit is not None else None))
    return out


def blocks_in_boot(results: str, boot: str) -> set:
    """Confirmation blocks that already have a run (any run, valid or not) in this boot session."""
    return {m["settings"].get("block") for m in read_metas(results) if m.get("boot") == boot} - {None}


def boot_session() -> str:
    return subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True).stdout.strip()


def args_for(run: dict, valid_swap_gib: float, out_root: str) -> list:
    args = ["--shape", run["shape"], "--method", run["method"], "--target-frac", f"{run['target_frac']:g}",
            "--victim-mib", str(run["victim_mib"]), "--victim-data", run["victim_data"],
            "--rep", str(run["rep"]), "--valid-swap-gib", f"{valid_swap_gib:g}", "--out-root", out_root]
    if run.get("block") is not None:
        args += ["--block", str(run["block"]), "--position", str(run["position"])]
    return args


def label(run: dict) -> str:
    load = "-        -    " if run["shape"] in ("none", "cpu") else f"{run['method']:<8s} f{run['target_frac']:<4g}"
    where = f"  block {run['block']} #{run['position']}" if run.get("block") is not None else ""
    return f"{run['shape']:<5s} {load} victim {run['victim_mib']} {run['victim_data']:<6s} rep {run['rep']}{where}"


def wait_normal(timeout_s: float = 60.0) -> bool:
    start = time.monotonic()
    while osmem.pressure_level() != 1:
        if time.monotonic() - start > timeout_s:
            return False
        time.sleep(2)
    return True


def plan_for(a) -> tuple:
    """(plan, results folder)."""
    if a.plan == "explore":
        return build_plan(), a.results or os.path.join(RESULTS, "pressure")
    if a.plan == "stage0":
        return build_stage0_plan(), a.results or os.path.join(RESULTS, "pressure", "stage0")
    if a.sudden_frac is None or a.gradual_frac is None:
        raise SystemExit("--plan confirm needs --sudden-frac and --gradual-frac (the loads chosen in stage 0)")
    return (build_confirm_plan(a.sudden_frac, a.gradual_frac, a.blocks),
            a.results or os.path.join(RESULTS, "pressure", "confirm"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=PLANS, required=True)
    ap.add_argument("--results", default=None, help="default: the plan's own folder")
    ap.add_argument("--sudden-frac", type=float, default=None, help="confirm: target-frac of step and burst")
    ap.add_argument("--gradual-frac", type=float, default=None, help="confirm: target-frac of ramp and saw")
    ap.add_argument("--blocks", type=int, default=CONFIRM_BLOCKS)
    ap.add_argument("--valid-swap-gib", type=float, default=1.0)
    ap.add_argument("--cooldown-s", type=float, default=15.0)
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many runs")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    plan, results = plan_for(a)
    st = status(plan, results)
    todo = [r for r, name in st if name is None]
    print(f"plan {a.plan}: {len(st)} runs, {len(st) - len(todo)} done, {len(todo)} left "
          f"(about {len(todo) * (105 + a.cooldown_s) / 60:.0f} min of runs, plus reboots)   -> {results}")
    if a.dry_run:
        for i, (run, name) in enumerate(st, 1):
            print(f"  {i:2d}. {'done' if name else 'todo':4s}  {label(run)}   {name or run['why']}")
        return
    os.makedirs(results, exist_ok=True)
    boot = boot_session()
    ran = 0
    for i, run in enumerate(todo, 1):
        if a.max_runs is not None and ran >= a.max_runs:
            print(f"stopped after --max-runs {a.max_runs}")
            break
        if run.get("block") is not None:
            other = blocks_in_boot(results, boot) - {run["block"]}
            if other:
                print(f"\nblock {sorted(other)[-1]} already ran in this boot: reboot, then run the same command "
                      f"again to start block {run['block']} ({len(todo) - i + 1} runs left)")
                sys.exit(3)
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
        cmd = [sys.executable, "-m", "benchmarks.pressure.run_control"] + args_for(run, a.valid_swap_gib, results)
        try:
            code = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)}).returncode
        except KeyboardInterrupt:
            print("\ninterrupted: the batch stops here; run the same command to resume")
            sys.exit(130)
        if code != 0:
            print(f"\nrun_control exited with code {code}: the batch stops here")
            sys.exit(code)
        ran += 1
        if i < len(todo):
            nxt = todo[i]
            if run.get("block") is not None and nxt.get("block") != run["block"]:
                print(f"\nblock {run['block']} finished: reboot, then run the same command again for block {nxt['block']}")
                sys.exit(0)
            time.sleep(a.cooldown_s)
    left = sum(1 for _, name in status(plan, results) if name is None)
    print(f"\nbatch finished: {ran} runs this time, {left} still to do"
          + (" (a run that ended invalid is retried next time)" if left else ""))


if __name__ == "__main__":
    main()
