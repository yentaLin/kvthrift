"""Real memory pressure: does holding memory hurt another program, do our signals see it,
and does releasing help?

No model is loaded.  A 'holder' in this process stands in for the engine's KV: it allocates
incompressible memory in steps, holds it, then frees it.  A separate victim process
(experiments/victim.py) plays the other application and times its own memory accesses.
Once a second this script records what the engine would see from outside (PressureMonitor +
BackgroundMonitor watching the victim) next to what the victim measures about itself.

    python -m experiments.exp9_victim_signal [--hold-gib 3] [--victim-mib 1024]

Safety: needs AC power; the ramp stops at critical pressure or once the system has swapped
out more than --max-swapout-mib since the start; everything is freed on exit.  About 100 s.
"""

import argparse
import csv
import gc
import os
import subprocess
import sys
import time

import numpy as np

from mzmac import osmem
from mzmac.thrift import BackgroundMonitor, PressureMonitor

from .common import MiB, RESULTS, write_csv


def on_ac() -> bool:
    out = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hold-gib", type=float, default=3.0)
    ap.add_argument("--victim-mib", type=int, default=1024)
    ap.add_argument("--step-mib", type=int, default=256)
    ap.add_argument("--max-swapout-mib", type=float, default=768)
    ap.add_argument("--baseline-s", type=int, default=20)
    ap.add_argument("--hold-s", type=int, default=20)
    ap.add_argument("--recover-s", type=int, default=30)
    a = ap.parse_args()
    if not on_ac() and a.hold_gib > 0:
        sys.exit("on battery: not running a memory-pressure test (use --hold-gib 0 for a dry run without pressure)")
    os.makedirs(RESULTS, exist_ok=True)
    vpath = os.path.join(RESULTS, "exp9_victim_self.csv")
    victim = subprocess.Popen([sys.executable, "-m", "experiments.victim", "--mib", str(a.victim_mib), "--out", vpath],
                              stdout=subprocess.PIPE, text=True)
    rows, holder, reason = [], [], ""
    try:
        line = victim.stdout.readline()
        assert line.startswith("ready"), line
        vpid = int(line.split()[1])
        mon = PressureMonitor(background=BackgroundMonitor(watch=[vpid], with_frontmost=False))
        swap0 = osmem.vm_stats()["swapouts"]
        mon.sample()
        rng = np.random.default_rng(1)
        t0 = time.time()

        def tick(phase):
            time.sleep(max(0.0, 1.0 - (time.time() - tick.last)))
            tick.last = time.time()
            s = mon.sample()
            v = s.background.watched.get(vpid)
            swapped = (osmem.vm_stats()["swapouts"] - swap0) * osmem.PAGE / MiB
            rows.append({"t": time.time(), "t_rel": time.time() - t0, "phase": phase, "holder_mib": sum(x.nbytes for x in holder) / MiB,
                         "level": s.level, "compress_pps": s.compress_pps, "decompress_pps": s.decompress_pps, "swapout_mib_s": s.swapout_bps / MiB,
                         "avail_frac": s.avail_frac, "sys_score": pressure_only(s), "bg_score": s.background.score, "score": s.score,
                         "victim_pageins_s": v.pageins_per_s if v else -1, "victim_footprint_mib": v.footprint / MiB if v else -1,
                         "others_pageins_s": s.background.others_pageins_per_s, "swapped_out_mib": swapped})
            return s, swapped
        tick.last = time.time()

        def pressure_only(s):
            from mzmac.thrift.pressure import pressure_score
            return pressure_score(s.level, s.swapout_bps, s.compress_pps, s.avail_frac, decompress_pps=s.decompress_pps)

        for _ in range(a.baseline_s):
            tick("baseline")
        target = int(a.hold_gib * 1024)
        while sum(x.nbytes for x in holder) / MiB < target:
            holder.append(rng.integers(0, 255, a.step_mib * MiB, dtype=np.uint8))   # random = incompressible, like KV
            tick("ramp")
            s, swapped = tick("ramp")
            if s.level >= 4:
                reason = "critical pressure"
                break
            if swapped > a.max_swapout_mib:
                reason = f"swap-out cap ({swapped:.0f} MiB)"
                break
        for _ in range(a.hold_s):
            s, swapped = tick("hold")
            if s.level >= 4 or swapped > 2 * a.max_swapout_mib:
                reason = reason or "stopped the hold early (pressure or swap-out)"
                break
        held = sum(x.nbytes for x in holder) / MiB
        holder.clear()
        gc.collect()
        for _ in range(a.recover_s):
            tick("released")
    finally:
        holder.clear()
        victim.terminate()
    write_csv("exp9_signal.csv", rows)
    vself = {int(float(r["t"])): r for r in csv.DictReader(open(vpath))}
    print(f"held up to {held:.0f} MiB" + (f"; ramp stopped: {reason}" if reason else "") + f"; system swapped out {rows[-1]['swapped_out_mib']:.0f} MiB in total")
    print(f"{'phase':9s} {'level':>5s} {'sys score':>9s} {'bg score':>8s} {'compress pg/s':>13s} {'decomp pg/s':>11s} {'swapout MiB/s':>13s} | victim: {'pageins/s':>9s} {'p50 us':>7s} {'p99 us':>8s} {'max ms':>7s} {'slow/s':>6s} {'compressed MiB':>14s}")
    for ph in ("baseline", "ramp", "hold", "released"):
        rs = [r for r in rows if r["phase"] == ph]
        if not rs:
            continue
        vs = [vself[int(r["t"])] for r in rs if int(r["t"]) in vself]
        m = lambda k: float(np.mean([r[k] for r in rs]))
        vm = lambda k, f=np.mean: float(f([float(v[k]) for v in vs])) if vs else float("nan")
        print(f"{ph:9s} {max(r['level'] for r in rs):5d} {m('sys_score'):9.2f} {m('bg_score'):8.2f} {m('compress_pps'):13.0f} {m('decompress_pps'):11.0f} {m('swapout_mib_s'):13.2f} | "
              f"        {m('victim_pageins_s'):9.1f} {vm('p50_us', np.median):7.2f} {vm('p99_us', np.median):8.1f} {vm('max_us', np.max) / 1e3:7.2f} {vm('slow_touches'):6.1f} {vm('compressed_mib', np.max):14.0f}")


if __name__ == "__main__":
    main()
