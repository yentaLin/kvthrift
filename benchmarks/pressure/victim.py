"""The victim of experiment 1a: holds memory, touches a little of it, and times every touch.

Derived from experiments/victim.py.  Changes: every touch is kept (touches.csv, written at exit),
so the analysis can compute p99 over any window (the design uses 1 s: about 400 touches); a
summary row every 0.25 s instead of every second; a choice of data.

    --data mixed    first half of every page random, rest zero (compresses about 2x, like ordinary
                    app memory; the original victim)
    --data random   every byte random (does not compress: pages go to swap instead)

Every 0.1 s it touches --touches pages chosen at random (read and write one byte) and times each
touch; most pages sit idle, as in a background app, so the OS may compress or swap them.
Touches come in batches every 0.1 s, so summary rows land about every 0.3 s; the analysis works
from touches.csv and does not depend on the row cadence.

    python -m benchmarks.pressure.victim --mib 1024 --data mixed --out-dir RUN_DIR

Idle-then-return (--cold-mib > 0, added 2026-11-28 for the real-workload runs): a second region
of --cold-mib that the steady touches never reach.  Every --cold-every-s it touches
--cold-touches random pages of it as fast as it can, like switching back to an app left alone in
the background: if macOS compressed or swapped those pages, the return is slow.  Return touches
go into touches.csv with the steady ones (so the 1 ms p99 harm rule sees them) and each return is
summarised in returns.csv.  A return stops after --cold-max-s.  With --cold-mib 0 (the default)
the victim is unchanged.

Prints "ready <pid>" once the memory is filled.  Stops on SIGTERM or SIGINT.
"""

import argparse
import csv
import os
import signal
import sys
import time

import numpy as np

from benchmarks.sim.victim import compressed_bytes
from engine import osmem

SLOW_US = 100.0          # a touch slower than this counts as slow (a resident page takes a few µs)


def fill(view: np.ndarray, data: str, rng: np.random.Generator):
    n, page = view.shape
    for i in range(0, n, 256):
        k = min(256, n - i)
        if data == "random":
            view[i:i + k] = rng.integers(0, 256, (k, page), dtype=np.uint8)
        else:
            view[i:i + k, :page // 2] = rng.integers(0, 256, (k, page // 2), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mib", type=int, default=1024)
    ap.add_argument("--data", choices=["mixed", "random"], default="mixed")
    ap.add_argument("--touches", type=int, default=40, help="pages touched every 0.1 s")
    ap.add_argument("--row-s", type=float, default=0.25, help="summary row interval")
    ap.add_argument("--cold-mib", type=int, default=0, help="idle region revisited every --cold-every-s (0: none)")
    ap.add_argument("--cold-every-s", type=float, default=10.0)
    ap.add_argument("--cold-touches", type=int, default=2000)
    ap.add_argument("--cold-max-s", type=float, default=3.0)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    stop = False

    def on_signal(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)

    page, n = osmem.PAGE, a.mib * 2**20 // osmem.PAGE
    rng = np.random.default_rng(0)
    buf = np.zeros(n * page, dtype=np.uint8)
    view = buf.reshape(n, page)
    fill(view, a.data, rng)
    n_cold = a.cold_mib * 2**20 // page
    cold = np.zeros(n_cold * page, dtype=np.uint8).reshape(n_cold, page) if n_cold else None
    if cold is not None:
        fill(cold, a.data, rng)
    returns = []
    t_touch, lat_us = [], []
    with open(os.path.join(a.out_dir, "victim.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_mono", "n_touches", "p50_us", "p99_us", "max_us", "n_slow", "slow_ms",
                    "pageins", "compressed_bytes", "footprint_bytes"])
        print("ready", os.getpid(), flush=True)
        row_start, row_lat = time.monotonic(), []
        next_return = time.monotonic() + a.cold_every_s
        while not stop:
            if cold is not None and time.monotonic() >= next_return:
                r0, lat = time.monotonic(), []
                for i in rng.integers(0, n_cold, a.cold_touches):
                    t0 = time.perf_counter_ns()
                    cold[i, 0] ^= 1
                    dt = (time.perf_counter_ns() - t0) / 1e3
                    lat.append(dt)
                    lat_us.append(dt)
                    t_touch.append(time.monotonic())
                    if time.monotonic() - r0 > a.cold_max_s or stop:
                        break
                x = np.asarray(lat)
                returns.append((r0, time.monotonic() - r0, len(x), np.median(x), np.quantile(x, 0.99), x.max(),
                                int((x > SLOW_US).sum())))
                next_return = time.monotonic() + a.cold_every_s
            for i in rng.integers(0, n, a.touches):
                t0 = time.perf_counter_ns()
                view[i, 0] ^= 1
                dt = (time.perf_counter_ns() - t0) / 1e3
                row_lat.append(dt)
                lat_us.append(dt)
                t_touch.append(time.monotonic())
            time.sleep(0.1)
            now = time.monotonic()
            if now - row_start >= a.row_s:
                x = np.asarray(row_lat)
                slow = x[x > SLOW_US]
                ru = osmem.proc_rusage()
                w.writerow([f"{now:.6f}", len(x), f"{np.median(x):.2f}", f"{np.quantile(x, 0.99):.2f}",
                            f"{x.max():.2f}", len(slow), f"{slow.sum() / 1e3:.3f}", ru.get("pageins", 0),
                            compressed_bytes(), ru.get("phys_footprint", 0)])
                f.flush()
                row_start, row_lat = now, []
    if cold is not None:
        with open(os.path.join(a.out_dir, "returns.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_mono", "duration_s", "n_touches", "p50_us", "p99_us", "max_us", "n_slow"])
            w.writerows((f"{r[0]:.6f}", f"{r[1]:.4f}", r[2], f"{r[3]:.2f}", f"{r[4]:.2f}", f"{r[5]:.2f}", r[6]) for r in returns)
    with open(os.path.join(a.out_dir, "touches.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_mono", "lat_us"])
        w.writerows((f"{t:.6f}", f"{x:.2f}") for t, x in zip(t_touch, lat_us))
    return 0


if __name__ == "__main__":
    sys.exit(main())
