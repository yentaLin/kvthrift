"""The "other app" of the 1b controller test: a program that opens while the LLM holds KV and takes
memory, either all at once (step) or at a set rate (ramp), then holds it.

    python -m pressure_score.app_load --shape ramp --mib 3072 --rate-mibps 50 --out app.csv

Memory is incompressible (raw PCG64, like hog.py), allocated in 16 MiB chunks:
    step   every chunk as fast as the generator fills it (about 1 GB/s: a 2-3 GiB step takes 2-3 s)
    ramp   chunk k is due at k * 16 / --rate-mibps seconds; a "plateau" is a ramp with a smaller
           --mib, which stops before the LLM reaches its line
Then it holds the memory until SIGTERM, or --timeout.  With --episodes N > 1 the app opens N
times: grow, hold --hold-s, free everything, stay closed --off-s (one run then gives N events to
compare, 7.10).  <out>_events.csv records each episode's start, full and free times.

While it runs, every --touch-every-s it reads and writes one byte in --touch-pages random pages
of what it holds and times each touch (as victim.py does): the cost the newly opened app pays if
its own pages were compressed or swapped.  One row per touch round in --out:
    t_mono, episode, phase (grow / hold / off), held_mib, n_touches, p50_us, p99_us, max_us, n_slow (> 1 ms)

Prints "ready <pid>" before allocating anything (run_real starts it at the moment it should open).
Uses no MLX.
"""

import argparse
import csv
import gc
import os
import signal
import sys
import time

import numpy as np

from .hog import fill_random

CHUNK_MIB = 16
PAGE = 16384
SLOW_US = 1000.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", choices=["step", "ramp"], required=True)
    ap.add_argument("--mib", type=int, required=True)
    ap.add_argument("--rate-mibps", type=float, default=50.0, help="ramp only")
    ap.add_argument("--episodes", type=int, default=1, help="open/close cycles (1: open once and hold to the end)")
    ap.add_argument("--hold-s", type=float, default=20.0, help="episodes > 1: seconds held once full")
    ap.add_argument("--off-s", type=float, default=30.0, help="episodes > 1: seconds closed between episodes")
    ap.add_argument("--close", action="store_true",
                    help="with one episode: close after --hold-s and stay closed (pressure relief, real.md 7.20)")
    ap.add_argument("--touch-every-s", type=float, default=1.0)
    ap.add_argument("--touch-pages", type=int, default=500)
    ap.add_argument("--timeout", type=float, default=900.0, help="exit on its own after this many seconds")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    stop = {"now": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(now=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(now=True))
    n_chunks = max(1, a.mib // CHUNK_MIB)
    pages_per_chunk = CHUNK_MIB * 2**20 // PAGE
    rng = np.random.default_rng(os.getpid())
    chunks = []
    start = time.monotonic()
    print("ready", os.getpid(), flush=True)
    ev = open(os.path.splitext(a.out)[0] + "_events.csv", "w", newline="")
    we = csv.writer(ev)
    we.writerow(["t_mono", "episode", "event"])
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_mono", "episode", "phase", "held_mib", "n_touches", "p50_us", "p99_us", "max_us", "n_slow"])
        next_touch = start + a.touch_every_s
        episode, phase, t_phase = 0, "grow", start
        we.writerow([f"{start:.6f}", 0, "start"])
        ev.flush()
        while not stop["now"] and time.monotonic() - start < a.timeout:
            now = time.monotonic()
            if phase == "grow":
                due = n_chunks if a.shape == "step" else min(n_chunks, int((now - t_phase) * a.rate_mibps / CHUNK_MIB) + 1)
                while len(chunks) < due and not stop["now"]:
                    buf = np.empty(CHUNK_MIB * 2**20, dtype=np.uint8)
                    fill_random(buf, seed=(os.getpid() << 20) + (episode << 12) + len(chunks))
                    chunks.append(buf.reshape(pages_per_chunk, PAGE))
                    if a.shape == "ramp":
                        break                               # one chunk per pass: touches keep their schedule
                if len(chunks) >= n_chunks:
                    phase, t_phase = "hold", time.monotonic()
                    we.writerow([f"{t_phase:.6f}", episode, "full"])
                    ev.flush()
            elif phase == "hold" and (a.episodes > 1 or a.close) and now - t_phase >= a.hold_s:
                chunks.clear()                              # the app closes: its memory goes back
                gc.collect()
                phase, t_phase = "off", time.monotonic()
                we.writerow([f"{t_phase:.6f}", episode, "free"])
                ev.flush()
            elif phase == "off" and now - t_phase >= a.off_s:
                episode += 1
                if episode >= a.episodes:
                    phase = "done"
                else:
                    phase, t_phase = "grow", time.monotonic()
                    we.writerow([f"{t_phase:.6f}", episode, "start"])
                    ev.flush()
            now = time.monotonic()
            if now >= next_touch and chunks:
                lat = []
                for c, p in zip(rng.integers(0, len(chunks), a.touch_pages), rng.integers(0, pages_per_chunk, a.touch_pages)):
                    t0 = time.perf_counter_ns()
                    chunks[c][p, 0] ^= 1
                    lat.append((time.perf_counter_ns() - t0) / 1e3)
                x = np.asarray(lat)
                w.writerow([f"{now:.6f}", episode, phase, len(chunks) * CHUNK_MIB,
                            len(x), f"{np.median(x):.2f}", f"{np.quantile(x, 0.99):.2f}", f"{x.max():.2f}",
                            int((x > SLOW_US).sum())])
                f.flush()
                next_touch = now + a.touch_every_s
            time.sleep(0.02 if phase == "grow" else 0.1)
    ev.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
