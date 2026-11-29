"""Quick screening test: a few short paired runs back to back, no reboots, then the comparison.

    python -m pressure_score.screen --name dynamic_v1 --policies watermark dynamic -- <run_real options>

Runs run_real once per (seed, policy) in ABBA order (seed 1: A B, seed 2: B A, ...), every run
with the same options after "--", into results/screen/<UTC>_<name>/, then compare_policy on that
folder (which also writes per-episode pairs when the other app opens several times).

A screen is EXPLORATORY: no reboot between runs, so GPU speed and leftover swap differ between
runs more than in a formal round.  A run that starts with more than 1 GiB of swap in use is kept
but marked valid: false by run_real.  Only a screen that passes its pre-written criteria
(real.md) earns a formal round.  It takes longer than 2 minutes: you launch it.
"""

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOTYPE = os.path.dirname(HERE)


def order(policies, seeds):
    out = []
    for i, seed in enumerate(seeds):
        ps = policies if i % 2 == 0 else list(reversed(policies))
        out += [(seed, p) for p in ps]
    return out


def main():
    argv = sys.argv[1:]
    rest = []
    if "--" in argv:
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--policies", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--settle-s", type=float, default=30.0, help="pause between runs so memory settles")
    ap.add_argument("--out-root", default=os.path.join(HERE, "results", "screen"))
    a = ap.parse_args(argv)
    out = os.path.join(a.out_root, time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + f"_{a.name}")
    os.makedirs(out)
    with open(os.path.join(out, "screen.txt"), "w") as f:
        f.write(" ".join(sys.argv) + "\n")
    plan = order(a.policies, a.seeds)
    print(f"screen: {out}\n  order: " + ", ".join(f"{p} s{s}" for s, p in plan), flush=True)
    for i, (seed, pol) in enumerate(plan):
        print(f"[{i + 1}/{len(plan)}] {pol}, seed {seed}", flush=True)
        r = subprocess.run([sys.executable, "-m", "pressure_score.run_real", "--policy", pol, "--seed", str(seed),
                            "--out-root", out] + rest, cwd=PROTOTYPE)
        if r.returncode != 0:
            print(f"  run_real exited with {r.returncode}; continuing", flush=True)
        if i + 1 < len(plan):
            time.sleep(a.settle_s)
    subprocess.run([sys.executable, "-m", "pressure_score.compare_policy", out, "--out-root", out], cwd=PROTOTYPE)


if __name__ == "__main__":
    main()
