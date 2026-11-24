"""Sample macOS memory during an experiment without loading the inference stack."""

import argparse
import csv
import math
import time
from pathlib import Path

from mzmac import osmem


MIB = 2**20
FIELDS = (
    "policy", "round", "t", "unix_s", "pressure_level", "available_pct",
    "swap_mib", "swapout_mib_s", "compressed_mib", "footprint_mib",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--round", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pid", type=int, help="Optional inference process PID")
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--duration", type=float, help="Seconds. Omit to stop with Ctrl+C.")
    args = parser.parse_args()
    for name in ("interval", "duration", "pid"):
        value = getattr(args, name)
        if value is not None and (not math.isfinite(value) or value <= 0):
            parser.error(f"--{name} must be positive and finite")
    if not args.policy.strip() or not args.round.strip():
        parser.error("--policy and --round cannot be blank")

    total = osmem.total_memory()
    if not total:
        parser.error("Could not read macOS hw.memsize")
    with args.out.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        start = time.monotonic()
        prior = None
        print(f"Recording {args.policy}, round {args.round}: {args.out}", flush=True)
        try:
            while True:
                now = time.monotonic()
                vm = osmem.vm_stats()
                level = osmem.pressure_level()
                swap = osmem.swap_used(default=None)
                usage = osmem.proc_rusage(args.pid) if args.pid is not None else {}
                footprint = usage.get("phys_footprint")
                available = vm["free_count"] + vm["inactive_count"] + vm["speculative_count"]
                swapout = None
                if prior is not None:
                    previous_time, previous_count = prior
                    swapout = (vm["swapouts"] - previous_count) * osmem.PAGE / MIB / (now - previous_time)
                writer.writerow({
                    "policy": args.policy,
                    "round": args.round,
                    "t": round(now - start, 6),
                    "unix_s": round(time.time(), 6),
                    "pressure_level": level if level in (1, 2, 4) else None,
                    "available_pct": round(100 * available * osmem.PAGE / total, 3),
                    "swap_mib": None if swap is None else round(swap / MIB, 3),
                    "swapout_mib_s": None if swapout is None else round(swapout, 3),
                    "compressed_mib": round(vm["compressor_page_count"] * osmem.PAGE / MIB, 3),
                    "footprint_mib": None if footprint is None else round(footprint / MIB, 3),
                })
                file.flush()
                prior = now, vm["swapouts"]
                target = now + args.interval
                if args.duration is not None and target > start + args.duration:
                    break
                time.sleep(max(0, target - time.monotonic()))
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
