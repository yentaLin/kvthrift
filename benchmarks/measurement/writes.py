"""SSD write accounting from a run's samples.csv (benchmarks.measurement.harness.sampler).

    uv run python -m benchmarks.measurement.writes results/<run> [results/<run> ...]

Over the sampled span (or [t0_ns, t1_ns]) of one run:
  device_write_bytes  every byte the host sent to physical disks (disk_write_bytes)
  pid_write_bytes     bytes the measured process wrote (pid_diskio_written): KV files
  swapout_bytes       Mach swapouts x page size: what the OS paged out to swap
  other_write_bytes   device - pid - swapout: other processes, logs, metadata. Can come
                      out negative: swapout pages may still be in flight at the window's
                      end, and APFS may coalesce writes; report it, do not clamp it.
Runs sampled before these columns existed (added 2026-10-29) have no device or pid columns;
for them only swapout_bytes is filled.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

PAGE = 16384


def _delta(s: pd.Series):
    s = s[s >= 0]
    return int(s.iloc[-1] - s.iloc[0]) if len(s) > 1 else None


def accounting(samples: pd.DataFrame, t0_ns: int | None = None, t1_ns: int | None = None) -> dict:
    s = samples
    if t0_ns is not None:
        s = s[s.t_ns >= t0_ns]
    if t1_ns is not None:
        s = s[s.t_ns <= t1_ns]
    out = {"seconds": (s.t_ns.iloc[-1] - s.t_ns.iloc[0]) / 1e9 if len(s) > 1 else 0.0,
           "device_write_bytes": None, "pid_write_bytes": None,
           "swapout_bytes": _delta(s["swapouts"]) * PAGE if len(s) > 1 else None,
           "other_write_bytes": None}
    if "disk_write_bytes" in s:
        out["device_write_bytes"] = _delta(s["disk_write_bytes"])
    if "pid_diskio_written" in s:
        out["pid_write_bytes"] = _delta(s["pid_diskio_written"])
    parts = (out["device_write_bytes"], out["pid_write_bytes"], out["swapout_bytes"])
    if None not in parts:
        out["other_write_bytes"] = parts[0] - parts[1] - parts[2]
    return out


def md_lines(acc: dict) -> list[str]:
    mib = lambda b: "–" if b is None else f"{b / 2**20:,.0f}"
    return ["| span s | device writes MiB | this process MiB | swapout MiB | other MiB |",
            "|---|---|---|---|---|",
            f"| {acc['seconds']:.0f} | {mib(acc['device_write_bytes'])} | "
            f"{mib(acc['pid_write_bytes'])} | {mib(acc['swapout_bytes'])} | "
            f"{mib(acc['other_write_bytes'])} |"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    args = ap.parse_args(argv)
    for run in args.runs:
        print(f"## {run.name}")
        print("\n".join(md_lines(accounting(pd.read_csv(run / "samples.csv")))))
        print()


if __name__ == "__main__":
    sys.exit(main())
