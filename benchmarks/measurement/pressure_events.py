"""Phase 3 F3: how often and how late macOS memory-pressure notifications arrive. Never imports MLX.

    uv run python -m benchmarks.measurement.pressure_events --staircase 0.5 5 12

Event source: tools/bin/pressure_events (Swift, DispatchSource memory-pressure source;
built from tools/pressure_events.swift with swiftc when missing or older than the
source). One helper per --helper-hold-mib value, each writing events_h<MiB>.csv with t_ns
on the perf_counter_ns clock; a helper with MiB > 0 first fills that much incompressible
memory, so a small and a large-footprint subscriber see the same pressure. Added
2026-10-30 after the first formal run (one small helper) received no events at all:
if only large processes get notified, the kernel targets notifications.
Ground truth: this process polls kern.memorystatus_vm_pressure_level at --poll-hz
(poll.csv). Pressure comes from a benchmarks.measurement.harness.hog staircase (same safety limits; no
critical unless --allow-critical), then --after-s with the hog released, to see the
return to normal.

Matching (match_events): every level change in the poll is a transition; it is
matched to the first event of the same level within --match-window-s after it.
latency = event - transition (negative when the event came first: the poll is coarse).
Unmatched transitions are 'missed'; events never matched are 'unsolicited'.
"""

import argparse
import csv
import os
import subprocess
import sys
import time

from benchmarks.measurement.harness import hog as hoglib
from benchmarks.measurement.harness import vmstat
from benchmarks.measurement.harness.preflight import REPO_ROOT, gate
from benchmarks.measurement.harness.runner import CsvLog, RunDir, Sampler, install_sigterm_handler

SRC = REPO_ROOT / "tools" / "pressure_events.swift"
BIN = REPO_ROOT / "tools" / "bin" / "pressure_events"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staircase", type=float, nargs=3, default=[0.5, 5.0, 12.0],
                    metavar=("STEP_GIB", "DWELL_S", "MAX_GIB"))
    ap.add_argument("--stop-after-warn-steps", type=int, default=2)
    ap.add_argument("--allow-critical", action="store_true")
    ap.add_argument("--max-swap-gb", type=float, default=8.0)
    ap.add_argument("--max-swapout-gb", type=float, default=10.0)
    ap.add_argument("--before-s", type=float, default=5.0)
    ap.add_argument("--after-s", type=float, default=30.0)
    ap.add_argument("--poll-hz", type=float, default=100.0)
    ap.add_argument("--match-window-s", type=float, default=10.0)
    ap.add_argument("--helper-hold-mib", type=int, nargs="+", default=[0, 2048],
                    help="one event helper per value, each holding that many MiB of "
                         "incompressible memory (0 = small process)")
    ap.add_argument("--sampler-hz", type=float, default=10.0)
    ap.add_argument("--name", default="phase3_f3")
    ap.add_argument("--force", action="store_true")
    return ap.parse_args()


def build_helper() -> str:
    if not BIN.exists() or BIN.stat().st_mtime < SRC.stat().st_mtime:
        BIN.parent.mkdir(exist_ok=True)
        subprocess.run(["swiftc", "-O", str(SRC), "-o", str(BIN)], check=True)
    return str(BIN)


def transitions(poll: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(t_ns, new level) at every change of level in the poll (first sample excluded)."""
    return [(t, lvl) for (_, prev), (t, lvl) in zip(poll, poll[1:]) if lvl != prev]


def match_events(trans: list[tuple[int, int]], events: list[tuple[int, int]],
                 window_s: float, lead_s: float = 0.5) -> dict:
    """Greedy in time order: each transition takes the first unused event of the same
    level in [t - lead_s, t + window_s] (lead_s: the event may precede a coarse poll)."""
    used, matched, missed = set(), [], []
    for t, lvl in trans:
        cand = [i for i, (te, le) in enumerate(events) if i not in used and le == lvl
                and t - lead_s * 1e9 <= te <= t + window_s * 1e9]
        if cand:
            i = cand[0]
            used.add(i)
            matched.append({"t_ns": t, "level": lvl, "latency_ms": (events[i][0] - t) / 1e6})
        else:
            missed.append({"t_ns": t, "level": lvl})
    unsolicited = [{"t_ns": te, "level": le} for i, (te, le) in enumerate(events) if i not in used]
    return {"matched": matched, "missed": missed, "unsolicited": unsolicited}


def main():
    from benchmarks.measurement.harness.meta import end_state  # imports MLX (versions); keep tests MLX-free
    args = parse_args()
    install_sigterm_handler()
    pre = gate([], cold=False, force=args.force)
    helper = build_helper()
    run = RunDir(args.name, pre["run_class"])
    print(f"results -> {run.path}")
    poll_log = CsvLog(run.file("poll.csv"), ["t_ns", "level"])
    period = 1.0 / args.poll_hz
    ev_files = {mib: run.file(f"events_h{mib}.csv") for mib in args.helper_hold_mib}
    procs = [subprocess.Popen([helper, path, str(mib)], stdin=subprocess.PIPE)
             for mib, path in ev_files.items()]
    try:
        with Sampler(run.file("samples.csv"), args.sampler_hz):
            deadline = time.monotonic() + 30
            while not all(os.path.exists(p) and os.path.getsize(p) >= 20 for p in ev_files.values()):
                if time.monotonic() > deadline:
                    raise RuntimeError("pressure_events helper did not start")
                time.sleep(0.05)

            def poll_until(stop):
                while not stop():
                    t = time.monotonic()
                    poll_log.write({"t_ns": time.perf_counter_ns(), "level": vmstat.pressure_level()})
                    time.sleep(max(0.0, period - (time.monotonic() - t)))

            t_before = time.monotonic() + args.before_s
            poll_until(lambda: time.monotonic() >= t_before)
            with hoglib.HogProcess(run.file("hog.csv"), staircase=args.staircase,
                                   stop_after_warn_steps=args.stop_after_warn_steps,
                                   allow_critical=args.allow_critical, max_swap_gb=args.max_swap_gb,
                                   max_swapout_gb=args.max_swapout_gb) as h:
                poll_until(lambda: h.exit_code() is not None)
                hog_exit = h.exit_code()
            t_after = time.monotonic() + args.after_s
            poll_until(lambda: time.monotonic() >= t_after)
    finally:
        poll_log.close()
        for proc in procs:
            proc.stdin.close()
        for proc in procs:
            proc.wait(timeout=10)
    poll = [(r["t_ns"], r["level"]) for r in poll_log.rows]
    trans = transitions(poll)
    minutes = (poll[-1][0] - poll[0][0]) / 60e9 if len(poll) > 1 else None
    summary = {"run_class": pre["run_class"], "hog_exit_code": hog_exit,
               "poll_samples": len(poll), "transitions": len(trans), "helpers": {},
               "end_state": end_state()}
    for mib, path in ev_files.items():
        summary["helpers"][f"hold_{mib}_mib"] = helper_summary(path, trans, minutes,
                                                               args.match_window_s)
    run.write_json("summary.json", summary)
    run.write_json("meta.json", {"args": vars(args), "preflight": pre, "helper": helper})
    print({"transitions": len(trans), "hog_exit_code": hog_exit})
    for name, h in summary["helpers"].items():
        print(name, {k: v for k, v in h.items() if k != "detail"})


def helper_summary(path: str, trans, minutes, window_s: float) -> dict:
    with open(path, newline="") as f:
        events = [(int(r["t_ns"]), int(r["level"])) for r in csv.DictReader(f) if r["level"] != "0"]
    m = match_events(trans, events, window_s)
    lat = sorted(x["latency_ms"] for x in m["matched"])
    return {"events": len(events),
            "events_per_minute": len(events) / minutes if minutes else None,
            "matched": len(m["matched"]), "missed": len(m["missed"]),
            "unsolicited": len(m["unsolicited"]),
            "latency_ms_median": lat[len(lat) // 2] if lat else None,
            "latency_ms_max": lat[-1] if lat else None, "detail": m}


if __name__ == "__main__":
    sys.exit(main())
