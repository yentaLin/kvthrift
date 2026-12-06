"""Record the raw system memory counters every 0.25 s (experiment 1a, design section 3).

Runs as its own process and never imports MLX.  Each row holds what the engine could read in
deployment: the pressure level, every field of host_statistics64 (cumulative counters are kept
cumulative; rates are computed in the analysis), swap in use.  The victim's page-ins and
footprint are recorded too, for diagnosis only: in deployment the engine does not know which
program is the victim, so the model must not use them.

host_statistics64 is rate-limited for non-platform callers and may return the previous
reading.  On this machine reads 0.1 s apart were unchanged more than half of the time, reads
0.25 s apart never.  A row whose cumulative counters all equal the previous row's is flagged
`stale`.

    python -m benchmarks.pressure.sampler --out signals.csv [--victim-pid PID] [--interval 0.25]

Stops on SIGTERM or SIGINT, or after --duration seconds.
"""

import argparse
import csv
import signal
import time

from engine import osmem

VM_FIELDS = [name for name, _ in osmem._VMStats64._fields_]
# Counters that only grow: identical values in two reads mean the second read was not refreshed.
CUMULATIVE = ["zero_fill_count", "reactivations", "pageins", "pageouts", "faults", "cow_faults",
              "lookups", "hits", "purges", "decompressions", "compressions", "swapins", "swapouts"]
COLUMNS = (["t_mono", "t_wall", "seq", "stale", "level", "swap_used_bytes", "total_pages", "page_size"]
           + VM_FIELDS + ["victim_pageins", "victim_footprint_bytes"])


def read_row(victim_pid: int = None) -> dict:
    vm = osmem.vm_stats()
    row = {"t_mono": time.monotonic(), "t_wall": time.time(), "level": osmem.pressure_level(),
           "swap_used_bytes": osmem.swap_used(default=-1)}
    row.update(vm)
    if victim_pid:
        ru = osmem.proc_rusage(victim_pid)
        row["victim_pageins"] = ru.get("pageins", -1)
        row["victim_footprint_bytes"] = ru.get("phys_footprint", -1)
    else:
        row["victim_pageins"] = row["victim_footprint_bytes"] = -1
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.25)
    ap.add_argument("--victim-pid", type=int)
    ap.add_argument("--duration", type=float, default=float("inf"))
    a = ap.parse_args()
    if a.interval < 0.25:
        raise SystemExit("--interval below 0.25 s returns cached readings on this machine")

    stop = False

    def on_signal(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    total_pages = osmem.total_memory() // osmem.PAGE
    start = time.monotonic()
    prev = None
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        f.flush()
        print("ready", flush=True)
        seq = 0
        while not stop and time.monotonic() - start < a.duration:
            row = read_row(a.victim_pid)
            key = tuple(row[c] for c in CUMULATIVE)
            row.update(seq=seq, stale=int(prev is not None and key == prev), total_pages=total_pages,
                       page_size=osmem.PAGE)
            prev = key
            w.writerow(row)
            f.flush()
            seq += 1
            # fixed schedule: the k-th read is due at start + k * interval, so the rate does not drift
            time.sleep(max(0.0, start + seq * a.interval - time.monotonic()))


if __name__ == "__main__":
    main()
