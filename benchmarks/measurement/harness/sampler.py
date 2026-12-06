"""System sampler. Runs as its own process and never imports MLX (CLAUDE.md rule 4).

    python -m benchmarks.measurement.harness.sampler --pid PID --out samples.csv [--hz 10]

Stops on SIGTERM/SIGINT or when PID exits. t_ns is perf_counter_ns (system-wide on
macOS), comparable with runs.csv timestamps.

Swap columns are the Mach swapins/swapouts page counters (benchmarks.measurement.harness.vmstat), not
psutil's sin/sout, which on macOS are file pageins/pageouts.
pid_rss excludes MLX/Metal buffers; pid_footprint (proc_pid_rusage phys_footprint)
includes them. thermal_pressure / thermal_state are the OS throttling levels
(benchmarks.measurement.harness.vmstat.thermal). pid_pageins / pid_diskio_read / pid_diskio_written are
per-process cumulative counters (proc_pid_rusage). disk_read_bytes / disk_write_bytes
are system-wide cumulative bytes to physical disks (benchmarks.measurement.harness.vmstat.disk_io): every
writer, swap included, so device writes minus the KV writer's own bytes bound what the
OS and other processes wrote.
"""

import argparse
import csv
import signal
import time

import psutil

from benchmarks.measurement.harness import vmstat

FIELDS = ["t_ns", "pid_rss", "pid_footprint", "pid_pageins", "pid_diskio_read",
          "pid_diskio_written", "disk_read_bytes", "disk_write_bytes", "vm_available", "vm_used", "wired_pages", "compressor_pages",
          "swap_used", "swapins", "swapouts", "pageins", "decompressions",
          "compressions", "pressure_level", "memorystatus_level", "on_ac",
          "thermal_pressure", "thermal_state", "cpu_pct"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pid", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    args = ap.parse_args()

    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    proc = psutil.Process(args.pid)
    period = 1.0 / args.hz
    psutil.cpu_percent(None)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        f.flush()
        while not stop:
            t = time.perf_counter_ns()
            try:
                rss = proc.memory_info().rss
            except psutil.NoSuchProcess:
                break
            pr = vmstat.proc_rusage(args.pid) or {}
            vm = psutil.virtual_memory()
            st = vmstat.vm_stats()
            w.writerow({
                "t_ns": t, "pid_rss": rss, "pid_footprint": pr.get("phys_footprint", -1),
                "pid_pageins": pr.get("pageins", -1),
                "pid_diskio_read": pr.get("diskio_bytesread", -1),
                "pid_diskio_written": pr.get("diskio_byteswritten", -1), **vmstat.disk_io(),
                "vm_available": vm.available, "vm_used": vm.used,
                "wired_pages": st["wire_count"], "compressor_pages": st["compressor_page_count"],
                "swap_used": vmstat.swap_usage()["used"], "swapins": st["swapins"],
                "swapouts": st["swapouts"], "pageins": st["pageins"],
                "decompressions": st["decompressions"], "compressions": st["compressions"],
                "pressure_level": vmstat.pressure_level(),
                "memorystatus_level": vmstat.sysctl_int("kern.memorystatus_level"),
                "on_ac": vmstat.on_ac(), **vmstat.thermal(), "cpu_pct": psutil.cpu_percent(None),
            })
            f.flush()
            time.sleep(max(0.0, period - (time.perf_counter_ns() - t) / 1e9))


if __name__ == "__main__":
    main()
