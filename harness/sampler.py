"""System sampler. Runs as its own process and never imports MLX (CLAUDE.md rule 4).

    python -m harness.sampler --pid PID --out samples.csv [--hz 10]

Stops on SIGTERM/SIGINT or when PID exits. t_ns is perf_counter_ns (system-wide on
macOS), comparable with runs.csv timestamps.
"""

import argparse
import csv
import ctypes
import signal
import time

import psutil

_libc = ctypes.CDLL(None)


def _sysctl_int(name: str) -> int:
    val = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(val))
    if _libc.sysctlbyname(name.encode(), ctypes.byref(val), ctypes.byref(size), None, 0):
        return -1
    return val.value


FIELDS = ["t_ns", "pid_rss", "vm_available", "vm_used", "vm_wired",
          "swap_used", "swap_sin", "swap_sout", "pressure_level", "cpu_pct"]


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
        while not stop:
            t = time.perf_counter_ns()
            try:
                rss = proc.memory_info().rss
            except psutil.NoSuchProcess:
                break
            vm = psutil.virtual_memory()
            sw = psutil.swap_memory()
            w.writerow({
                "t_ns": t, "pid_rss": rss, "vm_available": vm.available, "vm_used": vm.used,
                "vm_wired": getattr(vm, "wired", -1),
                "swap_used": sw.used, "swap_sin": sw.sin, "swap_sout": sw.sout,
                "pressure_level": _sysctl_int("kern.memorystatus_vm_pressure_level"),
                "cpu_pct": psutil.cpu_percent(None),
            })
            f.flush()
            time.sleep(max(0.0, period - (time.perf_counter_ns() - t) / 1e9))


if __name__ == "__main__":
    main()
