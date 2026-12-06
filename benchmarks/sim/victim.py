"""A stand-in for another application: holds memory, uses a little of it, and times every use.

    python -m benchmarks.sim.victim --mib 1024 --out victim.csv

Holds --mib of half-random, half-zero pages (compressible about 2x, like ordinary app memory).
Every 0.1 s it touches a few pages chosen at random and times each touch; most pages therefore
sit idle, as in a background app, and the OS may compress or swap them.  Once a second it
writes one row: touch latency percentiles, its own page-ins, and how many of its bytes the
compressor holds (task_vm_info, which macOS only gives a process about itself).
"""

import argparse
import ctypes
import os
import sys
import time

import numpy as np

from engine import osmem

_u64 = ctypes.c_uint64


class _TaskVMInfo(ctypes.Structure):
    _fields_ = [("virtual_size", _u64), ("region_count", ctypes.c_int32), ("page_size", ctypes.c_int32),
                ("resident_size", _u64), ("resident_size_peak", _u64), ("device", _u64), ("device_peak", _u64),
                ("internal", _u64), ("internal_peak", _u64), ("external", _u64), ("external_peak", _u64),
                ("reusable", _u64), ("reusable_peak", _u64), ("purgeable_volatile_pmap", _u64),
                ("purgeable_volatile_resident", _u64), ("purgeable_volatile_virtual", _u64),
                ("compressed", _u64), ("compressed_peak", _u64), ("compressed_lifetime", _u64), ("phys_footprint", _u64)]


_libc = ctypes.CDLL("/usr/lib/libSystem.dylib")
_TASK = ctypes.c_uint.in_dll(_libc, "mach_task_self_").value


def compressed_bytes() -> int:
    info = _TaskVMInfo()
    count = ctypes.c_uint32(ctypes.sizeof(info) // 4)
    return info.compressed if _libc.task_info(_TASK, 22, ctypes.byref(info), ctypes.byref(count)) == 0 else -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mib", type=int, default=1024)
    ap.add_argument("--out", required=True)
    ap.add_argument("--touches", type=int, default=40, help="pages touched every 0.1 s")
    a = ap.parse_args()
    page, n = osmem.PAGE, a.mib * 2**20 // osmem.PAGE
    rng = np.random.default_rng(0)
    buf = np.zeros(n * page, dtype=np.uint8)
    view = buf.reshape(n, page)
    for i in range(0, n, 256):                       # fill: first half of every page random, rest zero
        view[i:i + 256, :page // 2] = rng.integers(0, 255, (min(256, n - i), page // 2), dtype=np.uint8)
    with open(a.out, "w") as f:
        f.write("t,p50_us,p99_us,max_us,slow_touches,pageins,compressed_mib,footprint_mib\n")
        print("ready", os.getpid(), flush=True)
        lat, t_row = [], time.time()
        while True:
            for i in rng.integers(0, n, a.touches):
                t0 = time.perf_counter_ns()
                view[i, 0] ^= 1                      # read and write one byte of the page
                lat.append((time.perf_counter_ns() - t0) / 1e3)
            time.sleep(0.1)
            if time.time() - t_row >= 1.0:
                x = np.array(lat)
                ru = osmem.proc_rusage()
                f.write(f"{time.time():.3f},{np.median(x):.2f},{np.quantile(x, 0.99):.2f},{x.max():.2f},{int((x > 100).sum())},"
                        f"{ru.get('pageins', 0)},{compressed_bytes() / 2**20:.1f},{ru.get('phys_footprint', 0) / 2**20:.1f}\n")
                f.flush()
                lat, t_row = [], time.time()


if __name__ == "__main__":
    sys.exit(main())
