"""Per-process GPU time sampler. Runs as its own process and never imports MLX
(CLAUDE.md rule 4). No sudo.

    python -m harness.gpu_sampler --out gpu.csv --self-pid PID [--interval-s 2]

Source: `ioreg -r -c AGXDeviceUserClient -d 1`. Each Metal client of the GPU driver
reports its creating process ("IOUserClientCreator" = "pid N, name") and, per command
queue, "accumulatedGPUTime" (ns of GPU execution since the client was created). The
sampler takes a snapshot every --interval-s and writes one row per process whose GPU
time grew: gpu_share = delta GPU ns / wall ns over the interval (can exceed 1 when
queues overlap). Also logged: IOAccelerator "Device Utilization %" (system-wide; at
low GPU clocks small work reads as high utilization, so it is context only).
`self` marks --self-pid (the benchmark). ioreg costs ~15 ms per call.

Caveats: a client created and destroyed between two snapshots is invisible; GPU work
submitted through another process (e.g. an XPC service) is attributed to that process.
"""

import argparse
import csv
import re
import signal
import subprocess
import time

FIELDS = ["t_ns", "interval_s", "pid", "name", "self", "gpu_ms", "gpu_share",
          "device_util_pct"]
_CREATOR = re.compile(r'"IOUserClientCreator" = "pid (\d+), (.*)"')
_GPU_TIME = re.compile(r'"accumulatedGPUTime"=(\d+)')
_UTIL = re.compile(r'"Device Utilization %"=(\d+)')


def parse_clients(text: str) -> dict[tuple[int, str], int]:
    """{(pid, name): summed accumulatedGPUTime ns} over all clients of a process."""
    out, cur = {}, None
    for line in text.splitlines():
        m = _CREATOR.search(line)
        if m:
            cur = (int(m.group(1)), m.group(2))
            out.setdefault(cur, 0)
            continue
        if cur is not None:
            for g in _GPU_TIME.findall(line):
                out[cur] += int(g)
    return out


def parse_util(text: str) -> int | None:
    m = _UTIL.search(text)
    return int(m.group(1)) if m else None


def deltas(prev: dict, cur: dict, wall_ns: int) -> list[dict]:
    """Rows for processes whose GPU time grew; a client that vanished or whose counter
    went backwards (a new client with the same key) contributes nothing."""
    rows = []
    for key, ns in cur.items():
        d = ns - prev.get(key, ns)
        if d > 0:
            rows.append({"pid": key[0], "name": key[1], "gpu_ms": d / 1e6,
                         "gpu_share": d / wall_ns})
    return sorted(rows, key=lambda r: -r["gpu_ms"])


def _ioreg(cls: str) -> str:
    return subprocess.run(["ioreg", "-r", "-c", cls, "-d", "1"], capture_output=True,
                          text=True, timeout=10).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--self-pid", type=int, required=True)
    ap.add_argument("--interval-s", type=float, default=2.0)
    args = ap.parse_args()
    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        f.flush()
        prev, t_prev = parse_clients(_ioreg("AGXDeviceUserClient")), time.perf_counter_ns()
        while not stop:
            time.sleep(args.interval_s)
            t = time.perf_counter_ns()
            cur = parse_clients(_ioreg("AGXDeviceUserClient"))
            util = parse_util(_ioreg("IOAccelerator"))
            for r in deltas(prev, cur, t - t_prev):
                w.writerow({"t_ns": t, "interval_s": round((t - t_prev) / 1e9, 3), **r,
                            "self": int(r["pid"] == args.self_pid), "device_util_pct": util})
            w.writerow({"t_ns": t, "interval_s": round((t - t_prev) / 1e9, 3), "pid": -1,
                        "name": "(device)", "self": 0, "gpu_ms": None, "gpu_share": None,
                        "device_util_pct": util})
            f.flush()
            prev, t_prev = cur, t


if __name__ == "__main__":
    main()
