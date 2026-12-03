"""Memory-pressure load generator. Runs as its own process and never imports MLX
(CLAUDE.md rule 4).

    python -m benchmarks.measurement.harness.hog --out hog.csv --parent PID --gib 6              # ramp, then hold
    python -m benchmarks.measurement.harness.hog --out hog.csv --parent PID --staircase 0.5 5 10 # calibration

Memory is anonymous private mmap, CHUNK bytes per mapping. Every 16 KiB page holds
random bytes (one RANDOM_BLOCK reused) with a unique (chunk, page) stamp in its first
8 bytes, so pages are neither compressible nor identical. Assumption: the macOS
compressor works page by page; calibration checks it through the compressor ratio
(uncompressed_in_compressor_pages / compressor_pages in hog.csv). --payload FILE fills
the pages with that file's bytes tiled instead (the stamp is kept): a holder of KV
bytes for the compressor experiment (bench/kv_compress).

Modes: idle (pages written once, never touched again, like a background app) or
active (--touch-mib-s > 0: one byte per page rewritten round-robin while holding, so
pages the kernel compressed or swapped out must come back). In active mode every page
touch is timed (perf_counter_ns), and each tick logs touch_pages, touch_ms and the
p50 / p99 / max per-page latency in us: the victim-side latency for Phase 2 (H1).

hog.csv: one row per tick (--hz). state is ramp | hold | step | done | release.
compressed_bytes / internal_bytes are the hog's own task_vm_info: how much of its
memory the compressor holds, and how much is still resident (footprint cannot tell:
it counts compressed pages too).
Safety, checked every tick; the first trigger releases all memory, writes the reason
and exits with status 3:
  critical   pressure level 4 for longer than CRITICAL_GRACE_S (unless --allow-critical)
  swap_used  swap used > --max-swap-gb
  swapout    swapout bytes since the hog started > --max-swapout-gb (SSD protection:
             swap writes are SSD writes, same spirit as --max-write-gb)
  battery    running on battery
  parent     the parent process is gone
SIGTERM / SIGINT release the memory and exit 0.
"""

import argparse
import csv
import mmap
import os
import random
import signal
import struct
import sys
import time
from dataclasses import dataclass

from benchmarks.measurement.harness import vmstat

CHUNK = 256 * 2**20
RANDOM_BLOCK = 64 * 2**20
PAGE = os.sysconf("SC_PAGESIZE")
CRITICAL_GRACE_S = 2.0
PRESSURE_WARN, PRESSURE_CRITICAL = 2, 4
EXIT_SAFETY = 3
FIELDS = ["t_ns", "state", "target_bytes", "allocated_bytes", "touched_bytes", "footprint",
          "pressure_level", "swap_used", "swapouts_since_start_bytes", "compressor_pages",
          "uncompressed_in_compressor_pages", "pid_pageins", "compressed_bytes",
          "internal_bytes", "touch_pages", "touch_ms",
          "touch_p50_us", "touch_p99_us", "touch_max_us", "reason"]
TOUCH_FIELDS = ["touch_pages", "touch_ms", "touch_p50_us", "touch_p99_us", "touch_max_us"]


@dataclass
class Limits:
    max_swap_bytes: int
    max_swapout_bytes: int
    allow_critical: bool = False


def safety_reason(obs: dict, limits: Limits) -> str | None:
    """First safety rule broken by one observation, or None. obs keys: pressure_level,
    critical_for_s, swap_used, swapouts_bytes, on_ac, parent_alive. Pure, for tests."""
    if not obs["parent_alive"]:
        return "parent"
    if obs["on_ac"] == 0:
        return "battery"
    if (not limits.allow_critical and obs["pressure_level"] == PRESSURE_CRITICAL
            and obs["critical_for_s"] > CRITICAL_GRACE_S):
        return "critical"
    if obs["swap_used"] > limits.max_swap_bytes:
        return "swap_used"
    if obs["swapouts_bytes"] > limits.max_swapout_bytes:
        return "swapout"
    return None


def staircase_targets(step_gib: float, max_gib: float) -> list[int]:
    """Byte targets step, 2*step, ... <= max (page-aligned)."""
    n = int(max_gib / step_gib + 1e-9)
    return [_page_align(int(k * step_gib * 2**30)) for k in range(1, n + 1)]


def _page_align(nbytes: int) -> int:
    return (nbytes + PAGE - 1) // PAGE * PAGE


class Memory:
    """Anonymous mappings filled with incompressible, unique pages, or with the bytes of
    a payload file tiled over them (--payload; the per-page stamp is kept)."""

    def __init__(self, payload: bytes | None = None):
        self.maps: list[mmap.mmap] = []
        self.allocated = 0
        self.touched = 0
        self._cursor = 0
        block = payload if payload else random.Random(0).randbytes(RANDOM_BLOCK)
        self._block = memoryview(block)  # slices without copies
        self.last_touch: dict = {}

    def add_chunk(self, nbytes: int):
        nbytes = _page_align(nbytes)
        m = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
        step = len(self._block)
        for off in range(0, nbytes, step):
            end = min(off + step, nbytes)
            m[off:end] = self._block[:end - off]
        idx = len(self.maps)
        for off in range(0, nbytes, PAGE):
            m[off:off + 8] = struct.pack("<II", idx, off // PAGE)
        self.maps.append(m)
        self.allocated += nbytes

    def touch(self, nbytes: int):
        """Rewrite one byte in each of nbytes / PAGE pages, round-robin over all pages."""
        if not self.maps:
            return
        pages = [len(m) // PAGE for m in self.maps]
        total = sum(pages)
        clock = time.perf_counter_ns
        lat = []
        t_start = clock()
        for _ in range(max(1, nbytes // PAGE)):
            p = self._cursor % total
            for i, n in enumerate(pages):
                if p < n:
                    m = self.maps[i]
                    off = p * PAGE + 8
                    t = clock()
                    m[off] = (m[off] + 1) & 0xFF
                    lat.append(clock() - t)
                    break
                p -= n
            self._cursor += 1
        self.touched += len(lat) * PAGE
        lat.sort()
        self.last_touch = {
            "touch_pages": len(lat), "touch_ms": (clock() - t_start) / 1e6,
            "touch_p50_us": lat[len(lat) // 2] / 1e3,
            "touch_p99_us": lat[min(len(lat) - 1, int(len(lat) * 0.99))] / 1e3,
            "touch_max_us": lat[-1] / 1e3}

    def release(self):
        for m in self.maps:
            m.close()
        self.maps.clear()
        self.allocated = 0


class Hog:
    def __init__(self, args):
        self.args = args
        payload = None
        if args.payload:
            with open(args.payload, "rb") as fh:
                payload = fh.read()
        self.mem = Memory(payload)
        self.limits = Limits(int(args.max_swap_gb * 1e9), int(args.max_swapout_gb * 1e9),
                             args.allow_critical)
        self.period = 1.0 / args.hz
        self.swapouts0 = vmstat.vm_stats()["swapouts"]
        self.critical_since = None
        self.stop = False
        self.target = 0
        self.f = open(args.out, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS)
        self.w.writeheader()
        self.f.flush()

    def _parent_alive(self) -> bool:
        try:
            os.kill(self.args.parent, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def tick(self, state: str, reason: str = "") -> str | None:
        """Log one row; return a safety reason if a rule is broken."""
        st = vmstat.vm_stats()
        pressure = vmstat.pressure_level()
        now = time.monotonic()
        if pressure == PRESSURE_CRITICAL:
            self.critical_since = self.critical_since or now
        else:
            self.critical_since = None
        swap_used = vmstat.swap_usage()["used"]
        swapout_bytes = (st["swapouts"] - self.swapouts0) * PAGE
        pr = vmstat.proc_rusage(os.getpid()) or {}
        tv = vmstat.task_vm_self() or {}
        self.w.writerow({
            "t_ns": time.perf_counter_ns(), "state": state, "target_bytes": self.target,
            "allocated_bytes": self.mem.allocated, "touched_bytes": self.mem.touched,
            "footprint": pr.get("phys_footprint", -1), "pressure_level": pressure,
            "swap_used": swap_used, "swapouts_since_start_bytes": swapout_bytes,
            "compressor_pages": st["compressor_page_count"],
            "uncompressed_in_compressor_pages": st["total_uncompressed_pages_in_compressor"],
            "pid_pageins": pr.get("pageins", -1), "compressed_bytes": tv.get("compressed", -1),
            "internal_bytes": tv.get("internal", -1), **self.mem.last_touch, "reason": reason,
        })
        self.mem.last_touch = {}
        self.f.flush()
        return safety_reason({
            "pressure_level": pressure,
            "critical_for_s": now - self.critical_since if self.critical_since else 0.0,
            "swap_used": swap_used, "swapouts_bytes": swapout_bytes,
            "on_ac": vmstat.on_ac(), "parent_alive": self._parent_alive(),
        }, self.limits)

    def _sleep_tick(self, t_start: float):
        time.sleep(max(0.0, self.period - (time.monotonic() - t_start)))

    def ramp_to(self, target: int) -> str | None:
        """Allocate up to target at <= --ramp-gib-s, logging and checking every chunk."""
        self.target = target
        rate = self.args.ramp_gib_s * 2**30
        while self.mem.allocated < target and not self.stop:
            t = time.monotonic()
            nbytes = min(CHUNK, target - self.mem.allocated)
            self.mem.add_chunk(nbytes)
            reason = self.tick("ramp")
            if reason:
                return reason
            time.sleep(max(0.0, nbytes / rate - (time.monotonic() - t)))
        return None

    def hold(self, state: str, seconds: float | None) -> tuple[str | None, list[int]]:
        """Hold (and touch, if active) for `seconds` (None: until stopped).
        Returns (safety reason, pressure levels seen)."""
        seen = []
        t_end = None if seconds is None else time.monotonic() + seconds
        touch = int(self.args.touch_mib_s * 2**20 * self.period)
        while not self.stop and (t_end is None or time.monotonic() < t_end):
            t = time.monotonic()
            if touch:
                self.mem.touch(touch)
            reason = self.tick(state)
            seen.append(vmstat.pressure_level())
            if reason:
                return reason, seen
            self._sleep_tick(t)
        return None, seen

    def run(self) -> int:
        a = self.args
        reason = None
        if a.staircase:
            step, dwell, max_gib = a.staircase
            warn_steps = 0
            for target in staircase_targets(step, max_gib):
                reason = self.ramp_to(target)
                if reason or self.stop:
                    break
                reason, seen = self.hold("step", dwell)
                if reason or self.stop:
                    break
                if seen and all(p >= PRESSURE_WARN for p in seen):
                    warn_steps += 1
                    if warn_steps >= a.stop_after_warn_steps:
                        break
            final = "release" if reason else "done"
        else:
            reason = self.ramp_to(_page_align(int(a.gib * 2**30)))
            if not reason:
                reason, _ = self.hold("hold", None)
            final = "release"
        self.mem.release()
        self.target = 0
        self.tick(final, reason or ("stopped" if self.stop else ""))
        self.f.close()
        return EXIT_SAFETY if reason else 0


def _num(v: str):
    if v == "":
        return None
    return float(v) if any(c in v for c in ".eE") else int(v)


def read_rows(path: str) -> list[dict]:
    """hog.csv rows: numeric columns as int / float, empty as None (state/reason stay
    strings)."""
    try:
        with open(path, newline="") as f:
            return [{k: (v if k in ("state", "reason") else _num(v)) for k, v in r.items()}
                    for r in csv.DictReader(f)]
    except FileNotFoundError:
        return []


class HogProcess:
    """Bench-side controller: starts `python -m benchmarks.measurement.harness.hog` as a separate process and
    releases it on exit (SIGTERM). Mirrors runner.Sampler: on exit it first lets two hog
    ticks pass, so the last timed row still has a `hold` sample after it."""

    def __init__(self, out: str, *, gib: float | None = None, staircase=None,
                 mode: str = "idle", touch_mib_s: float = 0.0, ramp_gib_s: float = 1.0,
                 max_swap_gb: float = 8.0, max_swapout_gb: float = 10.0,
                 allow_critical: bool = False, stop_after_warn_steps: int = 2,
                 hz: float = 10.0, payload: str | None = None):
        self.out, self.period = out, 1.0 / hz
        self.cmd = [sys.executable, "-m", "benchmarks.measurement.harness.hog", "--out", out,
                    "--parent", str(os.getpid()), "--mode", mode,
                    "--touch-mib-s", str(touch_mib_s), "--ramp-gib-s", str(ramp_gib_s),
                    "--max-swap-gb", str(max_swap_gb), "--max-swapout-gb", str(max_swapout_gb),
                    "--stop-after-warn-steps", str(stop_after_warn_steps), "--hz", str(hz)]
        self.cmd += (["--gib", str(gib)] if staircase is None
                     else ["--staircase", *map(str, staircase)])
        if allow_critical:
            self.cmd.append("--allow-critical")
        if payload:
            self.cmd += ["--payload", payload]
        self.proc = None

    def __enter__(self):
        from benchmarks.measurement.harness.preflight import REPO_ROOT
        import subprocess
        self.proc = subprocess.Popen(self.cmd, cwd=REPO_ROOT)
        return self

    def last(self) -> dict | None:
        rows = read_rows(self.out)
        return rows[-1] if rows else None

    def exit_code(self):
        return self.proc.poll()

    def wait_for(self, states: tuple[str, ...], timeout_s: float) -> dict:
        """Block until the last hog.csv row is in `states`; raise if the hog exits or
        the timeout passes first."""
        deadline = time.monotonic() + timeout_s
        while True:
            row = self.last()
            if row and row["state"] in states:
                return row
            if self.proc.poll() is not None:
                row = self.last()
                raise RuntimeError(f"hog exited ({self.proc.returncode}) before {states}: "
                                   f"{row and row['reason']}")
            if time.monotonic() > deadline:
                raise TimeoutError(f"hog did not reach {states} in {timeout_s:.0f} s")
            time.sleep(0.1)

    def wait_exit(self, timeout_s: float) -> int:
        return self.proc.wait(timeout=timeout_s)

    def __exit__(self, *exc):
        if self.proc.poll() is None:
            time.sleep(2 * self.period)
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=30)
            except Exception:
                self.proc.kill()
        return False


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--parent", type=int, required=True, help="release when this PID exits")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--gib", type=float, help="ramp to this size and hold until SIGTERM")
    g.add_argument("--staircase", type=float, nargs=3, metavar=("STEP_GIB", "DWELL_S", "MAX_GIB"),
                   help="calibration: step up, dwell at each level, then release")
    ap.add_argument("--stop-after-warn-steps", type=int, default=2,
                    help="staircase: stop after this many steps held entirely at pressure >= 2")
    ap.add_argument("--mode", choices=["idle", "active"], default="idle")
    ap.add_argument("--touch-mib-s", type=float, default=0.0, help="active mode touch rate")
    ap.add_argument("--ramp-gib-s", type=float, default=1.0)
    ap.add_argument("--max-swap-gb", type=float, default=8.0)
    ap.add_argument("--max-swapout-gb", type=float, default=10.0)
    ap.add_argument("--allow-critical", action="store_true")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--payload", help="fill pages with this file's bytes, tiled (default: random)")
    args = ap.parse_args(argv)
    if args.mode == "active" and args.touch_mib_s <= 0:
        ap.error("--mode active needs --touch-mib-s > 0")
    if args.mode == "idle":
        args.touch_mib_s = 0.0
    return args


def main():
    hog = Hog(parse_args())

    def _stop(*_):
        hog.stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    sys.exit(hog.run())


if __name__ == "__main__":
    main()
