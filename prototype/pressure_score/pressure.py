"""Pressure for the 1a control runs: memory-holding processes started and stopped on a timetable.

Each memory instance is one process that writes 256 MiB once and then holds it idle, so it uses
no CPU after the fill (design 6.1.1).  --method picks what is written:

    random     pressure_score.hog: raw PCG64 output, incompressible.  The main method.
    lfsr32     `stress-ng --vm 1 --vm-bytes 256M --vm-hang 0 --vm-method lfsr32`: compressible,
               about 2.8x on this machine (consecutive LFSR outputs are regular)
    zero-one   the same with --vm-method zero-one: compresses 3.5-5x

Measured 2026-11-27 (README run log): with lfsr32 the macOS compressor held 12.0 GB in 4.2 GB and
11.4 GB of pressure never forced a swap-out.  rand-set is refused: it repeats one random byte per
8-byte chunk and compresses well.

Shapes over the pressure window (default 60 s), n = number of instances:

    step    all n start at 0 and stay
    ramp    instance k starts at k * 50 / n; the last 10 s hold
    burst   all n start at 0, 20 and 40 s and stop 6 s later
    saw     two 30 s cycles: instance k starts at c + k * 25 / n, all stop at c + 25
    cpu     control: one `stress-ng --cpu 1` for the whole window, no memory
    none    control: nothing

Everything stops at the end of the window (PressureRunner.stop_all).
"""

import os
import signal
import subprocess
import sys
import time

import psutil

MiB = 2**20
INSTANCE_MIB = 256
SHAPES = ("step", "ramp", "burst", "saw", "cpu", "none")
METHODS = ("random", "lfsr32", "zero-one")
PROTOTYPE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def build_schedule(shape: str, n: int, window_s: float = 60.0) -> list:
    """[(seconds into the window, "start" | "stop", instance id)], sorted by time.

    Instance ids are unique per started process (a restarted slot gets a new id)."""
    if shape not in SHAPES:
        raise ValueError(f"unknown shape {shape!r}")
    if shape == "none":
        return []
    if shape == "cpu":
        return [(0.0, "start", 0)]
    if n < 1:
        raise ValueError("need at least one instance")
    scale = window_s / 60.0
    ev, nxt = [], 0

    def start(t):
        nonlocal nxt
        ev.append((t, "start", nxt))
        nxt += 1
        return nxt - 1

    if shape == "step":
        for _ in range(n):
            start(0.0)
    elif shape == "ramp":
        for k in range(n):
            start(k * 50.0 * scale / n)
    elif shape == "burst":
        for c in (0.0, 20.0, 40.0):
            ids = [start(c * scale) for _ in range(n)]
            ev += [((c + 6.0) * scale, "stop", i) for i in ids]
    elif shape == "saw":
        for c in (0.0, 30.0):
            ids = [start((c + k * 25.0 / n) * scale) for k in range(n)]
            ev += [((c + 25.0) * scale, "stop", i) for i in ids]
    order = {"stop": 0, "start": 1}          # at equal times stop first, so a slot is free again
    return sorted(ev, key=lambda e: (e[0], order[e[1]], e[2]))


class PressureRunner:
    def __init__(self, method: str = "random", shape: str = "ramp", timeout_s: float = 180.0):
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS} (rand-set compresses well; see the module docstring)")
        self.method, self.shape, self.timeout_s = method, shape, timeout_s
        self.procs = {}                       # instance id -> Popen

    def _cmd(self):
        if self.shape == "cpu":
            return ["stress-ng", "--cpu", "1", "--timeout", f"{self.timeout_s:.0f}s", "--quiet"]
        if self.method == "random":
            return [sys.executable, "-m", "pressure_score.hog", "--mib", str(INSTANCE_MIB),
                    "--timeout", f"{self.timeout_s:.0f}"]
        return ["stress-ng", "--vm", "1", "--vm-bytes", f"{INSTANCE_MIB}M", "--vm-hang", "0",
                "--vm-method", self.method, "--timeout", f"{self.timeout_s:.0f}s", "--quiet"]

    def start(self, i: int):
        # own session: stopping the group also stops stress-ng's worker children
        env = {**os.environ, "PYTHONPATH": PROTOTYPE}
        self.procs[i] = subprocess.Popen(self._cmd(), start_new_session=True, cwd=PROTOTYPE, env=env,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def stop(self, i: int):
        self.stop_many([i])

    def stop_many(self, ids, kill: bool = False, timeout_s: float = 5.0):
        """Signal every listed instance first, then wait for them together.  Stopping them one
        by one (signal, wait, next) took several seconds for 46 instances on a swapping machine,
        and swap-out kept growing meanwhile (3.5-5 GB in step and burst runs, 2026-11-27).
        kill=True sends SIGKILL: the memory comes back at once (used by the safety stop)."""
        procs = [self.procs.pop(i) for i in list(ids) if i in self.procs]
        sig = signal.SIGKILL if kill else signal.SIGTERM
        for p in procs:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + timeout_s
        for p in procs:
            try:
                p.wait(timeout=max(0.0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()

    def stop_all(self, kill: bool = False):
        self.stop_many(list(self.procs), kill=kill)

    def footprint_bytes(self) -> int:
        """phys_footprint summed over every running stress-ng process of this runner."""
        from mzmac import osmem
        total = 0
        for p in self.procs.values():
            if self.method == "random" and self.shape != "cpu":
                pids = [p.pid]                  # the hog is one process: no child scan per tick
            else:
                try:
                    pids = [p.pid] + [c.pid for c in psutil.Process(p.pid).children(recursive=True)]
                except psutil.NoSuchProcess:
                    continue
            total += sum(osmem.proc_rusage(pid).get("phys_footprint", 0) for pid in pids)
        return total

    def running(self) -> int:
        return len(self.procs)


def run_window(runner: PressureRunner, schedule: list, window_s: float, on_tick, tick_s: float = 0.25):
    """Execute `schedule` over `window_s` seconds.  on_tick(t_in_window) is called every tick_s
    and returns a reason string to abort (safety stop) or None.  Returns the abort reason or None."""
    start = time.monotonic()
    pending = list(schedule)
    k = 0
    reason = None
    try:
        while True:
            t = time.monotonic() - start
            due_stops = []
            while pending and pending[0][0] <= t:
                _, action, i = pending.pop(0)
                if action == "start":
                    runner.start(i)
                else:
                    due_stops.append(i)
            if due_stops:
                runner.stop_many(due_stops)           # a burst ends for all instances at once
            reason = on_tick(t)
            if reason:
                return reason
            if t >= window_s:
                return None
            k += 1
            time.sleep(max(0.0, start + k * tick_s - time.monotonic()))
    finally:
        runner.stop_all(kill=reason is not None)      # safety stop: SIGKILL, memory back at once
