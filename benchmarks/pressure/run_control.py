"""One control run of experiment 1a (design section 6.3).  About 105 s.

    0-20 s     baseline: victim + sampler only
    20-80 s    pressure: stress-ng instances on the chosen shape's timetable
    80-100 s   recovery: no pressure

Run from the repository root:

    python -m benchmarks.pressure.run_control --shape ramp --method random --target-frac 1.0 \\
        --victim-mib 1024 --victim-data mixed --rep 1

Output: results/runs/pressure/<UTC time>_1a_control_<settings>/ with
    meta.json      settings, machine state at start and end, commit, abort reason, validity
    signals.csv    sampler rows (raw counters every 0.25 s)
    victim.csv     victim summary rows;  touches.csv  every touch
    pressure.csv   every 0.25 s of the pressure window: running instances, their footprint
    phases.csv     when each phase started

Pressure total = target-frac x memory available (free + inactive) just before the window, in
256 MiB instances.  Safety: the window stops early when the level reaches critical, when the
system has swapped out more than --max-swapout-mib since the sampler's first row (cumulative
swap-out counter: every page written to the SSD counts, even if it was read back since), or when
the sampler has written no row for 2 s (the check would be blind).  The counter is read from the
sampler's rows, so the sampler stays the only caller of host_statistics64.  Runs started with more than
--valid-swap-gib of swap in use are kept but marked valid: false (design 6.2).  No KV is written.
"""

import argparse
import csv
import json
import os
import shutil
import signal
import subprocess
import sys
import time

from engine import osmem
from policy.pressure import available_pages

from .pressure import INSTANCE_MIB, METHODS, SHAPES, PressureRunner, build_schedule, run_window

HERE = os.path.dirname(os.path.abspath(__file__))
from benchmarks.paths import ROOT, RUNS
MiB = 2**20
MAX_INSTANCES = 48            # 12 GiB: never ask for more than the machine has


def disk_bytes_written() -> int:
    """Bytes written to all disks since boot (IOBlockStorageDriver statistics; no sudo).  Includes swap and
    every other process, so it is an upper bound to check the engine's own SSD-write counter against
    (the midterm's NVMe "data units written" check).  -1 if unavailable."""
    import re
    import subprocess
    try:
        out = subprocess.run(["ioreg", "-c", "IOBlockStorageDriver", "-r", "-w0"], capture_output=True,
                             text=True, timeout=5).stdout
        return sum(int(x) for x in re.findall(r'"Bytes \(Write\)"=(\d+)', out))
    except Exception:
        return -1


def machine_state() -> dict:
    vm = osmem.vm_stats()
    page = osmem.PAGE
    return {"t_wall": time.time(), "pressure_level": osmem.pressure_level(),
            "swap_used_mib": osmem.swap_used(default=-1) / MiB,
            "free_mib": vm["free_count"] * page / MiB, "inactive_mib": vm["inactive_count"] * page / MiB,
            "speculative_mib": vm["speculative_count"] * page / MiB,
            "available_mib": available_pages(vm) * page / MiB,
            "compressor_mib": vm["compressor_page_count"] * page / MiB,
            "swapouts": vm["swapouts"], "disk_bytes_written": disk_bytes_written()}


class SamplerTail:
    """Reads the rows the sampler appends to signals.csv, so the safety check can use the
    cumulative swap-out counter without a second caller of host_statistics64."""

    def __init__(self, path: str):
        self.path, self.pos, self.header = path, 0, None
        self.first = self.last = None          # first and latest complete row (dicts)
        self.last_seen = time.monotonic()

    def poll(self):
        # binary: text mode turns the csv module's \r\n into \n, and the offset then drifts
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            chunk = f.read()
        lines = chunk.split(b"\n")
        complete, rest = lines[:-1], lines[-1]  # the last piece may be a row still being written
        self.pos += len(chunk) - len(rest)
        for raw in complete:
            line = raw.decode().rstrip("\r")
            if not line:
                continue
            if self.header is None:
                self.header = line.split(",")
                continue
            row = dict(zip(self.header, line.split(",")))
            self.first = self.first or row
            self.last = row
            self.last_seen = time.monotonic()
        return self.last

    def swapped_out_mib(self) -> float:
        if self.first is None:
            return 0.0
        pages = int(self.last["swapouts"]) - int(self.first["swapouts"])
        return pages * int(self.last["page_size"]) / MiB

    def silent_s(self) -> float:
        return time.monotonic() - self.last_seen


def on_ac() -> bool:
    out = subprocess.run(["/usr/bin/pmset", "-g", "batt"], capture_output=True, text=True).stdout
    return "AC Power" in out


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def wait_ready(proc: subprocess.Popen, what: str, timeout_s: float = 90.0) -> str:
    start = time.monotonic()
    while time.monotonic() - start < timeout_s:
        line = proc.stdout.readline()
        if line.startswith("ready"):
            return line.strip()
        if proc.poll() is not None:
            raise RuntimeError(f"{what} exited before it was ready (code {proc.returncode})")
    raise RuntimeError(f"{what} not ready after {timeout_s:.0f} s")


def stop_child(proc: subprocess.Popen, timeout_s: float = 20.0):
    if proc is None or proc.poll() is not None:
        return
    proc.send_signal(signal.SIGTERM)
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--shape", choices=SHAPES, required=True)
    ap.add_argument("--method", choices=METHODS, default="random")
    ap.add_argument("--target-frac", type=float, default=1.0)
    ap.add_argument("--victim-mib", type=int, default=1024)
    ap.add_argument("--victim-data", choices=["mixed", "random"], default="mixed")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--block", type=int, default=None, help="confirmation block (run_batch --plan confirm)")
    ap.add_argument("--position", type=int, default=None, help="place in the block, 1 = first after the reboot")
    ap.add_argument("--baseline-s", type=float, default=20.0)
    ap.add_argument("--window-s", type=float, default=60.0)
    ap.add_argument("--recovery-s", type=float, default=20.0)
    ap.add_argument("--max-swapout-mib", type=float, default=1024.0)
    ap.add_argument("--valid-swap-gib", type=float, default=1.0)
    ap.add_argument("--out-root", default=os.path.join(RUNS, "pressure"))
    ap.add_argument("--allow-battery", action="store_true")
    a = ap.parse_args()
    if a.baseline_s + a.window_s + a.recovery_s > 105:
        raise SystemExit("phases add up to more than 105 s (the 2-minute rule)")
    if not shutil.which("stress-ng") and (a.shape == "cpu" or (a.shape != "none" and a.method != "random")):
        raise SystemExit("stress-ng not found (brew install stress-ng)")
    if not a.allow_battery and not on_ac():
        raise SystemExit("not on AC power (use --allow-battery for a smoke test)")

    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    name = (f"{ts}_1a_control_{a.shape}_{a.method}_f{a.target_frac:g}"
            f"_v{a.victim_mib}{a.victim_data}_r{a.rep}")
    run = os.path.join(a.out_root, name)
    os.makedirs(run)
    start_state = machine_state()
    meta = {"name": name, "experiment": "1a_control", "settings": vars(a),
            "commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")),
            "boot": subprocess.run(["sysctl", "-n", "kern.bootsessionuuid"], capture_output=True, text=True).stdout.strip(),
            "machine": {"total_mib": osmem.total_memory() / MiB, "page_size": osmem.PAGE},
            "start_state": start_state, "instance_mib": INSTANCE_MIB,
            "valid": start_state["swap_used_mib"] <= a.valid_swap_gib * 1024,
            "invalid_reasons": [] if start_state["swap_used_mib"] <= a.valid_swap_gib * 1024
            else [f"swap in use at start {start_state['swap_used_mib']:.0f} MiB > {a.valid_swap_gib} GiB"]}
    print(f"run: {run}")
    if not meta["valid"]:
        print("warning:", meta["invalid_reasons"][0], "- the run is kept but marked valid: false")

    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    py = sys.executable
    victim = sampler = None
    phases = []
    runner = PressureRunner(method=a.method, shape=a.shape)

    def phase(label):
        phases.append({"t_mono": time.monotonic(), "phase": label})
        print(f"  {label}", flush=True)

    try:
        victim = subprocess.Popen([py, "-m", "benchmarks.pressure.victim", "--mib", str(a.victim_mib),
                                   "--data", a.victim_data, "--out-dir", run],
                                  cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
        victim_pid = int(wait_ready(victim, "victim").split()[1])
        sampler = subprocess.Popen([py, "-m", "benchmarks.pressure.sampler", "--out", os.path.join(run, "signals.csv"),
                                    "--victim-pid", str(victim_pid)],
                                   cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True)
        wait_ready(sampler, "sampler")
        meta["victim_pid"] = victim_pid

        phase("baseline")
        time.sleep(a.baseline_s)

        before = machine_state()
        n = 0
        if a.shape not in ("none", "cpu"):
            n = max(1, min(MAX_INSTANCES, round(a.target_frac * before["available_mib"] / INSTANCE_MIB)))
        schedule = build_schedule(a.shape, n, a.window_s)
        meta.update(window_state=before, n_instances=n, target_mib=n * INSTANCE_MIB, schedule=schedule)
        # host_statistics64 is left to the sampler: a second caller makes its reads stale (in the
        # first smoke run 19 of 73 sampler rows were).  The cumulative swap-out count comes from
        # the sampler's own rows.
        tail = SamplerTail(os.path.join(run, "signals.csv"))
        tail.poll()
        swap0 = start_state["swap_used_mib"]
        rows = []

        def tick(t):
            level = osmem.pressure_level()
            tail.poll()
            swapped_mib = tail.swapped_out_mib()
            rows.append({"t_mono": time.monotonic(), "t_window": t, "running": runner.running(),
                         "footprint_mib": runner.footprint_bytes() / MiB, "level": level,
                         "swapped_out_mib": swapped_mib,
                         "swap_growth_mib": osmem.swap_used(default=-1) / MiB - swap0})
            if level >= 4:
                return "critical pressure level"
            if swapped_mib > a.max_swapout_mib:
                return f"swapped out {swapped_mib:.0f} MiB > {a.max_swapout_mib:.0f} MiB since the run started"
            if tail.silent_s() > 2.0:
                return f"sampler wrote no row for {tail.silent_s():.1f} s: swap-out cannot be checked"
            return None

        phase("pressure")
        reason = run_window(runner, schedule, a.window_s, tick)
        meta["abort_reason"] = reason
        meta["abort_t_mono"] = rows[-1]["t_mono"] if reason and rows else None   # labels stop here
        if reason:
            print(f"  safety stop: {reason}")
            meta["invalid_reasons"].append(f"pressure window stopped early: {reason}")
        phase("recovery")
        time.sleep(a.recovery_s)
        phase("end")
        with open(os.path.join(run, "pressure.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["t_mono", "t_window", "running", "footprint_mib", "level", "swapped_out_mib", "swap_growth_mib"])
            w.writeheader()
            w.writerows(rows)
    finally:
        runner.stop_all()
        stop_child(sampler)
        stop_child(victim)
        with open(os.path.join(run, "phases.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["t_mono", "phase"])
            w.writeheader()
            w.writerows(phases)
        meta["end_state"] = machine_state()
        meta["complete"] = bool(phases) and phases[-1]["phase"] == "end"
        with open(os.path.join(run, "meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
    print(f"done: {run}")


if __name__ == "__main__":
    main()
