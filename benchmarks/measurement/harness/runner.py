"""Run directory, CSV logging, sampler process management."""

import csv
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime

from benchmarks.measurement.harness.preflight import REPO_ROOT


class RunDir:
    """results/runs/measurement/<timestamp>_<name>/ (CLAUDE.md rule 6). Runs whose preflight failed
    (run_class 'forced') get a _FORCED suffix so they are never mistaken for data."""

    def __init__(self, name: str, run_class: str = "formal"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = "" if run_class == "formal" else f"_{run_class.upper()}"
        self.path = REPO_ROOT / "results" / "runs" / "measurement" / f"{ts}_{name}{suffix}"
        self.path.mkdir(parents=True, exist_ok=False)

    def file(self, name: str) -> str:
        return str(self.path / name)

    def write_json(self, name: str, obj):
        with open(self.file(name), "w") as f:
            json.dump(obj, f, indent=2, default=str)


class CsvLog:
    """Row-at-a-time CSV, flushed per row so a crash keeps everything so far."""

    def __init__(self, path: str, fields: list[str]):
        self.f = open(path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields)
        self.w.writeheader()
        self.rows: list[dict] = []

    def write(self, row: dict):
        self.w.writerow(row)
        self.f.flush()
        self.rows.append(row)

    def close(self):
        self.f.close()


class Sampler:
    """Starts benchmarks.measurement.harness.sampler as a separate process (CLAUDE.md rule 4).

    Waits for the first sample on enter and lets two more periods pass on exit, so
    every timed region inside the block has a sample on both sides (benchmarks.measurement.harness.validity)."""

    def __init__(self, out: str, hz: float):
        self.out, self.period = out, 1.0 / hz
        self.cmd = [sys.executable, "-m", "benchmarks.measurement.harness.sampler",
                    "--pid", str(os.getpid()), "--out", out, "--hz", str(hz)]

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, cwd=REPO_ROOT)
        deadline = time.monotonic() + 10
        while not self._has_sample():
            if self.proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"sampler did not start (exit code {self.proc.poll()})")
            time.sleep(0.05)
        return self

    def _has_sample(self) -> bool:
        try:
            with open(self.out) as f:
                return sum(1 for _ in f) >= 2  # header + one row
        except FileNotFoundError:
            return False

    def __exit__(self, *exc):
        time.sleep(2 * self.period)
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        return False


def install_sigterm_handler():
    """Turn SIGTERM into SystemExit so `finally`/context managers clean up KV files."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
