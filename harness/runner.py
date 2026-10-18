"""Run directory, CSV logging, sampler process management."""

import csv
import json
import os
import signal
import subprocess
import sys
from datetime import datetime

from harness.meta import REPO_ROOT


class RunDir:
    """results/<timestamp>_<name>/ (CLAUDE.md rule 6)."""

    def __init__(self, name: str):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = REPO_ROOT / "results" / f"{ts}_{name}"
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
    """Starts harness.sampler as a separate process (CLAUDE.md rule 4)."""

    def __init__(self, out: str, hz: float):
        self.cmd = [sys.executable, "-m", "harness.sampler",
                    "--pid", str(os.getpid()), "--out", out, "--hz", str(hz)]

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, cwd=REPO_ROOT)
        return self

    def __exit__(self, *exc):
        self.proc.send_signal(signal.SIGTERM)
        try:
            self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        return False


def install_sigterm_handler():
    """Turn SIGTERM into SystemExit so `finally`/context managers clean up KV files."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
