"""Collect run metadata for meta.json."""

import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version

import mlx.core as mx

from harness.kvio import PAGE_SIZE
from harness.preflight import REPO_ROOT


def _cmd(args) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # metadata must never kill a run
        return f"<error: {e}>"


def collect(args: dict, **extra) -> dict:
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv,
        "args": args,
        "git_sha": _cmd(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]),
        "git_dirty": bool(_cmd(["git", "-C", str(REPO_ROOT), "status", "--porcelain"])),
        "python": sys.version,
        "mlx": mx.__version__,
        "mlx_lm": version("mlx-lm"),
        "device_info": {k: str(v) for k, v in mx.device_info().items()},
        "macos": platform.mac_ver()[0],
        "machine": platform.machine(),
        "page_size": PAGE_SIZE,
        "pmset_batt": _cmd(["pmset", "-g", "batt"]),
        "pmset_therm": _cmd(["pmset", "-g", "therm"]),
        "low_power_mode": _cmd(["pmset", "-g"]).count("lowpowermode 1") > 0,
        **extra,
    }


def end_state() -> dict:
    """System state after the run (thermal can change during it)."""
    from harness import vmstat
    return {"timestamp": datetime.now().isoformat(timespec="seconds"),
            "pmset_therm": _cmd(["pmset", "-g", "therm"]), "power_source": vmstat.power_source(),
            "pressure_level": vmstat.pressure_level(), "swap": vmstat.swap_usage(),
            "vm": vmstat.vm_stats()}
