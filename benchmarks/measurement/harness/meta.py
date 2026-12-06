"""Collect run metadata for meta.json."""

import os
import platform
import subprocess
import sys
from datetime import datetime
from importlib.metadata import version

import mlx.core as mx

from benchmarks.measurement.harness.kvio import PAGE_SIZE
from benchmarks.measurement.harness.preflight import REPO_ROOT


# Explicit allowlist: only these are recorded, never the whole environment.
# MLX_* names are the ones libmlx 0.32.4 reads (strings libmlx.dylib, 2026-10-25),
# minus the distributed-only ones (MLX_HOSTFILE, MLX_MPI_LIBNAME, MLX_RANK, MLX_RING_VERBOSE).
ENV_ALLOWLIST = [
    "HF_HUB_OFFLINE", "HF_HOME", "HF_HUB_CACHE", "TRANSFORMERS_OFFLINE",
    "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS", "PYTHONHASHSEED", "TMPDIR",
    "MLX_DISABLE_COMPILE", "MLX_MAX_MB_PER_BUFFER", "MLX_MAX_OPS_PER_BUFFER",
    "MLX_METAL_FAST_SYNCH", "MLX_METAL_GPU_ARCH", "MLX_METAL_RESIDENCY_REFRESH_INTERVAL_MS",
    "MLX_RESIDENCY_DEBUG", "MLX_RESIDENCY_SET_MAX_PCT", "MLX_SDPA_BLOCKS",
    "MLX_SDPA_PAD_HEAD_DIM", "MLX_SDPA_VJP_BK", "MLX_SDPA_VJP_BLOCK", "MLX_SDPA_VJP_BQ",
    "MLX_SDPA_VJP_FALLBACK", "MLX_BFS_MAX_WIDTH", "MLX_CONV_UNFOLD_TILE_ROWS",
    "MLX_CONV_WINOGRAD", "MLX_CONV_WINOGRAD_TILE_BATCH", "MLX_CONV_WINOGRAD_WORKING_SET",
]


def env_allowlisted() -> dict:
    """Allowlisted variables; unset ones are recorded as None."""
    return {k: os.environ.get(k) for k in ENV_ALLOWLIST}


def _cmd(args) -> str:
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception as e:  # metadata must never kill a run
        return f"<error: {e}>"


def boot_time() -> int | None:
    """kern.boottime (epoch seconds). Runs with the same value share one boot: a
    'session' for the replicate analysis."""
    import re
    m = re.search(r"sec = (\d+)", _cmd(["sysctl", "-n", "kern.boottime"]))
    return int(m.group(1)) if m else None


def collect(args: dict, **extra) -> dict:
    return {
        "boot_time": boot_time(),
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
        "env": env_allowlisted(),
        **extra,
    }


def end_state() -> dict:
    """System state after the run (thermal can change during it)."""
    from benchmarks.measurement.harness import vmstat
    return {"timestamp": datetime.now().isoformat(timespec="seconds"),
            "pmset_therm": _cmd(["pmset", "-g", "therm"]), "power_source": vmstat.power_source(),
            "pressure_level": vmstat.pressure_level(), "swap": vmstat.swap_usage(),
            "vm": vmstat.vm_stats()}
