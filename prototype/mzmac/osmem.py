"""macOS memory counters via ctypes (no MLX import, safe to call from any thread).
Same sources as kv-profiling/harness/vmstat.py."""

import ctypes
import os
from typing import Optional

_u32, _u64 = ctypes.c_uint32, ctypes.c_uint64
_libc = ctypes.CDLL("/usr/lib/libSystem.dylib", use_errno=True)
_libc.mach_host_self.restype = _u32
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
PAGE = os.sysconf("SC_PAGE_SIZE")


class _VMStats64(ctypes.Structure):
    _fields_ = [
        ("free_count", _u32), ("active_count", _u32), ("inactive_count", _u32),
        ("wire_count", _u32), ("zero_fill_count", _u64), ("reactivations", _u64),
        ("pageins", _u64), ("pageouts", _u64), ("faults", _u64), ("cow_faults", _u64),
        ("lookups", _u64), ("hits", _u64), ("purges", _u64), ("purgeable_count", _u32),
        ("speculative_count", _u32), ("decompressions", _u64), ("compressions", _u64),
        ("swapins", _u64), ("swapouts", _u64), ("compressor_page_count", _u32),
        ("throttled_count", _u32), ("external_page_count", _u32),
        ("internal_page_count", _u32), ("total_uncompressed_pages_in_compressor", _u64),
    ]


_HOST = _libc.mach_host_self()


def vm_stats() -> dict:
    s = _VMStats64()
    count = _u32(ctypes.sizeof(s) // 4)
    if _libc.host_statistics64(_HOST, 4, ctypes.byref(s), ctypes.byref(count)) != 0:
        raise OSError("host_statistics64 failed")
    return {name: getattr(s, name) for name, _ in _VMStats64._fields_}


def _sysctl(name: str, ctype):
    val = ctype()
    size = ctypes.c_size_t(ctypes.sizeof(val))
    if _libc.sysctlbyname(name.encode(), ctypes.byref(val), ctypes.byref(size), None, 0):
        return None
    return val


def pressure_level() -> int:
    """kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical."""
    v = _sysctl("kern.memorystatus_vm_pressure_level", ctypes.c_int)
    return v.value if v is not None else -1


def total_memory() -> int:
    v = _sysctl("hw.memsize", _u64)
    return v.value if v is not None else 0


class _XswUsage(ctypes.Structure):
    _fields_ = [("total", _u64), ("avail", _u64), ("used", _u64),
                ("pagesize", _u32), ("encrypted", ctypes.c_int)]


def swap_used(*, default: Optional[int] = 0) -> Optional[int]:
    v = _sysctl("vm.swapusage", _XswUsage)
    return v.used if v is not None else default


class _RusageInfoV2(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("user_time", _u64), ("system_time", _u64),
                ("pkg_idle_wkups", _u64), ("interrupt_wkups", _u64), ("pageins", _u64),
                ("wired_size", _u64), ("resident_size", _u64), ("phys_footprint", _u64),
                ("proc_start_abstime", _u64), ("proc_exit_abstime", _u64),
                ("child_user_time", _u64), ("child_system_time", _u64),
                ("child_pkg_idle_wkups", _u64), ("child_interrupt_wkups", _u64),
                ("child_pageins", _u64), ("child_elapsed_abstime", _u64),
                ("diskio_bytesread", _u64), ("diskio_byteswritten", _u64)]


def proc_rusage(pid: int = 0) -> dict:
    info = _RusageInfoV2()
    if _libproc.proc_pid_rusage(pid or os.getpid(), 2, ctypes.byref(info)) != 0:
        return {}
    return {k: getattr(info, k) for k in ("phys_footprint", "resident_size", "pageins",
                                          "diskio_bytesread", "diskio_byteswritten")}


def footprint() -> int:
    """phys_footprint of this process (includes Metal buffers, unlike RSS)."""
    return proc_rusage().get("phys_footprint", 0)
