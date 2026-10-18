"""System memory / power counters via ctypes. Never imports MLX, so the sampler and
preflight can use it.

Note: psutil.swap_memory().sin/.sout on macOS are the Mach *pageins/pageouts*
(file-backed page traffic), not swap. Real swap traffic is vm_statistics64
swapins/swapouts, read here with host_statistics64 (same numbers as `vm_stat`).
"""

import ctypes
import resource

_u32, _u64 = ctypes.c_uint32, ctypes.c_uint64
_libc = ctypes.CDLL("/usr/lib/libSystem.dylib", use_errno=True)
_libc.mach_host_self.restype = _u32


class _VMStats64(ctypes.Structure):
    """struct vm_statistics64 from <mach/vm_statistics.h>."""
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


_HOST_VM_INFO64 = 4
_HOST = _libc.mach_host_self()


def vm_stats() -> dict:
    """Mach VM counters (page counts, cumulative since boot)."""
    s = _VMStats64()
    count = _u32(ctypes.sizeof(s) // 4)
    rc = _libc.host_statistics64(_HOST, _HOST_VM_INFO64, ctypes.byref(s), ctypes.byref(count))
    if rc != 0:
        raise OSError(f"host_statistics64 failed: kern_return {rc}")
    return {name: getattr(s, name) for name, _ in _VMStats64._fields_}


def sysctl_int(name: str) -> int:
    val = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(val))
    if _libc.sysctlbyname(name.encode(), ctypes.byref(val), ctypes.byref(size), None, 0):
        return -1
    return val.value


def pressure_level() -> int:
    """kern.memorystatus_vm_pressure_level: 1 normal, 2 warning, 4 critical."""
    return sysctl_int("kern.memorystatus_vm_pressure_level")


class _XswUsage(ctypes.Structure):
    """struct xsw_usage from <sys/sysctl.h> (vm.swapusage)."""
    _fields_ = [("total", _u64), ("avail", _u64), ("used", _u64),
                ("pagesize", _u32), ("encrypted", ctypes.c_int)]


def swap_usage() -> dict:
    """vm.swapusage in bytes."""
    s = _XswUsage()
    size = ctypes.c_size_t(ctypes.sizeof(s))
    if _libc.sysctlbyname(b"vm.swapusage", ctypes.byref(s), ctypes.byref(size), None, 0):
        raise OSError(ctypes.get_errno(), "sysctlbyname(vm.swapusage) failed")
    return {"total": s.total, "avail": s.avail, "used": s.used}


# --- power source (IOKit), ~160 us per call: sampler/preflight only -------------

_iokit = ctypes.CDLL("/System/Library/Frameworks/IOKit.framework/IOKit")
_cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
_iokit.IOPSCopyPowerSourcesInfo.restype = ctypes.c_void_p
_iokit.IOPSGetProvidingPowerSourceType.restype = ctypes.c_void_p
_iokit.IOPSGetProvidingPowerSourceType.argtypes = [ctypes.c_void_p]
_cf.CFStringGetCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, _u32]
_cf.CFRelease.argtypes = [ctypes.c_void_p]
_kCFStringEncodingUTF8 = 0x08000100


def power_source() -> str:
    """'AC Power', 'Battery Power', or '' if unknown."""
    blob = _iokit.IOPSCopyPowerSourcesInfo()
    if not blob:
        return ""
    try:
        s = _iokit.IOPSGetProvidingPowerSourceType(blob)
        buf = ctypes.create_string_buffer(64)
        if not s or not _cf.CFStringGetCString(s, buf, 64, _kCFStringEncodingUTF8):
            return ""
        return buf.value.decode()
    finally:
        _cf.CFRelease(blob)


def on_ac() -> int:
    """1 on AC, 0 on battery, -1 unknown."""
    src = power_source()
    return 1 if src == "AC Power" else 0 if src == "Battery Power" else -1


def proc_faults() -> tuple[int, int]:
    """(minor, major) page faults of this process (getrusage). Diagnostic only: read()
    into a user buffer causes no fault, so 0 major faults does not mean 0 file I/O."""
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return ru.ru_minflt, ru.ru_majflt
