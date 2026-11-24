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


class _TaskVMInfo(ctypes.Structure):
    """struct task_vm_info from <mach/task_info.h>, up to phys_footprint (rev 1)."""
    _fields_ = [("virtual_size", _u64), ("region_count", ctypes.c_int32),
                ("page_size", ctypes.c_int32), ("resident_size", _u64),
                ("resident_size_peak", _u64), ("device", _u64), ("device_peak", _u64),
                ("internal", _u64), ("internal_peak", _u64), ("external", _u64),
                ("external_peak", _u64), ("reusable", _u64), ("reusable_peak", _u64),
                ("purgeable_volatile_pmap", _u64), ("purgeable_volatile_resident", _u64),
                ("purgeable_volatile_virtual", _u64), ("compressed", _u64),
                ("compressed_peak", _u64), ("compressed_lifetime", _u64),
                ("phys_footprint", _u64)]


_TASK_VM_INFO = 22
_TASK_SELF = ctypes.c_uint.in_dll(_libc, "mach_task_self_").value


def task_vm_self() -> dict | None:
    """This process's own VM accounting (task_info TASK_VM_INFO; no task port of another
    process, so no root): compressed = bytes of its pages held by the compressor (the
    eviction that phys_footprint cannot show, since footprint counts compressed pages),
    internal = its anonymous pages still resident. None on failure."""
    info = _TaskVMInfo()
    count = _u32(ctypes.sizeof(info) // 4)
    if _libc.task_info(_TASK_SELF, _TASK_VM_INFO, ctypes.byref(info), ctypes.byref(count)) != 0:
        return None
    return {k: getattr(info, k) for k in ("internal", "compressed", "compressed_lifetime",
                                          "phys_footprint")}


def disk_io() -> dict:
    """Cumulative bytes read / written to physical disks since boot, summed over all
    disks (psutil reads IOKit IOBlockStorageDriver "Statistics", the same counters as
    `ioreg -c IOBlockStorageDriver`; no sudo). Counts every writer, swap included, as
    bytes the host sent to the device: SSD-internal write amplification is not in it.
    -1 when unavailable."""
    import psutil
    c = psutil.disk_io_counters(perdisk=False)
    if c is None:
        return {"disk_read_bytes": -1, "disk_write_bytes": -1}
    return {"disk_read_bytes": c.read_bytes, "disk_write_bytes": c.write_bytes}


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


class _RusageInfoV2(ctypes.Structure):
    """struct rusage_info_v2 from <sys/resource.h>."""
    _fields_ = [("uuid", ctypes.c_uint8 * 16), ("user_time", _u64), ("system_time", _u64),
                ("pkg_idle_wkups", _u64), ("interrupt_wkups", _u64), ("pageins", _u64),
                ("wired_size", _u64), ("resident_size", _u64), ("phys_footprint", _u64),
                ("proc_start_abstime", _u64), ("proc_exit_abstime", _u64),
                ("child_user_time", _u64), ("child_system_time", _u64),
                ("child_pkg_idle_wkups", _u64), ("child_interrupt_wkups", _u64),
                ("child_pageins", _u64), ("child_elapsed_abstime", _u64),
                ("diskio_bytesread", _u64), ("diskio_byteswritten", _u64)]


_RUSAGE_INFO_V2 = 2
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)


def proc_rusage(pid: int) -> dict | None:
    """Per-process phys_footprint (includes Metal/GPU allocations, unlike RSS),
    resident size, pageins and disk bytes read/written; None if unavailable."""
    info = _RusageInfoV2()
    if _libproc.proc_pid_rusage(pid, _RUSAGE_INFO_V2, ctypes.byref(info)) != 0:
        return None
    return {k: getattr(info, k) for k in ("phys_footprint", "resident_size", "pageins",
                                          "diskio_bytesread", "diskio_byteswritten",
                                          "wired_size")}


# Thermal state. Two system signals, both cheap (~us after the first call), read
# outside timed regions. Neither is a temperature; both are the OS's own throttling
# levels, which is what changes GPU/CPU clocks.
#   thermal_pressure  notify key com.apple.system.thermalpressurelevel (<OSThermalNotification.h>):
#                     0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping
#   thermal_state     NSProcessInfo.thermalState: 0 nominal, 1 fair, 2 serious, 3 critical
# -1 means the value could not be read.
_THERMAL_KEY = b"com.apple.system.thermalpressurelevel"
_therm_token = ctypes.c_int(0)
_therm_ok = _libc.notify_register_check(_THERMAL_KEY, ctypes.byref(_therm_token)) == 0

try:
    ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    _objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    _objc.objc_getClass.restype = ctypes.c_void_p
    _objc.sel_registerName.restype = ctypes.c_void_p
    _send_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", _objc))
    _send_long = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", _objc))
    _process_info = _send_ptr(_objc.objc_getClass(b"NSProcessInfo"),
                              _objc.sel_registerName(b"processInfo"))
    _sel_thermal = _objc.sel_registerName(b"thermalState")
except OSError:
    _process_info = None


def thermal_pressure() -> int:
    state = _u64(0)
    if not _therm_ok or _libc.notify_get_state(_therm_token, ctypes.byref(state)) != 0:
        return -1
    return int(state.value)


def thermal_state() -> int:
    return int(_send_long(_process_info, _sel_thermal)) if _process_info else -1


def thermal() -> dict:
    return {"thermal_pressure": thermal_pressure(), "thermal_state": thermal_state()}
