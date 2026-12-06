"""macOS purgeable memory (Mach VM) for the VOLATILE KV state.

While volatile, macOS may purge a region (whole) at any time, and it does not count toward
phys_footprint.  make_nonvolatile() reports whether it survived.  Never touch a volatile region.
"""

from __future__ import annotations

import ctypes

import numpy as np

_libc = ctypes.CDLL("/usr/lib/libSystem.dylib", use_errno=True)
_TASK = ctypes.c_uint32.in_dll(_libc, "mach_task_self_").value
_libc.mach_vm_allocate.argtypes = [ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int]
_libc.mach_vm_deallocate.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64]
_libc.mach_vm_purgable_control.argtypes = [ctypes.c_uint32, ctypes.c_uint64, ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_int)]

VM_FLAGS_ANYWHERE = 0x1
VM_FLAGS_PURGABLE = 0x2
VM_PURGABLE_SET_STATE = 0
VM_PURGABLE_GET_STATE = 1
NONVOLATILE, VOLATILE, EMPTY = 0, 1, 2


class PurgeableRegion:
    __slots__ = ("addr", "nbytes", "volatile", "_freed")

    def __init__(self, nbytes: int):
        addr = ctypes.c_uint64(0)
        kr = _libc.mach_vm_allocate(_TASK, ctypes.byref(addr), nbytes, VM_FLAGS_ANYWHERE | VM_FLAGS_PURGABLE)
        if kr != 0:
            raise MemoryError(f"mach_vm_allocate({nbytes}) failed: kern_return {kr}")
        self.addr, self.nbytes, self.volatile, self._freed = addr.value, nbytes, False, False

    def array(self) -> np.ndarray:
        """uint8 view, no copy."""
        assert not self._freed and not self.volatile, "read or write of a volatile or freed region"
        return np.ctypeslib.as_array((ctypes.c_uint8 * self.nbytes).from_address(self.addr))

    def _control(self, op: int, state: int) -> int:
        s = ctypes.c_int(state)
        kr = _libc.mach_vm_purgable_control(_TASK, self.addr, op, ctypes.byref(s))
        if kr != 0:
            raise OSError(f"mach_vm_purgable_control failed: kern_return {kr}")
        return s.value

    def make_volatile(self):
        self._control(VM_PURGABLE_SET_STATE, VOLATILE)
        self.volatile = True

    def make_nonvolatile(self) -> bool:
        """True if the contents survived."""
        old = self._control(VM_PURGABLE_SET_STATE, NONVOLATILE)
        self.volatile = False
        return old != EMPTY

    def purged(self) -> bool:
        return self._control(VM_PURGABLE_GET_STATE, 0) == EMPTY

    def free(self):
        if not self._freed:
            _libc.mach_vm_deallocate(_TASK, self.addr, self.nbytes)
            self._freed = True


class FakeRegion:
    """numpy-backed stand-in with purge(), for tests."""

    __slots__ = ("buf", "nbytes", "volatile", "_purged")

    def __init__(self, nbytes: int):
        self.buf, self.nbytes, self.volatile, self._purged = np.zeros(nbytes, np.uint8), nbytes, False, False

    def array(self) -> np.ndarray:
        assert not self.volatile
        return self.buf

    def make_volatile(self):
        self.volatile = True

    def make_nonvolatile(self) -> bool:
        self.volatile = False
        kept, self._purged = not self._purged, False
        return kept

    def purged(self) -> bool:
        return self._purged

    def purge(self):
        assert self.volatile, "macOS purges only volatile regions"
        self.buf[:] = 0
        self._purged = True

    def free(self):
        self.buf = None
