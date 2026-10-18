"""KV file I/O: write budget, uncached writes, page-cache residency, purge.

SSD protection (CLAUDE.md rule 3): every KV write goes through WriteBudget, and
KV files live in a temp dir that KVTempDir deletes on exit.
"""

import ctypes
import fcntl
import os
import shutil
import subprocess
import tempfile
import time

import mlx.core as mx
from mlx.utils import tree_flatten

PURGE_CMD = ["sudo", "-n", "/usr/sbin/purge"]


class WriteBudgetExceeded(RuntimeError):
    pass


class WriteBudget:
    def __init__(self, max_gb: float):
        self.max_bytes = int(max_gb * 1e9)
        self.written = 0

    def check(self, nbytes: int):
        if self.written + nbytes > self.max_bytes:
            raise WriteBudgetExceeded(
                f"writing {nbytes} B would exceed --max-write-gb "
                f"({self.written} B already written, limit {self.max_bytes} B)"
            )

    def charge(self, nbytes: int):
        self.written += nbytes
        self.check(0)


class KVTempDir:
    """Temp dir for KV files; removed on exit even on error/Ctrl-C."""

    def __enter__(self):
        self.path = tempfile.mkdtemp(prefix="kvprof_")
        # Keep Spotlight from indexing (and reading) the KV files.
        open(os.path.join(self.path, ".metadata_never_index"), "w").close()
        return self.path

    def __exit__(self, *exc):
        shutil.rmtree(self.path, ignore_errors=True)
        return False


def save_cache_uncached(path: str, cache, budget: WriteBudget, est_bytes: int) -> int:
    """Same layout as mlx_lm save_prompt_cache, but written through an F_NOCACHE fd
    and flushed with F_FULLFSYNC, so the file does not land in the page cache.
    Returns file size in bytes."""
    budget.check(est_bytes)
    cache_data = dict(tree_flatten([c.state for c in cache]))
    cache_metadata = dict(tree_flatten(
        [[c.meta_state for c in cache], {}, [type(c).__name__ for c in cache]]
    ))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        with os.fdopen(fd, "wb", buffering=0, closefd=False) as f:
            mx.save_safetensors(f, cache_data, cache_metadata)
        fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
    finally:
        os.close(fd)
    size = os.path.getsize(path)
    budget.charge(size)
    return size


# --- page-cache residency via mincore(2) -------------------------------------

_libc = ctypes.CDLL(None, use_errno=True)
_libc.mmap.restype = ctypes.c_void_p
_libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                       ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
_libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
_libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_PROT_READ, _MAP_SHARED, _MINCORE_INCORE = 0x1, 0x1, 0x1
_MAP_FAILED = ctypes.c_void_p(-1).value
PAGE_SIZE = os.sysconf("SC_PAGESIZE")


def resident_fraction(path: str) -> float:
    """Fraction of the file's pages in the unified buffer cache. mmap alone does
    not fault pages in, so this does not disturb what it measures."""
    size = os.path.getsize(path)
    npages = (size + PAGE_SIZE - 1) // PAGE_SIZE
    fd = os.open(path, os.O_RDONLY)
    try:
        addr = _libc.mmap(None, size, _PROT_READ, _MAP_SHARED, fd, 0)
        if addr in (None, _MAP_FAILED):
            raise OSError(ctypes.get_errno(), "mmap failed")
        try:
            vec = ctypes.create_string_buffer(npages)
            if _libc.mincore(addr, size, vec) != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            return sum(b & _MINCORE_INCORE for b in vec.raw) / npages
        finally:
            _libc.munmap(addr, size)
    finally:
        os.close(fd)


# --- purge ---------------------------------------------------------------------

def purge_available() -> bool:
    """True if passwordless sudo is configured for purge (sudo -n -l never prompts)."""
    r = subprocess.run(["sudo", "-n", "-l", "/usr/sbin/purge"], capture_output=True)
    return r.returncode == 0


def purge() -> float:
    """Drop the unified buffer cache. Returns wall time in ms."""
    t0 = time.perf_counter_ns()
    subprocess.run(PURGE_CMD, check=True, capture_output=True)
    return (time.perf_counter_ns() - t0) / 1e6
