"""P3 的程序內量測 hook；不改動 vllm／vllm-metal 原始檔或 cache 策略。"""

import functools
import importlib.abc
import importlib.machinery
import json
import os
from pathlib import Path
import re
import sys
import threading
import time


TRACE = None
LOCK = threading.Lock()
LOCAL = threading.local()
RAW_OPEN, RAW_WRITE, RAW_READV, RAW_CLOSE = os.open, os.write, os.readv, os.close
TARGETS = {"vllm.v1.kv_offload.tiering.fs.io", "vllm.v1.kv_offload.tiering.manager"}


def record(kind, **values):
    payload = {"kind": kind, "pid": os.getpid(), "monotonic_s": time.perf_counter(), **values}
    line = (json.dumps(payload) + "\n").encode()
    with LOCK:
        fd = RAW_OPEN(TRACE, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            if RAW_WRITE(fd, line) != len(line):
                raise OSError("P3 trace short write")
        finally:
            RAW_CLOSE(fd)


def file_key(path):
    path = Path(path)
    group = re.search(r"_g(\d+)$", path.parent.name)
    if not group or path.suffix != ".bin":
        raise ValueError(f"無法辨識 offload file key：{path}")
    bytes.fromhex(path.stem)
    return f"{int(group[1])}:{path.stem}"


def open_counted(path, flags, mode=0o777, *, dir_fd=None):
    fd = RAW_OPEN(path, flags, mode, dir_fd=dir_fd)
    state = getattr(LOCAL, "state", None)
    if state is not None:
        state["fds"].add(fd)
    return fd


def write_counted(fd, data):
    count = RAW_WRITE(fd, data)
    state = getattr(LOCAL, "state", None)
    if state is not None and fd in state["fds"]:
        state["written"] += count
    return count


def readv_counted(fd, buffers):
    count = RAW_READV(fd, buffers)
    state = getattr(LOCAL, "state", None)
    if state is not None and fd in state["fds"]:
        state["read"] += count
    return count


def close_counted(fd):
    try:
        return RAW_CLOSE(fd)
    finally:
        state = getattr(LOCAL, "state", None)
        if state is not None:
            state["fds"].discard(fd)


def patch_io(module):
    backend = "native_c" if module._HAS_FSIO_C else "python"
    record("fs_io_backend", backend=backend)
    for operation in ("store", "load"):
        name = "batch_" + operation + "_block"
        original = getattr(module, name)

        def make_wrapper(original, operation):
            @functools.wraps(original)
            def wrapped(paths, view, offsets, block_size, *args, **kwargs):
                paths = list(paths)
                existed = [Path(path).exists() for path in paths]
                state = {"fds": set(), "written": 0, "read": 0}
                previous = getattr(LOCAL, "state", None)
                LOCAL.state = state
                start = time.perf_counter()
                success, completed = False, 0
                try:
                    result = original(paths, view, offsets, block_size, *args, **kwargs)
                    success, completed = True, len(paths)
                    return result
                except OSError as error:
                    completed = int(getattr(error, "num_succeeded", 0))
                    raise
                finally:
                    LOCAL.state = previous
                    if operation == "store":
                        created = [path for path, old in zip(paths, existed)
                                   if not old and Path(path).is_file() and Path(path).stat().st_size == block_size]
                        keys = [file_key(path) for path in created]
                    else:
                        keys = [file_key(path) for path in paths[:completed]]
                    record("fs_io", operation=operation, backend=backend, success=success,
                           keys=keys, block_bytes=block_size,
                           completed_payload_bytes=len(keys) * block_size,
                           application_write_bytes=state["written"] if backend == "python" else None,
                           application_read_bytes=state["read"] if backend == "python" else None,
                           elapsed_s=time.perf_counter() - start)
            return wrapped

        setattr(module, name, make_wrapper(original, operation))


def patch_manager(module):
    cls = module.TieringOffloadingManager
    original = cls.complete_load

    @functools.wraps(original)
    def complete_load(self, keys, req_context):
        keys = list(keys)
        sources = self._request_load_sources.get(req_context.req_id, {})
        details = [{"key": f"{int.from_bytes(key[-4:], 'big')}:{key[:-4].hex()}",
                    "source": getattr(sources.get(key), "value", "host")} for key in keys]
        result = original(self, keys, req_context)
        # Scheduler 僅在 worker 回報完成後呼叫 complete_load。
        record("gpu_load_completed", request_id=req_context.req_id, keys=details)
        return result

    cls.complete_load = complete_load


def patch_module(name, module):
    if getattr(module, "_mac_kv_p3_patched", False):
        return
    if name.endswith(".fs.io"):
        patch_io(module)
    else:
        patch_manager(module)
    module._mac_kv_p3_patched = True
    record("module_wrapped", module=name)


class Loader:
    def __init__(self, original, name):
        self.original, self.name = original, name

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        patch_module(self.name, module)

    def __getattr__(self, name):
        return getattr(self.original, name)


class Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is not None and spec.loader is not None:
            spec.loader = Loader(spec.loader, fullname)
        return spec


def install(path):
    global TRACE
    if TRACE is not None:
        return
    TRACE = str(path)
    os.open, os.write, os.readv, os.close = open_counted, write_counted, readv_counted, close_counted
    sys.meta_path.insert(0, Finder())
    for name in TARGETS:
        if name in sys.modules:
            patch_module(name, sys.modules[name])
    record("hook_installed")
