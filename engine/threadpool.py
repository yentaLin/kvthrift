"""Worker pools and layer sync.  Port of mzcache_threadpool.h and LayerSync (mzcache_core.h).

mzCache pins ALLOC / DECOMP / READ / FREE workers to specific Snapdragon cores with
sched_setaffinity.  macOS has no thread affinity, so each pool gets a QoS class instead:
restore work (READ, DECOMP) runs at USER_INITIATED (P-cores), cleanup (FREE) at BACKGROUND
(E-cores), background release work (WRITE: 8-bit compression and SSD writes, used when
KVStateManager.async_io is on) at UTILITY, below the restore path and above BACKGROUND, whose
disk I/O macOS throttles hard.  There is no ALLOC pool: MLX allocations happen on the main thread only
(workers never touch MLX; they hand back numpy buffers).
"""

import ctypes
import queue
import threading
from enum import Enum

_QOS = {"user_interactive": 0x21, "user_initiated": 0x19, "utility": 0x11, "background": 0x09}
try:
    _pthread = ctypes.CDLL("/usr/lib/libSystem.dylib")
except OSError:  # not macOS
    _pthread = None


class CoreType(Enum):
    READ = "read"
    DECOMP = "decomp"
    FREE = "free"
    WRITE = "write"


DEFAULT_CORE_CONFIGS = {  # pool -> (threads, QoS); mzCache: default_core_configs(soc)
    CoreType.READ: (2, "user_initiated"),
    CoreType.DECOMP: (2, "user_initiated"),
    CoreType.FREE: (1, "background"),
    CoreType.WRITE: (1, "utility"),
}


class ThreadPool:
    def __init__(self, configs=None):
        self.configs = dict(configs or DEFAULT_CORE_CONFIGS)
        self._queues = {ct: queue.Queue() for ct in self.configs}
        self._threads = []
        for ct, (n, qos) in self.configs.items():
            for i in range(n):
                t = threading.Thread(target=self._run, args=(ct, qos), daemon=True,
                                     name=f"engine-{ct.value}-{i}")
                t.start()
                self._threads.append(t)

    def _run(self, ct, qos):
        if _pthread is not None:
            _pthread.pthread_set_qos_class_self_np(_QOS[qos], 0)
        q = self._queues[ct]
        while True:
            job = q.get()
            if job is None:
                q.task_done()
                return
            try:
                job()
            finally:
                q.task_done()

    def enqueue(self, ct: CoreType, fn):
        self._queues[ct].put(fn)

    def wait_idle_all(self):
        for q in self._queues.values():
            q.join()

    def shutdown(self):
        for ct, (n, _) in self.configs.items():
            for _ in range(n):
                self._queues[ct].put(None)


class LayerSync:
    """Counts the restore jobs a layer still waits for.  The prefill thread blocks in
    wait() before computing that layer: this is mzCache's wait_for_layer_sync(), the hook
    that lets restoration overlap with prefill."""

    def __init__(self, remaining: int = 0):
        self._remaining = remaining
        self._lock = threading.Lock()
        self._event = threading.Event()
        self.error = None
        if remaining == 0:
            self._event.set()

    def task_done(self, error=None):
        with self._lock:
            if error is not None and self.error is None:
                self.error = error
            self._remaining -= 1
            if self._remaining <= 0:
                self._event.set()

    def wait(self):
        self._event.wait()
        if self.error is not None:
            raise self.error

    @property
    def remaining(self):
        return self._remaining
