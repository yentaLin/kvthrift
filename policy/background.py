"""Signals from the *other* programs on the machine (the ones the engine's memory hurts).

pressure.py reads system-wide counters: they say that the machine is under pressure, not who
is paying for it.  This module looks at the other processes directly, without root:

  per process   phys_footprint, resident size and cumulative page-ins (proc_pid_rusage).
                A rising page-in count means the process is reading its own pages back from
                the compressor or from swap, i.e. it is being slowed down right now.
  frontmost app which application the user is looking at (lsappinfo).  Page-ins of that app
                are the harm the user feels; page-ins of a background daemon matter less.

BackgroundMonitor.sample() turns two consecutive readings into rates and a 0..1 harm score
that PressureMonitor can fold into its own score (see pressure.py, `background=`).

What it cannot see: processes of other users or of the system (proc_pid_rusage is refused),
and how much of a process is held by the compressor (macOS exposes that only to the process
itself).  Page-ins are therefore the main per-process harm signal.  Nothing is sent anywhere;
process names stay in this process.
"""

import ctypes
import os
import subprocess
import time
from dataclasses import dataclass, field

from engine.osmem import _RusageInfoV2, _libproc

_libproc.proc_listallpids.restype = ctypes.c_int
_libproc.proc_name.restype = ctypes.c_int


def list_pids() -> list:
    n = _libproc.proc_listallpids(None, 0)
    if n <= 0:
        return []
    buf = (ctypes.c_int * (n + 64))()
    n = _libproc.proc_listallpids(buf, ctypes.sizeof(buf))
    return [p for p in buf[:max(n, 0)] if p > 0]


def proc_name(pid: int) -> str:
    buf = ctypes.create_string_buffer(256)
    return buf.value.decode(errors="replace") if _libproc.proc_name(pid, buf, 256) > 0 else ""


def read_process(pid: int):
    """(footprint bytes, resident bytes, cumulative page-ins) or None when not permitted."""
    info = _RusageInfoV2()
    if _libproc.proc_pid_rusage(pid, 2, ctypes.byref(info)) != 0:
        return None
    return info.phys_footprint, info.resident_size, info.pageins


def frontmost_app():
    """(pid, name) of the application in front, or (None, '') if it cannot be determined."""
    try:
        asn = subprocess.run(["/usr/bin/lsappinfo", "front"], capture_output=True, text=True, timeout=2).stdout.strip()
        if not asn:
            return None, ""
        out = subprocess.run(["/usr/bin/lsappinfo", "info", "-only", "pid,name", asn],
                             capture_output=True, text=True, timeout=2).stdout
        pid, name = None, ""
        for line in out.splitlines():
            k, _, v = line.partition("=")
            if k.strip().strip('"') == "pid":
                pid = int(v.strip())
            elif k.strip().strip('"') in ("LSDisplayName", "name"):
                name = v.strip().strip('"')
        return pid, name
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, ""


@dataclass
class ProcessSample:
    pid: int
    name: str
    footprint: int
    pageins_per_s: float = 0.0


@dataclass
class BackgroundSignal:
    t: float = 0.0
    n_visible: int = 0                 # processes this user may inspect (ours excluded)
    others_footprint: int = 0          # their summed phys_footprint
    others_pageins_per_s: float = 0.0  # summed page-in rate
    front_pid: int = None
    front_name: str = ""
    front_is_self: bool = False        # the frontmost app is this engine or one of its ancestors
    front_footprint: int = 0
    front_pageins_per_s: float = 0.0
    top: list = field(default_factory=list)   # ProcessSample, largest page-in rate first, then footprint
    watched: dict = field(default_factory=dict)   # pid -> ProcessSample for the pids passed as watch=
    score: float = 0.0                 # 0..1 harm to other programs


def background_score(front_pageins_per_s: float, others_pageins_per_s: float,
                     front_hi: float = 200.0, others_hi: float = 2000.0) -> float:
    """Page-ins of the app in front count ten times as much as page-ins elsewhere.
    The two thresholds (pages per second for a score of 1) are not calibrated yet."""
    return max(min(1.0, front_pageins_per_s / front_hi), 0.6 * min(1.0, others_pageins_per_s / others_hi))


class BackgroundMonitor:
    def __init__(self, clock=time.time, top_n: int = 5, with_frontmost: bool = True, watch=()):
        self.clock, self.top_n, self.with_frontmost = clock, top_n, with_frontmost
        self.watch = set(watch)        # processes to report individually (a known victim, a client app)
        self._prev = None              # (t, {pid: pageins})
        self._self = self._ancestors()

    @staticmethod
    def _ancestors() -> set:
        """This process and its parents (the terminal or app that launched the engine)."""
        out, pid = set(), os.getpid()
        while pid > 1 and pid not in out:
            out.add(pid)
            try:
                pid = int(subprocess.run(["/bin/ps", "-o", "ppid=", "-p", str(pid)], capture_output=True,
                                         text=True, timeout=2).stdout.strip() or 0)
            except (OSError, ValueError, subprocess.SubprocessError):
                break
        return out

    def sample(self) -> BackgroundSignal:
        now, me = self.clock(), os.getpid()
        cur, rows = {}, []
        for pid in list_pids():
            if pid == me:
                continue
            r = read_process(pid)
            if r is None:
                continue
            cur[pid] = r[2]
            rows.append((pid, r[0], r[2]))
        sig = BackgroundSignal(t=now, n_visible=len(rows), others_footprint=sum(f for _, f, _ in rows))
        rates = {}
        if self._prev is not None:
            t0, prev = self._prev
            dt = max(1e-3, now - t0)
            rates = {pid: max(0, pi - prev[pid]) / dt for pid, _, pi in rows if pid in prev}
            sig.others_pageins_per_s = sum(rates.values())
        self._prev = (now, cur)
        rows.sort(key=lambda x: (-rates.get(x[0], 0.0), -x[1]))
        sig.top = [ProcessSample(pid, proc_name(pid), f, rates.get(pid, 0.0)) for pid, f, _ in rows[:self.top_n]]
        sig.watched = {pid: ProcessSample(pid, proc_name(pid), f, rates.get(pid, 0.0)) for pid, f, _ in rows if pid in self.watch}
        if self.with_frontmost:
            fpid, fname = frontmost_app()
            sig.front_pid, sig.front_name = fpid, fname
            sig.front_is_self = fpid in self._self if fpid else False
            if fpid and fpid != me:
                r = read_process(fpid)
                if r is not None:
                    sig.front_footprint = r[0]
                    sig.front_pageins_per_s = rates.get(fpid, 0.0)
        sig.score = background_score(0.0 if sig.front_is_self else sig.front_pageins_per_s, sig.others_pageins_per_s)
        return sig
