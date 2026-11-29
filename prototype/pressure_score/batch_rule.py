"""Batch release rules for 1b: release at the watermark, start early when TTX <= L, or keep a
dynamic reserve (real.md 7.9-7.10).

Pure decision logic (no MLX, no system calls), so it can be unit-tested; llm_load.BatchController
feeds it readings and carries out the releases.  Checked only at safe points (the engine is idle and
MLX's buffer cache was just cleared): the 1a offline check (ttx_check.py) showed that avail read in
the middle of a turn swings by up to 1.5 GB with Metal's wired memory.

At each safe point, with A = avail, own = our resident KV (MiB):

    N    = new KV of the next turn + T                 (T = transient, 0 new KV at an idle check)
    M    = A - F - R - N                               room above the line
    r    = external drop rate (MiB/s), see below
    TTX  = M / r
    H    = dt_next + Q / u                             time to the next safe point + time to free one batch

    "watermark"  M <= 0: release ceil(-M / Q) batches
    "ttx"        as watermark; also, M > 0 and TTX <= H: release one batch Q
    "dynamic"    keep an extra reserve of min(Q, r * H): what the other program is expected to take
                 before the next chance to act, at most one batch more than the watermark asks for.
                 need = -M + min(Q, r * H); release ceil(need / Q) batches when need > 0.  With
                 r = 0 it is exactly the watermark rule; it also acts below the line, where "ttx"
                 cannot.

External drop rate.  Each safe point keeps (t, A, own).  A slope between two consecutive safe
points >= min_gap_s apart is ((A_then - A_now) - (own_now - own_then)) / gap: avail falling for
reasons other than our own KV.  r is the median of the last `slopes` such slopes, and 0 when it
is below r_floor.  An interval that starts with one of our releases is skipped (our resident KV
drops at once, avail may rise later; 7.10), but the history is kept: in the formal 1b runs
clearing it after every release left 1-7 usable checks per run (7.9).

Shortfall.  Every check also logs what the KV can still cover: the projected need max(0, r * H - M)
(uncapped) against the KV that can be released before the next safe point,
min(releasable, u * H), where releasable is our resident KV outside the running and protected
conversations.  shortfall_mib > 0 means: even releasing everything we may would not hold the line.
Logged only; nothing escalates yet.
"""

import math
from dataclasses import dataclass, field

MODES = ("watermark", "ttx", "dynamic")


@dataclass
class BatchRule:
    mode: str
    total_mib: float
    floor_frac: float = 0.10
    reserve_mib: float = 1024.0
    transient_mib: float = 512.0
    batch_mib: float = 192.0
    reclaim_mibps: float = 600.0    # u: real.md 7.7 (release_timing, 8B: 627-881 MiB/s per 192 MiB batch)
    r_floor_mibps: float = 50.0
    min_gap_s: float = 1.0
    slopes: int = 3
    max_age_s: float = 10.0         # a slope older than this no longer describes what the other program does
    history: list = field(default_factory=list)     # [t, avail_mib, own_mib, released_after]

    def __post_init__(self):
        assert self.mode in MODES

    def rate(self) -> tuple:
        """(r, number of slopes used) from the history, newest last.  Only slopes that end within
        max_age_s of the newest reading count: when the intervals since are all skipped (our own
        releases), an old ramp slope must not keep asking for more after the other program stopped."""
        s = []
        last = None
        now = self.history[-1][0] if self.history else 0.0
        for h in self.history:
            if last is not None and h[0] - last[0] >= self.min_gap_s:
                if not last[3] and now - h[0] <= self.max_age_s:
                    s.append(((last[1] - h[1]) - (h[2] - last[2])) / (h[0] - last[0]))
                last = h
            elif last is None:
                last = h
            else:
                last = [last[0], last[1], last[2], last[3] or h[3]]   # too close: keep the older point
        s = s[-self.slopes:]
        if not s:
            return 0.0, 0
        r = sorted(s)[len(s) // 2]
        return (r if r >= self.r_floor_mibps else 0.0), len(s)

    def check(self, t: float, avail: float, own: float, new_kv_mib: float, dt_next_s: float,
              releasable_mib: float = math.inf) -> dict:
        floor = self.floor_frac * self.total_mib
        need = new_kv_mib + self.transient_mib
        M = avail - floor - self.reserve_mib - need
        self.history.append([t, avail, own, False])
        self.history = self.history[-(4 * self.slopes + 4):]
        r, n = self.rate()
        ttx = M / r if r > 0 else math.inf
        H = dt_next_s + self.batch_mib / self.reclaim_mibps
        projected = max(0.0, r * H - M)
        coverable = min(releasable_mib, self.reclaim_mibps * H)
        out = {"avail_mib": avail, "own_mib": own, "need_mib": need, "M_mib": M, "r_mibps": r, "r_slopes": n,
               "ttx_s": ttx, "L_s": H, "extra_mib": 0.0, "extra_batches": 0, "base_release_mib": 0.0, "projected_need_mib": projected,
               "releasable_mib": releasable_mib, "shortfall_mib": max(0.0, projected - coverable),
               "cannot_keep_up": r > self.reclaim_mibps, "reason": "hold", "release_mib": 0.0}
        if self.mode == "dynamic":
            extra = min(self.batch_mib, r * H)
            base = math.ceil(max(0.0, -M) / self.batch_mib)
            total = math.ceil(max(0.0, -M + extra) / self.batch_mib)
            out.update(extra_mib=extra, extra_batches=total - base,   # what the trend asked for: 0 or 1 batch
                       base_release_mib=base * self.batch_mib)       # what the watermark rule alone asks for
            if total > 0:
                out.update(reason="below" if base > 0 else "dynamic", release_mib=total * self.batch_mib)
        elif M <= 0:
            out.update(reason="below", release_mib=math.ceil(-M / self.batch_mib) * self.batch_mib)
            out["base_release_mib"] = out["release_mib"]
        elif self.mode == "ttx" and ttx <= H:
            out.update(reason="early", release_mib=self.batch_mib)
        return out

    def released(self):
        """Our release happened right after the newest reading: skip the interval it starts."""
        if self.history:
            self.history[-1][3] = True
