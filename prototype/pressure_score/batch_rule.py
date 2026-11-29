"""Batch release rule for 1b: release at the watermark, or start early when TTX <= L.

Pure decision logic (no MLX, no system calls), so it can be unit-tested; llm_load.BatchController
feeds it readings and carries out the releases.  Checked only at safe points (the engine is idle and
MLX's buffer cache was just cleared): the 1a offline check (ttx_check.py) showed that avail read in
the middle of a turn swings by up to 1.5 GB with Metal's wired memory, so a trend over arbitrary
3 s windows predicts the next value worse than "no change".

At each safe point, with A = avail, own = our resident KV (MiB):

    N    = new KV of the next turn + T                 (T = transient, 0 new KV at an idle check)
    M    = A - F - R - N                               room above the line
    r    = ((A_then - A_now) - (own_now - own_then)) / gap     avail falling for reasons other than
           our own KV, between this safe point and an earlier one >= min_gap_s ago; 0 below
           r_floor (the noise of safe-point readings with no other program: p90 43 MiB/s)
    TTX  = M / r
    L    = dt_next + Q / u                             time to the next safe point + time to free one batch

    M <= 0                    "below":  release ceil(-M / Q) batches (the watermark rule)
    mode "ttx", TTX <= L      "early":  release one batch Q now, re-measure at the next safe point
    otherwise                 hold

`cannot_keep_up` is logged when r > u (the other program takes memory faster than one batch per
safe point can give back); escalation is not implemented yet.  After a release the rate history is
cleared: our resident KV drops at once while avail may rise later, and a rate across the release
would show a false external drop.
"""

import math
from dataclasses import dataclass, field


@dataclass
class BatchRule:
    mode: str                       # "watermark" or "ttx"
    total_mib: float
    floor_frac: float = 0.10
    reserve_mib: float = 1024.0
    transient_mib: float = 512.0
    batch_mib: float = 192.0
    reclaim_mibps: float = 180.0    # u: real.md 6.1 (936 MiB in 5.1 s of release calls); release_timing.py measures it
    r_floor_mibps: float = 50.0
    min_gap_s: float = 1.0
    max_gap_s: float = 30.0
    history: list = field(default_factory=list)     # (t, avail_mib, own_mib) at safe points

    def __post_init__(self):
        assert self.mode in ("watermark", "ttx")

    def rate(self, t: float, avail: float, own: float) -> float:
        """External drop rate (MiB/s) against the newest reading at least min_gap_s old."""
        old = [h for h in self.history if self.min_gap_s <= t - h[0] <= self.max_gap_s]
        if not old:
            return 0.0
        t0, a0, o0 = old[-1]
        r = ((a0 - avail) - (own - o0)) / (t - t0)
        return r if r >= self.r_floor_mibps else 0.0

    def check(self, t: float, avail: float, own: float, new_kv_mib: float, dt_next_s: float) -> dict:
        floor = self.floor_frac * self.total_mib
        need = new_kv_mib + self.transient_mib
        M = avail - floor - self.reserve_mib - need
        r = self.rate(t, avail, own)
        ttx = M / r if r > 0 else math.inf
        L = dt_next_s + self.batch_mib / self.reclaim_mibps
        self.history = [h for h in self.history if t - h[0] <= self.max_gap_s] + [(t, avail, own)]
        out = {"avail_mib": avail, "own_mib": own, "need_mib": need, "M_mib": M, "r_mibps": r,
               "ttx_s": ttx, "L_s": L, "cannot_keep_up": r > self.reclaim_mibps, "reason": "hold", "release_mib": 0.0}
        if M <= 0:
            out.update(reason="below", release_mib=math.ceil(-M / self.batch_mib) * self.batch_mib)
        elif self.mode == "ttx" and ttx <= L:
            out.update(reason="early", release_mib=self.batch_mib)
        return out

    def released(self):
        self.history = []
