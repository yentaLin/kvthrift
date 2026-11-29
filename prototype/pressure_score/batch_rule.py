"""Batch release rules for 1b: release at the watermark, start early when TTX <= L, or keep a
dynamic reserve (real.md 7.9-7.10).

Pure decision logic (no MLX, no system calls), so it can be unit-tested; llm_load.BatchController
feeds it readings and carries out the releases.  Checked only at safe points (the engine is idle and
MLX's buffer cache was just cleared): the 1a offline check (ttx_check.py) showed that avail read in
the middle of a turn swings by up to 1.5 GB with Metal's wired memory.

At each safe point, with A = avail, own = our resident KV (MiB):

    N    = new KV of the next turn + T                 (0 new KV at an idle check)
    T    = max(transient_mib, transient_per_token_mib * tokens of the turn's conversation): the turn's
           own temporary buffers grow with the context (formal 1b runs: p90 of the dip beyond the new
           KV was 0.23-0.29 MiB per token for prompts over 1500 tokens)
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

Levels (tiers=True, on top of any mode; real.md 7.12).  need = max(0, -M + r * H), the room
missing now plus what the other program is expected to take before the next chance to act
(uncapped), against releasable = idle, unprotected resident KV:

    level 0  nothing to do (the mode's own rule may still hold)
    level 1  need <= Q                    the mode's own rule, batch by batch
    level 2  Q < need <= releasable       release `need`, rounded to whole conversations by the
                                          controller (a conversation is finished when what would be
                                          left of it is at most one batch)
    level 3  need > releasable            release min(need, releasable + protected) of KV: the
                                          protected (most recent) conversations only as far as needed;
                                          with allow_weights, unload weight layers for what KV cannot
                                          cover (weights_mib), at most what is loaded, and not within
                                          weights_cooldown_s after the weights last came back

Unloading weights writes nothing (they are reloaded from the checkpoint, ~3.1 GB/s), unlike KV.
After level 3 the controller holds new turns until avail is back above the line by the unloaded
weights + T (resume_ok), so a returning conversation does not set off the same squeeze again.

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
    transient_per_token_mib: float = 0.0   # T grows with the conversation's length (real.md 7.12): T = max(T0, k * tokens)
    batch_mib: float = 192.0
    reclaim_mibps: float = 600.0    # u: real.md 7.7 (release_timing, 8B: 627-881 MiB/s per 192 MiB batch)
    r_floor_mibps: float = 50.0
    min_gap_s: float = 1.0
    slopes: int = 3
    max_age_s: float = 10.0         # a slope older than this no longer describes what the other program does
    tiers: bool = False             # levels 2 and 3 (see the module docstring)
    allow_weights: bool = False     # level 3 may unload weight layers
    weights_cooldown_s: float = 60.0  # after weights came back, no new unload for this long (no unload/reload loop)
    weights_blocked_until: float = -math.inf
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
              releasable_mib: float = math.inf, protected_mib: float = 0.0, weights_loaded_mib: float = 0.0,
              context_tokens: int = 0) -> dict:
        floor = self.floor_frac * self.total_mib
        transient = max(self.transient_mib, self.transient_per_token_mib * context_tokens)
        need = new_kv_mib + transient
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
               "cannot_keep_up": r > self.reclaim_mibps, "reason": "hold", "release_mib": 0.0,
               "level": 0, "need_full_mib": max(0.0, -M + r * H), "whole_conversations": False,
               "include_protected": False, "weights_mib": 0.0, "weights_blocked": False, "transient_mib": transient}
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
        if self.tiers:
            self._levels(out, t, releasable_mib, protected_mib, weights_loaded_mib)
        return out

    def _levels(self, out: dict, t: float, releasable: float, protected: float, weights_loaded: float):
        need = out["need_full_mib"]
        if need <= 0:
            return
        if need <= self.batch_mib:
            out["level"] = 1
            return                                              # the mode's own rule stands
        if need <= releasable:
            out.update(level=2, reason="level2", whole_conversations=True,
                       release_mib=max(out["release_mib"], need))
            return
        # level 3: only as much KV as is needed (protected conversations go last: they are the most
        # recently used, so the LRU release reaches them last), and weights only for what KV cannot cover
        out.update(level=3, reason="level3", include_protected=True,
                   release_mib=max(out["release_mib"], min(need, releasable + protected)))
        missing = need - releasable - protected
        out["weights_blocked"] = t < self.weights_blocked_until
        if self.allow_weights and missing > 0 and not out["weights_blocked"]:
            out["weights_mib"] = min(weights_loaded, missing)

    def weights_reloaded(self, t: float):
        """Weight layers came back (a turn needed them): hold off further unloads for a while."""
        self.weights_blocked_until = t + self.weights_cooldown_s

    def resume_ok(self, avail: float, weights_out_mib: float) -> bool:
        """After weights were unloaded: is there room to bring them back, plus T, above the line?"""
        return avail - self.floor_frac * self.total_mib - self.reserve_mib >= weights_out_mib + self.transient_mib

    def released(self):
        """Our release happened right after the newest reading: skip the interval it starts."""
        if self.history:
            self.history[-1][3] = True
