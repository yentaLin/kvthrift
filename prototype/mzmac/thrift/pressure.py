"""Pressure-aware memory budget (midterm section 3.2, RQ1).

PressureMonitor polls the OS itself, because memory-pressure notifications were not a
reliable signal in our experiments: the kernel pressure level, compression and swap-out
rates from vm_statistics64, available memory, swap in use and the engine's own footprint.
It never imports MLX, so it can run on any thread.

BudgetController turns the signal into a budget for idle KV bytes:
* score >= release_threshold for `persist` samples in a row  -> multiplicative cut, taken
  from what is actually resident (so one cut always releases something);
* score <= recovery_threshold for `recover_persist` samples  -> additive growth;
* in between                                                 -> hold (hysteresis band).
mzCache instead releases a fixed 15 or 25 percentage points per onTrimMemory callback
(policy.MzFixedStepPolicy).
"""

import time
from dataclasses import dataclass

from .. import osmem


@dataclass
class PressureSignal:
    t: float = 0.0
    level: int = 1               # 1 normal, 2 warning, 4 critical
    swapout_bps: float = 0.0
    compress_pps: float = 0.0    # pages per second entering the compressor
    avail_frac: float = 1.0      # (free + inactive + speculative) / total
    swap_used: int = 0
    footprint: int = 0
    score: float = 0.0           # 0 (idle) .. 1 (critical)


def pressure_score(level: int, swapout_bps: float, compress_pps: float, avail_frac: float,
                   swap_hi_bps: float = 8 * 2**20, compress_hi_pps: float = 20000,
                   avail_low: float = 0.08) -> float:
    by_level = {1: 0.0, 2: 0.7, 4: 1.0}.get(level, 0.0)
    by_swap = min(1.0, swapout_bps / swap_hi_bps)                 # any sustained swap-out is harm
    by_comp = 0.6 * min(1.0, compress_pps / compress_hi_pps)      # compression precedes swap
    by_avail = 0.6 * min(1.0, max(0.0, (avail_low - avail_frac) / avail_low) * 2)
    return max(by_level, by_swap, by_comp, by_avail)


class PressureMonitor:
    def __init__(self, clock=time.time):
        self.clock = clock
        self._prev = None
        self._total = osmem.total_memory() or 1

    def sample(self) -> PressureSignal:
        now, vm = self.clock(), osmem.vm_stats()
        sig = PressureSignal(t=now, level=osmem.pressure_level(), swap_used=osmem.swap_used(),
                             footprint=osmem.footprint())
        sig.avail_frac = (vm["free_count"] + vm["inactive_count"] + vm["speculative_count"]) * osmem.PAGE / self._total
        if self._prev is not None:
            t0, vm0 = self._prev
            dt = max(1e-3, now - t0)
            sig.swapout_bps = (vm["swapouts"] - vm0["swapouts"]) * osmem.PAGE / dt
            sig.compress_pps = (vm["compressions"] - vm0["compressions"]) / dt
        self._prev = (now, vm)
        sig.score = pressure_score(sig.level, sig.swapout_bps, sig.compress_pps, sig.avail_frac)
        return sig


class ScriptedMonitor:
    """Replays injected signals (tests, demos, and trace-driven evaluation)."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.next_score = 0.0
        self.next_level = 1

    def set(self, score: float = None, level: int = None):
        if level is not None:
            self.next_level = level
            if score is None:
                score = {1: 0.0, 2: 0.7, 4: 1.0}[level]
        self.next_score = score

    def sample(self) -> PressureSignal:
        return PressureSignal(t=self.clock(), level=self.next_level, score=self.next_score)


class BudgetController:
    def __init__(self, max_budget: int, min_budget: int = 0, release_threshold: float = 0.6,
                 recovery_threshold: float = 0.3, persist: int = 2, recover_persist: int = 5,
                 cut: float = 0.25, cut_critical: float = 0.5, grow_step: int = None):
        assert recovery_threshold < release_threshold
        self.max_budget, self.min_budget = max_budget, min_budget
        self.release_threshold, self.recovery_threshold = release_threshold, recovery_threshold
        self.persist, self.recover_persist = persist, recover_persist
        self.cut, self.cut_critical = cut, cut_critical
        self.grow_step = grow_step if grow_step is not None else max(1, max_budget // 8)
        self.budget = max_budget
        self._hi = self._lo = 0
        self.history = []            # (t, score, budget) for plots

    def step(self, sig: PressureSignal, resident: int) -> int:
        if sig.score >= self.release_threshold:
            self._hi, self._lo = self._hi + 1, 0
            if self._hi >= self.persist:
                frac = self.cut_critical if sig.score >= 0.95 else self.cut
                self.budget = max(self.min_budget, int(min(self.budget, resident) * (1 - frac)))
                self._hi = 0         # the next cut needs pressure to persist again
        elif sig.score <= self.recovery_threshold:
            self._lo, self._hi = self._lo + 1, 0
            if self._lo >= self.recover_persist:
                self.budget = min(self.max_budget, self.budget + self.grow_step)
                self._lo = 0
        else:
            self._hi = self._lo = 0  # inside the hysteresis band: hold
        self.history.append((sig.t, sig.score, self.budget))
        return self.budget
