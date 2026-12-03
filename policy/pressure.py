"""Pressure-aware memory budget (midterm section 3.2, RQ1).

PressureMonitor polls the OS itself, because memory-pressure notifications were not a
reliable signal in our experiments: the kernel pressure level, compression, decompression
and swap-out rates from vm_statistics64, available memory, swap in use and the engine's own
footprint.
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

from engine import osmem


@dataclass
class PressureSignal:
    t: float = 0.0
    level: int = 1               # 1 normal, 2 warning, 4 critical
    swapout_bps: float = 0.0
    compress_pps: float = 0.0    # pages per second entering the compressor
    decompress_pps: float = 0.0  # pages per second leaving it: some program is paying to get its memory back
    avail_frac: float = 1.0      # (free + inactive) / total; free_count already includes speculative pages
    swap_used: int = 0
    footprint: int = 0
    score: float = 0.0           # 0 (idle) .. 1 (critical)
    background: object = None    # BackgroundSignal when a BackgroundMonitor is attached
    flow: float = 0.0            # 0..1, the part of the score that comes from rates (see flow_score)


def available_pages(vm: dict) -> int:
    """Pages that can be handed out without compressing or swapping: free + inactive.

    XNU reports free_count = vm_page_free_count + speculative_count (osfmk/kern/host.c,
    vm_stats), so speculative pages are already in free_count.  Until 2026-11-27 this sum also
    added speculative_count, which counted those pages twice and overstated the headroom."""
    return vm["free_count"] + vm["inactive_count"]


def flow_score(swapout_bps: float, compress_pps: float, decompress_pps: float = 0.0,
               swap_hi_bps: float = 8 * 2**20, compress_hi_pps: float = 20000,
               decompress_hi_pps: float = 8000) -> float:
    """How much memory is being squeezed *right now* (0..1): swap-out, compression and
    decompression rates.  Flows say that some program is being hurt at this moment; the
    pressure level is a state that can stay raised long after things have settled."""
    by_swap = min(1.0, swapout_bps / swap_hi_bps)                 # any sustained swap-out is harm
    by_comp = 0.6 * min(1.0, compress_pps / compress_hi_pps)      # compression precedes swap
    by_decomp = 0.8 * min(1.0, decompress_pps / decompress_hi_pps)
    return max(by_swap, by_comp, by_decomp)


def pressure_score(level: int, swapout_bps: float, compress_pps: float, avail_frac: float,
                   swap_hi_bps: float = 8 * 2**20, compress_hi_pps: float = 20000,
                   avail_low: float = 0.08, decompress_pps: float = 0.0,
                   decompress_hi_pps: float = 8000) -> float:
    """Flows decide.  Warning level alone scores 0.5, below the release threshold (the machine
    is tight but stable: releasing would cost us and help nobody); warning level together with
    a moderate flow scores at least 0.7; critical level always scores 1."""
    flow = flow_score(swapout_bps, compress_pps, decompress_pps, swap_hi_bps, compress_hi_pps, decompress_hi_pps)
    by_level = {1: 0.0, 2: 0.5, 4: 1.0}.get(level, 0.0)
    if level == 2 and flow >= 0.3:
        by_level = 0.7
    by_swap, by_comp = 0.0, flow
    by_avail = 0.6 * min(1.0, max(0.0, (avail_low - avail_frac) / avail_low) * 2)
    # Decompressions are programs paying, right now, to get their own pages back.  A victim whose
    # memory is compressed shows no page-ins (those count disk reads only), so this system-wide
    # rate is the only outside view of that harm.  8,000 pages/s (125 MiB/s) for 0.8 is a first
    # guess from one dry run (2,000-3,900 pages/s while a 256 MiB victim had p99 touches of 60 us).
    return max(by_level, by_swap, by_comp, by_avail)


class PressureMonitor:
    def __init__(self, clock=time.time, background=None):
        """background: an optional thrift.background.BackgroundMonitor.  With it, page-ins of
        the other programs (the frontmost app above all) raise the score too, so the engine
        reacts to harm it causes even when the system-wide counters still look calm."""
        self.clock = clock
        self.background = background
        self._prev = None
        self._total = osmem.total_memory() or 1

    def sample(self) -> PressureSignal:
        now, vm = self.clock(), osmem.vm_stats()
        sig = PressureSignal(t=now, level=osmem.pressure_level(), swap_used=osmem.swap_used(),
                             footprint=osmem.footprint())
        sig.avail_frac = available_pages(vm) * osmem.PAGE / self._total
        if self._prev is not None:
            t0, vm0 = self._prev
            dt = max(1e-3, now - t0)
            sig.swapout_bps = (vm["swapouts"] - vm0["swapouts"]) * osmem.PAGE / dt
            sig.compress_pps = (vm["compressions"] - vm0["compressions"]) / dt
            sig.decompress_pps = (vm["decompressions"] - vm0["decompressions"]) / dt
        self._prev = (now, vm)
        sig.flow = flow_score(sig.swapout_bps, sig.compress_pps, sig.decompress_pps)
        sig.score = pressure_score(sig.level, sig.swapout_bps, sig.compress_pps, sig.avail_frac,
                                   decompress_pps=sig.decompress_pps)
        if self.background is not None:
            sig.background = self.background.sample()
            sig.flow = max(sig.flow, sig.background.score)
            sig.score = max(sig.score, sig.background.score)
        return sig


class ScriptedMonitor:
    """Replays injected signals (tests, demos, and trace-driven evaluation)."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.next_score = 0.0
        self.next_level = 1
        self.next_flow = None
        self.on_sample = None        # optional callback(monitor) run before each sample (closed-loop tests)

    def set(self, score: float = None, level: int = None, flow: float = None):
        if level is not None:
            self.next_level = level
            if score is None:
                score = {1: 0.0, 2: 0.7, 4: 1.0}[level]
        if score is not None:
            self.next_score = score
        self.next_flow = flow

    def sample(self) -> PressureSignal:
        if self.on_sample is not None:
            self.on_sample(self)
        flow = self.next_score if self.next_flow is None else self.next_flow
        return PressureSignal(t=self.clock(), level=self.next_level, score=self.next_score, flow=flow)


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

    def step(self, sig: PressureSignal, resident: int, settling: bool = False) -> int:
        if sig.score >= self.release_threshold:
            self._hi, self._lo = self._hi + 1, 0
            if self._hi >= self.persist and resident > 0:     # nothing releasable: no cut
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


class FeedbackController:
    """Budget controller that checks whether its own releases helped.

    BudgetController cuts a fixed fraction every `persist` samples for as long as the score
    stays high.  When the pressure comes from elsewhere, our release changes nothing, the score
    stays high, and it cuts all the way down: we pay (writes, slow returns) and nobody gains.
    This controller closes the loop on the flow part of the signal:

      1. cut once, and remember the flow just before the cut;
      2. watch `observe` samples; the cut was effective if the mean flow fell by at least
         `gain` times the share of our resident memory that the cut released (releasing a
         quarter of what we hold should remove about a quarter of the flow if the flow is
         ours; `gain` = 0.5 asks for half of that), and by at least `min_drop` in any case;
      3. effective    -> go on (next cut allowed at once, stage becomes "full");
         ineffective  -> wait, doubling the wait each time (`backoff` samples, then 2x, 4x ...);
         `give_up_after` ineffective cuts in a row -> stop cutting until the pressure clears or
         the flow rises to `resume_factor` times what it was when we gave up.

    `stage` tells the policy what it may do: "reversible" for the first cut of an episode
    (free cells that already have an SSD copy, compress the rest in memory: no writes, no
    drops), "full" once a cut has proved effective or the score is critical.

    Critical pressure (score >= 0.95) cuts deeper (`cut_critical`) and is judged after
    `observe_critical` samples instead of `observe`, but it goes through the same check: an
    ineffective cut waits, and `give_up_after` ineffective cuts stop cutting.  Having given
    up, it tries again when the flow rises to `resume_factor` times its level then, or when
    the pressure escalates to critical from below.  Before
    2026-11-23 critical pressure skipped the check and cut every `persist` samples; with
    pressure that our releases cannot relieve (another program's, or the scripted pilot) the
    budget went to zero within 20 samples.

    `confirmed` is true once a cut in the current episode proved effective: the policy only
    releases protected (recently used) conversations then.

    The policy must call `released(freed_bytes)` after acting, so that a cut that freed
    nothing (nothing was over budget) is not judged.
    """

    def __init__(self, max_budget: int, min_budget: int = 0, release_threshold: float = 0.6,
                 recovery_threshold: float = 0.3, persist: int = 2, recover_persist: int = 5,
                 cut: float = 0.25, cut_critical: float = 0.5, grow_step: int = None,
                 observe: int = 3, gain: float = 0.5, min_drop: float = 0.05, backoff: int = 5,
                 max_backoff: int = 80, give_up_after: int = 3, resume_factor: float = 1.5,
                 observe_critical: int = 1):
        assert recovery_threshold < release_threshold
        self.max_budget, self.min_budget = max_budget, min_budget
        self.release_threshold, self.recovery_threshold = release_threshold, recovery_threshold
        self.persist, self.recover_persist = persist, recover_persist
        self.cut, self.cut_critical = cut, cut_critical
        self.grow_step = grow_step if grow_step is not None else max(1, max_budget // 8)
        self.observe, self.gain, self.min_drop = observe, gain, min_drop
        self.observe_critical = observe_critical
        self.backoff, self.max_backoff = backoff, max_backoff
        self.give_up_after, self.resume_factor = give_up_after, resume_factor
        self.budget = max_budget
        self.stage = "reversible"
        self.gave_up = False
        self.confirmed = False       # a cut of this episode proved effective
        self._hi = self._lo = 0
        self._recent = []            # flow of the last `persist` samples
        self._eval = None            # {"before": flow, "after": [flows]} while a cut is being judged
        self._armed = None           # flow before a cut that the policy has not confirmed yet
        self._armed_window = observe  # samples to judge that cut over
        self._wait = 0               # samples left before the next cut is allowed
        self._ineffective = 0
        self._gave_up_flow = 0.0
        self._gave_up_score = 0.0
        self.n_effective = self.n_ineffective = 0
        self.history = []            # (t, score, budget) like BudgetController
        self.events = []             # (t, what) for logs and plots

    def _reset_episode(self):
        self.stage, self.gave_up, self.confirmed = "reversible", False, False
        self._eval = self._armed = None
        self._wait = self._ineffective = 0

    def released(self, freed_bytes: int, resident_before: int = 0):
        """Called by the policy after it acted on the budget returned by step()."""
        if self._armed is not None:
            if freed_bytes > 0:
                share = freed_bytes / resident_before if resident_before > 0 else 1.0
                self._eval = {"before": self._armed, "after": [], "share": min(1.0, share),
                              "window": self._armed_window}
            self._armed = None

    def step(self, sig: PressureSignal, resident: int, settling: bool = False) -> int:
        """settling: the last release is still being carried out in the background (its memory
        is not back yet), so this sample does not count towards judging it."""
        self._armed = None
        self._recent = (self._recent + [sig.flow])[-max(1, self.persist):]
        if sig.score <= self.recovery_threshold:                     # pressure gone
            self._lo, self._hi = self._lo + 1, 0
            if self.gave_up or self._eval is not None or self._wait or self.stage != "reversible":
                self.events.append((sig.t, "cleared"))
            self._reset_episode()
            if self._lo >= self.recover_persist:
                self.budget = min(self.max_budget, self.budget + self.grow_step)
                self._lo = 0
        else:
            self._lo = 0
            judged = False                                           # a verdict this sample: cut again next sample at the earliest
            if self._eval is not None and settling:
                pass                                                 # hold the verdict until the release is done
            elif self._eval is not None:                             # judging the last cut
                self._eval["after"].append(sig.flow)
                window = self._eval["window"]
                if len(self._eval["after"]) >= window:
                    judged = True
                    before, after = self._eval["before"], sum(self._eval["after"]) / window
                    need_drop = max(self.min_drop, self.gain * self._eval["share"])
                    self._eval = None
                    # With no flow before the cut there is nothing a cut could be seen to reduce:
                    # no proof that releasing helps, so it counts as ineffective.
                    if before >= self.min_drop and after <= (1 - need_drop) * before:
                        self.n_effective += 1
                        self._ineffective, self._wait, self.stage = 0, 0, "full"
                        self.confirmed = True
                        self.events.append((sig.t, f"effective ({before:.2f} -> {after:.2f})"))
                    else:
                        self.n_ineffective += 1
                        self._ineffective += 1
                        self._wait = min(self.max_backoff, self.backoff * 2 ** (self._ineffective - 1))
                        self.events.append((sig.t, f"ineffective ({before:.2f} -> {after:.2f}), wait {self._wait}"))
                        if self._ineffective >= self.give_up_after:
                            self.gave_up, self._gave_up_flow = True, max(before, after)
                            self._gave_up_score = sig.score
                            self.events.append((sig.t, "gave up: not our pressure"))
            elif self._wait > 0:
                self._wait -= 1
            escalated = sig.score >= 0.95 > self._gave_up_score
            if self.gave_up and (escalated or sig.flow >= self.resume_factor * max(self._gave_up_flow, 0.05)):
                self.gave_up, self._ineffective, self._wait = False, 0, 0   # the situation got worse: try again
                self.events.append((sig.t, "resumed: " + ("escalated to critical" if escalated else "flow rose")))
            if sig.score >= self.release_threshold:
                self._hi += 1
                critical = sig.score >= 0.95
                if critical:
                    self.stage = "full"
                if (self._hi >= self.persist and not self.gave_up and self._eval is None
                        and self._wait == 0 and not judged and resident > 0):
                    frac = self.cut_critical if critical else self.cut
                    self.budget = max(self.min_budget, int(min(self.budget, resident) * (1 - frac)))
                    self._armed = sum(self._recent) / len(self._recent)
                    self._armed_window = self.observe_critical if critical else self.observe
                    self._hi = 0
                    self.events.append((sig.t, f"cut to {self.budget} ({self.stage})"))
            else:
                self._hi = 0                                         # hysteresis band: hold
        self.history.append((sig.t, sig.score, self.budget))
        return self.budget
