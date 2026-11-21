"""Return probability of an idle conversation (midterm section 3.3, equations 2-4).

    S(x)   = Pr(G > x)  ~  (1/N) * sum 1[G_i > x]                       (2)
    p_c(t) = (1 - q_c) * (S(a_c) - S(a_c + H)) / S(a_c)                 (3)
    p_k(t) = 1 - prod_{c in C(k)} (1 - p_c(t))                          (4)  -> value.p_block

G_i are logged gaps between a reply and the next user message, a_c is how long conversation
c has been idle, H is the horizon.  q_c, the probability that c has already ended, is not
pinned down by the midterm; here it is the Bayes posterior

    q_c = pi0 / (pi0 + (1 - pi0) * S(a_c))

where pi0 is the fraction of turns that were the last of their conversation (a conversation
that ended never returns; one that continues is still silent after a_c with probability S(a_c)).

History of the individual conversation (added after the midterm; off unless reuse_k / evict_c
are set).  The survival function only knows how conversations behave on average.  Two counters
say how *this* one has behaved:

  R, reuse count            times it was used again after its first turn.  A conversation that
                            keeps going is less likely to have just ended, down to a floor
                            (on WildChat pi0 falls from 0.49 at R=0 to about 0.22 and stays):
                                pi0_c = floor + (first - floor) * reuse_k / (reuse_k + R)
                            first = pi0 of a first turn (pi0_first, default: the pooled pi0),
                            floor = pi0_floor (default 0).  experiments/exp8_history_fit.py
                            fits the three numbers.
  E, returns after eviction times it came back after some of its KV had been released.  Each
                            one is a direct observation that releasing it was followed by a
                            return, and is pooled with the prediction as evict_c pseudo-counts:
                                p_c <- (evict_c * p_c + E) / (evict_c + E)

R plays the role of SARIA's request-reuse count and E of its cross-residency eviction count
(arXiv 2610.31169), but here they adjust a probability instead of gating admission.
"""

import bisect
import json
import os

# Prior used until enough real gaps are logged: mostly short think times, a long tail.
_PRIOR_GAPS = [4, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 50, 60, 75, 90, 120, 150, 200, 270,
               360, 480, 660, 900, 1200, 1800, 2700, 3600, 5400, 7200, 14400]


class SurvivalModel:
    def __init__(self, horizon_s: float = 1800.0, prior_ended_frac: float = 0.2,
                 min_samples: int = 200, path: str = None,
                 reuse_k: float = None, evict_c: float = None,
                 pi0_first: float = None, pi0_floor: float = 0.0):
        self.reuse_k, self.evict_c = reuse_k, evict_c
        self.pi0_first, self.pi0_floor = pi0_first, pi0_floor
        self.horizon_s = horizon_s
        self.prior_ended_frac = prior_ended_frac
        self.min_samples = min_samples
        self.path = path
        self.gaps: list = []          # sorted, observed
        self.n_ended = 0
        if path and os.path.exists(path):
            with open(path) as f:
                d = json.load(f)
            self.gaps, self.n_ended = sorted(d["gaps"]), d["n_ended"]

    def add_gap(self, gap_s: float):
        bisect.insort(self.gaps, max(0.0, float(gap_s)))

    def add_ended(self):
        self.n_ended += 1

    def _samples(self):
        if len(self.gaps) >= self.min_samples:
            return self.gaps
        return sorted(self.gaps + _PRIOR_GAPS)

    def S(self, x: float) -> float:
        g = self._samples()
        return (len(g) - bisect.bisect_right(g, x)) / len(g)

    def pi0(self) -> float:
        n = len(self.gaps) + self.n_ended
        if n < self.min_samples:      # shrink towards the prior while data is scarce
            w = n / self.min_samples
            obs = self.n_ended / n if n else 0.0
            return w * obs + (1 - w) * self.prior_ended_frac
        return self.n_ended / n

    def q_ended(self, idle_s: float, reuse: int = 0) -> float:
        pi0, s = self.pi0(), self.S(idle_s)
        if self.reuse_k is not None:
            first = self.pi0_first if self.pi0_first is not None else pi0
            pi0 = self.pi0_floor + (first - self.pi0_floor) * self.reuse_k / (self.reuse_k + reuse)
        den = pi0 + (1 - pi0) * s
        return pi0 / den if den > 0 else 1.0

    def p_return(self, idle_s: float, horizon_s: float = None, reuse: int = 0,
                 evict_returns: int = 0) -> float:
        """Equation 3, optionally adjusted by the conversation's own history (R and E)."""
        h = self.horizon_s if horizon_s is None else horizon_s
        s = self.S(idle_s)
        p = (1 - self.q_ended(idle_s, reuse)) * (s - self.S(idle_s + h)) / s if s > 0 else 0.0
        if self.evict_c is not None and evict_returns > 0:
            p = (self.evict_c * p + evict_returns) / (self.evict_c + evict_returns)
        return p

    def save(self):
        if self.path:
            with open(self.path, "w") as f:
                json.dump({"gaps": self.gaps, "n_ended": self.n_ended}, f)
