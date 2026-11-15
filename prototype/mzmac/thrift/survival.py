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
"""

import bisect
import json
import os

# Prior used until enough real gaps are logged: mostly short think times, a long tail.
_PRIOR_GAPS = [4, 6, 8, 10, 12, 15, 18, 22, 27, 33, 40, 50, 60, 75, 90, 120, 150, 200, 270,
               360, 480, 660, 900, 1200, 1800, 2700, 3600, 5400, 7200, 14400]


class SurvivalModel:
    def __init__(self, horizon_s: float = 1800.0, prior_ended_frac: float = 0.2,
                 min_samples: int = 200, path: str = None):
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

    def q_ended(self, idle_s: float) -> float:
        pi0, s = self.pi0(), self.S(idle_s)
        den = pi0 + (1 - pi0) * s
        return pi0 / den if den > 0 else 1.0

    def p_return(self, idle_s: float, horizon_s: float = None) -> float:
        """Equation 3: probability that the conversation returns within the horizon."""
        h = self.horizon_s if horizon_s is None else horizon_s
        s = self.S(idle_s)
        if s <= 0:
            return 0.0
        return (1 - self.q_ended(idle_s)) * (s - self.S(idle_s + h)) / s

    def save(self):
        if self.path:
            with open(self.path, "w") as f:
                json.dump({"gaps": self.gaps, "n_ended": self.n_ended}, f)
