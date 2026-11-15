"""Price-based policy: one objective, three prices.

ThriftPolicy works in two stages: a controller fixes a byte budget, then blocks are ranked.
The cost of *holding* memory never appears in the formula.  PricePolicy puts it there.  For
every resident block (a KV column or a weight layer) compare, in seconds,

    keep  : theta * bytes                      theta = price of memory, set by OS pressure
    store : p * r + W                          W = write time + lambda * bytes (write budget)
    drop  : p * c

and release the block when min(store, drop) < keep, i.e. when its loss per byte is below
theta.  The pressure controller no longer sets a budget; it moves theta: up (x growth) while
pressure persists, down while it is absent, to zero when the system is calm.  RQ1, RQ2 and
RQ3 are then the three terms of one comparison.

Weight layers are blocks too: they cannot be recomputed, they already sit in the checkpoint
(W = 0), and *any* request needs them, so their p is the probability that any request
arrives within the horizon, estimated from the gaps between requests.  The policy therefore
unloads weights, rear layers first, once the whole engine is unlikely to be used soon.
"""

import mlx.core as mx

from ..types import SwapStats
from .policy import ThriftPolicy
from .survival import SurvivalModel


class PriceController:
    def __init__(self, theta_min: float = 1e-11, theta_max: float = 1e-6, growth: float = 4.0,
                 release_threshold: float = 0.6, recovery_threshold: float = 0.3,
                 persist: int = 2, recover_persist: int = 3):
        self.theta_min, self.theta_max, self.growth = theta_min, theta_max, growth
        self.release_threshold, self.recovery_threshold = release_threshold, recovery_threshold
        self.persist, self.recover_persist = persist, recover_persist
        self.theta = 0.0              # seconds per byte
        self._hi = self._lo = 0
        self.history = []

    def step(self, sig) -> float:
        if sig.score >= self.release_threshold:
            self._hi, self._lo = self._hi + 1, 0
            if self._hi >= self.persist:
                g = self.growth ** (2 if sig.score >= 0.95 else 1)
                self.theta = min(self.theta_max, max(self.theta_min, self.theta * g))
                self._hi = 0
        elif sig.score <= self.recovery_threshold:
            self._lo, self._hi = self._lo + 1, 0
            if self._lo >= self.recover_persist:
                self.theta = self.theta / self.growth
                if self.theta < self.theta_min:
                    self.theta = 0.0
                self._lo = 0
        else:
            self._hi = self._lo = 0
        self.history.append((sig.t, sig.score, self.theta))
        return self.theta


class PricePolicy(ThriftPolicy):
    def __init__(self, price: PriceController = None, arrivals: SurvivalModel = None,
                 manage_weights: bool = True, **kw):
        super().__init__(max_idle_kv_bytes=0, **kw)
        self.price = price or PriceController()
        self.arrivals = arrivals or SurvivalModel(prior_ended_frac=0.0)   # gaps between any two requests
        self.manage_weights = manage_weights
        self._last_request = None

    def observe_request(self, now: float):
        if self._last_request is not None:
            self.arrivals.add_gap(now - self._last_request)
        self._last_request = now

    def p_any(self, now: float) -> float:
        """Probability that some request (any conversation, or a new one) arrives within H."""
        if self._last_request is None:
            return 1.0
        idle = max(0.0, now - self._last_request)
        s = self.arrivals.S(idle)
        return (s - self.arrivals.S(idle + self.arrivals.horizon_s)) / s if s > 0 else 0.0

    def maintain(self, engine, now: float):
        sig = self.monitor.sample()
        self.last_signal = sig
        theta = self.price.step(sig)
        if theta <= 0:
            return None
        core, stats = engine.core, SwapStats()
        for cand in self.candidates(engine, now):
            if cand.density >= theta:
                break
            if cand.action == "drop":
                core.apply("drop", cand.col, stats=stats)
            else:
                for layer in range(core.n_layers - 1, -1, -1):
                    core.apply(cand.action, cand.col, layer, stats)
        w = engine.weights
        if self.manage_weights and w is not None and w.supported:
            p = self.p_any(now)
            while w.cur_layer_idx_to_unload >= 0:
                nb = w.layer_bytes[w.cur_layer_idx_to_unload]
                if p * engine.profile.weight_restore_s(nb) / nb >= theta:
                    break
                stats.freed_bytes += w.unload_layers(1)
                stats.unloaded_layers += 1
        if stats.freed_bytes:
            mx.clear_cache()
            self.log.append({"t": now, "score": sig.score, "theta": theta, "freed": stats.freed_bytes,
                             "written": stats.written_bytes, "stored": stats.stored,
                             "stored_clean": stats.stored_clean, "dropped_cols": stats.dropped_cols,
                             "compressed": stats.compressed, "unloaded_layers": stats.unloaded_layers})
            return stats
        return None
