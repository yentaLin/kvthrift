"""CPU regressions for per-write accounting and paired trace replay."""

from types import SimpleNamespace as NS
import unittest

from experiments.exp11_replay import Column, ReplayPolicy, SimBackend, notice_events, replay
from mzmac.profile import DeviceProfile
from mzmac.thrift.policy import ThriftPolicy
from mzmac.thrift.pressure import ScriptedMonitor
from mzmac.thrift.price import PricePolicy
from mzmac.thrift.write_budget import WriteBudget
from mzmac.types import KVState

COSTS = dict(base_s=.08, alpha=.001, beta=0, restore_s_per_mib=.001)


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.clock = NS(t=0)
        self.now = lambda: self.clock.t
        self.backend = SimBackend(DeviceProfile(), COSTS)
        self.monitor = ScriptedMonitor(self.now)
        self.survival = NS(p_return=lambda *a, **k: .75)
        self.ctx = NS(ctx_id=0, columns=[], running=False, last_used=0, reuse=0, evict_returns=0)
        self.backend.contexts[0] = self.ctx

    def one_resident_layer(self, *starts):
        for start in starts:
            col = Column(start, 256, {0})
            for entry in col.entries[1:]:
                entry.state, entry.backup = KVState.STORED, "q8"
            self.backend.columns[0, start] = col
            self.ctx.columns.append(col)

    def make_policy(self, cls=ThriftPolicy, **kw):
        quota = kw.pop("quota", self.backend.q8_bytes(256))
        args = {"max_idle_kv_bytes": 0} if cls is ThriftPolicy else {}
        policy = cls(**args, monitor=self.monitor, survival=self.survival, clock=self.now,
                     admission="always", store_fmt="q8",
                     write_budget=WriteBudget(bytes_per_day=quota, clock=self.now), **kw)
        policy.attach(self.backend)
        return policy

    def test_two_candidates_cannot_spend_the_same_balance(self):
        self.one_resident_layer(0, 256)
        policy = self.make_policy(quota=self.backend.q8_bytes(256) + 10)
        stats = policy.release(self.backend, self.backend.resident_bytes(), 0)
        self.assertEqual(stats.written_bytes, self.backend.q8_bytes(256))
        self.assertEqual(stats.written_bytes, policy.write_budget.written)
        # Existing partial backups keep the unaffordable column eligible for a later pass.
        self.assertEqual(sum(c.entries[0].state == KVState.RAW for c in self.ctx.columns), 1)

    def test_budget_fallback_obeys_recompute_cap(self):
        # Only one full column fits. With no cap the next one can be dropped.
        for cap in (None, 0):
            with self.subTest(recompute_cap=cap):
                self.setUp()
                for cid in (0, 1):
                    self.backend.request(cid, 256, 0)
                policy = self.make_policy(quota=self.backend.q8_bytes(256) * self.backend.n_layers,
                                          max_recompute_s=cap, budget="fixed")
                stats = policy.maintain(self.backend, 0)
                self.assertEqual(stats.dropped_cols, int(cap is None))
                self.assertEqual(policy.log[-1]["shortfall"], 0 if cap is None else self.backend.cell_bytes(256) * 16)
                self.assertEqual(policy.write_budget.level, 0)

    def test_can_store_a_layer_when_full_column_does_not_fit(self):
        self.backend.request(0, 256, 0)
        policy = self.make_policy()
        need = self.backend.cell_bytes(256)
        stats = policy.release(self.backend, need, 0)
        self.assertEqual((stats.freed_bytes, stats.stored, stats.dropped_cols), (need, 1, 0))

    def test_price_path_uses_same_budget_guard(self):
        self.one_resident_layer(0, 256)
        self.backend.weights = None
        policy = self.make_policy(PricePolicy, price=NS(step=lambda _: 1.0))
        stats = policy.maintain(self.backend, 0)
        self.assertEqual(stats.written_bytes, self.backend.q8_bytes(256))

    def test_notice_censoring_and_late_revisit(self):
        self.backend = SimBackend(DeviceProfile(), COSTS)
        times = {0: (0, 2500), 1: (0,)}
        ends = {0: 4200, 1: 500}
        self.assertEqual(list(notice_events(times, ends, 1, 1, 42, 3000)),
                         [(30, "notice", 0, 0, 0)])
        trace = times, ends, [(0, "request", 0, 0, 256), (0, "request", 1, 0, 256),
                              (100, "release", -1, -1, 0), (2500, "request", 0, 1, 384)]
        args = NS(duration_s=3000, release_fraction=.5)
        for mode in ("hint-q8-all", "hint-q8-value"):
            backend = SimBackend(DeviceProfile(), COSTS)
            policy = ReplayPolicy(mode, self.survival, self.now, WriteBudget(clock=self.now))
            policy.attach(backend)
            rows, predictions = replay(backend, policy, self.clock, args, 42, mode, 1, 1, trace)
            self.assertEqual([(r["session"], r["returned"], r["notified"]) for r in predictions], [(0, 0, 1)])
            self.assertEqual(rows[-1]["recomputed_tokens"], 256)


if __name__ == "__main__":
    unittest.main()
