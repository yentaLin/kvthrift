"""Model-free checks for the 2026-11-23 release changes: protection of recently used
conversations, task hints, the per-pass time cap, carry-over in the fixed-step baseline, and
background compression and writes (kv.async_io).   python -m tests.test_release_changes"""

import os
import tempfile
import threading
import unittest
from types import SimpleNamespace as NS

import mlx.core as mx
import numpy as np

from experiments.exp11_replay import SimBackend
from mzmac.kv_state import Column, KVStateManager
from mzmac.profile import DeviceProfile
from mzmac.threadpool import ThreadPool
from mzmac.thrift.policy import MzFixedStepPolicy, ThriftPolicy
from mzmac.thrift.pressure import FeedbackController, PressureSignal, ScriptedMonitor
from mzmac.thrift.write_budget import WriteBudget
from mzmac.types import KVState, SwapStats

COSTS = dict(base_s=.08, alpha=.001, beta=0, restore_s_per_mib=.001)


class ProtectionTest(unittest.TestCase):
    def setUp(self):
        self.t = 100.0
        self.backend = SimBackend(DeviceProfile(), COSTS)
        for cid in (0, 1):
            self.backend.request(cid, 256, 0)
        self.backend.contexts[0].last_used = 95.0     # used 5 s ago: protected with protect_s=10
        self.backend.contexts[1].last_used = 0.0
        self.monitor = ScriptedMonitor(lambda: self.t)

    def policy(self, **kw):
        p = ThriftPolicy(0, monitor=self.monitor, survival=NS(p_return=lambda *a, **k: .75),
                         clock=lambda: self.t, admission="always", store_fmt="q8", protect_s=10,
                         write_budget=WriteBudget(bytes_per_day=2**40, clock=lambda: self.t), **kw)
        p.attach(self.backend)
        return p

    def raw_cells(self, cid):
        return sum(e.state == KVState.RAW for c in self.backend.contexts[cid].columns for e in c.entries)

    def test_protected_kept_below_critical_with_a_fixed_budget(self):
        self.monitor.set(score=0.8, level=2)
        self.policy(budget="fixed").maintain(self.backend, self.t)
        self.assertEqual(self.raw_cells(1), 0, "the idle conversation is released")
        self.assertEqual(self.raw_cells(0), 16, "the recently used one is not")

    def test_critical_releases_protected_only_without_feedback(self):
        self.monitor.set(level=4)
        self.policy(budget="fixed").maintain(self.backend, self.t)
        self.assertEqual(self.raw_cells(0), 0, "no feedback to tell: critical releases everything")

    def test_feedback_controller_keeps_protected_until_a_cut_proves_useful(self):
        self.monitor.set(level=4)
        policy = self.policy(controller=FeedbackController(2**30, persist=1))
        for _ in range(3):
            policy.maintain(self.backend, self.t)
        self.assertEqual(self.raw_cells(0), 16, "not confirmed: protected stays")
        policy.controller.confirmed = True
        policy.maintain(self.backend, self.t)
        self.assertLess(self.raw_cells(0), 16, "confirmed: protected may go")

    def test_hints(self):
        policy = self.policy(budget="fixed")
        policy.hint_tool_call(1, expected_s=20, now=self.t)
        policy.hint_done(0)
        ctx0, ctx1 = self.backend.contexts[0], self.backend.contexts[1]
        self.assertTrue(policy.protected(ctx1, self.t + 25) and not policy.protected(ctx1, self.t + 40))
        self.assertFalse(policy.protected(ctx0, self.t))
        self.assertEqual(policy.p_ctx(ctx0, self.t), 0.0)
        self.monitor.set(score=0.8, level=2)
        policy.maintain(self.backend, self.t)
        self.assertEqual((self.raw_cells(0), self.raw_cells(1)), (0, 16))

    def test_budget_is_not_cut_when_everything_is_protected(self):
        self.backend.contexts[1].last_used = 99.0
        self.monitor.set(level=4)
        policy = self.policy(controller=FeedbackController(2**30, persist=1))
        for _ in range(5):
            policy.maintain(self.backend, self.t)
        self.assertEqual(policy.controller.budget, 2**30, "nothing releasable: no cut")
        self.assertEqual(self.raw_cells(0) + self.raw_cells(1), 32)

    def test_columns_with_background_work_are_skipped_not_waited_for(self):
        self.backend.contexts[0].last_used = 0.0
        busy = threading.Event()                    # never set: waiting for it would hang
        col = self.backend.contexts[0].columns[0]
        col.entries[0].pending = busy
        self.backend.has_pending = lambda c: any(e.pending is not None for e in c.entries)
        self.monitor.set(score=0.8, level=2)
        self.policy(budget="fixed").maintain(self.backend, self.t)
        self.assertEqual(self.raw_cells(0), 16, "the busy column is left alone")
        self.assertEqual(self.raw_cells(1), 0)

    def test_pass_cap_defers_the_rest(self):
        self.backend.contexts[0].last_used = 0.0
        self.monitor.set(score=0.8, level=2)
        policy = self.policy(budget="fixed", max_pass_s=1e-9)
        stats = policy.maintain(self.backend, self.t)
        self.assertEqual((stats.stored, stats.deferred), (1, 1), "one cell, then out of time")
        passes = 1
        while self.raw_cells(0) + self.raw_cells(1):
            policy.maintain(self.backend, self.t)
            passes += 1
        self.assertEqual(passes, 32, "the rest is released by later passes, one cell each")


class ControllerRegressionTest(unittest.TestCase):
    def test_zero_flow_does_not_confirm(self):
        c = FeedbackController(2**30, persist=1, observe=1)
        for _ in range(4):
            b = c.step(PressureSignal(score=0.8, flow=0.0), 2**29)
            c.released(2**28 if b < 2**29 else 0, 2**29)
        self.assertFalse(c.confirmed)
        self.assertEqual(c.n_effective, 0)
        self.assertGreaterEqual(c.n_ineffective, 1)

    def test_verdict_waits_while_the_release_is_settling(self):
        c = FeedbackController(2**30, persist=1, observe=1)
        c.step(PressureSignal(score=0.8, flow=0.8), 2**29)
        c.released(2**28, 2**29)
        for _ in range(3):
            c.step(PressureSignal(score=0.8, flow=0.8), 2**28, settling=True)
        self.assertEqual(c.n_ineffective + c.n_effective, 0, "no verdict before the memory is back")
        c.step(PressureSignal(score=0.8, flow=0.3), 2**28)
        self.assertTrue(c.confirmed)


class FixedStepCarryOverTest(unittest.TestCase):
    def test_owed_release_continues_on_later_passes(self):
        monitor = ScriptedMonitor(clock=lambda: 0)
        policy = MzFixedStepPolicy(monitor=monitor, max_pass_s=1e-9)
        ctx = NS(last_used=0, running=False)
        freed = []

        def swapout(_, ratio, deadline=None, **_options):
            freed.append(5)
            return ratio, SwapStats(freed_bytes=5)

        engine = NS(kv=NS(full_bytes=lambda _ctx=None: 100, resident_bytes=lambda _ctx: 100,
                          contexts={"only": ctx}), core=NS(swapout=swapout))
        monitor.set(level=2)
        for _ in range(5):
            policy.maintain(engine, 0)
        self.assertEqual(sum(freed), 15, "one warning event still releases 15%, over three passes")
        self.assertEqual([e["event"] for e in policy.log], [1, 0, 0])


class AsyncIOTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.pool = ThreadPool()
        self.kv = KVStateManager(2, 2, 8, self.dir.name, "test", self.pool)
        self.kv.async_io = True
        self.col = Column("c0", self.kv.root_key, 0, 16, 2)
        self.kv.columns[self.col.key] = self.col
        self.orig = []
        for e in self.col.entries:
            k = mx.random.normal((1, 2, 16, 8)).astype(mx.float16)
            v = mx.random.normal((1, 2, 16, 8)).astype(mx.float16)
            e.k, e.v = k, v
            self.orig.append((np.array(k[0]), np.array(v[0])))

    def tearDown(self):
        self.pool.wait_idle_all()
        self.pool.shutdown()
        self.dir.cleanup()

    def test_store_roundtrip_and_accounting(self):
        nb, q8 = self.kv.cell_bytes(16), self.kv.q8_bytes(16)
        freed, written, kind = self.kv.store_chunk(self.col, 0)
        self.assertEqual((freed, written, kind), (nb, nb, "stored"))
        steps = self.kv.store_q8_chunk(self.col, 1)
        self.assertEqual(sum(f for f, _, _ in steps), nb)
        self.assertTrue(all(e.state == KVState.STORED and e.k is None for e in self.col.entries),
                        "state and MLX arrays change at once")
        self.kv.wait_columns([self.col])
        self.assertEqual([e.backup for e in self.col.entries], ["f16", "q8"])
        self.assertEqual((self.kv.written_bytes, self.kv.pending_write_bytes), (nb + q8, 0))
        for layer in (0, 1):
            self.kv.read_job(self.col, layer)
        k0, v0 = self.col.entries[0].host
        np.testing.assert_array_equal(k0, self.orig[0][0])
        np.testing.assert_array_equal(v0, self.orig[0][1])
        k1, _ = self.col.entries[1].host
        self.assertLess(np.abs(k1.astype(np.float32) - self.orig[1][0].astype(np.float32)).max(), 0.05)

    def test_compress_then_store_waits_for_the_compression(self):
        self.kv.compress_chunk(self.col, 0)
        self.assertEqual(self.kv.cell_resident_bytes(self.col, 0), self.kv.q8_bytes(16))
        self.kv.store_chunk(self.col, 0)
        self.kv.wait_columns([self.col])
        self.assertEqual(self.col.entries[0].backup, "q8")

    def test_write_ceiling_counts_scheduled_bytes(self):
        self.kv.write_limit_bytes = self.kv.cell_bytes(16) + 1
        self.kv.store_chunk(self.col, 0)
        with self.assertRaises(RuntimeError):
            self.kv.store_chunk(self.col, 1)

    def test_inflight_copy_counted_until_the_job_ends(self):
        nb = self.kv.cell_bytes(16)
        self.kv.store_chunk(self.col, 0)
        self.assertEqual(self.kv.inflight_bytes, nb, "the numpy copy is still in memory")
        self.kv.wait_columns([self.col])
        self.assertEqual(self.kv.inflight_bytes, 0)

    def test_written_and_pending_never_count_the_same_bytes(self):
        gate, wrote = threading.Event(), threading.Event()
        e = self.col.entries[0]
        data = np.zeros(4096, dtype=np.uint8)

        def job(write):
            write(self.col, "f16", data, 0)
            wrote.set()
            gate.wait()
        self.kv._schedule(e, job, data.nbytes)
        wrote.wait(5)
        self.assertEqual((self.kv.written_bytes, self.kv.pending_write_bytes), (data.nbytes, 0))
        gate.set()
        self.kv.drain()
        self.assertEqual((self.kv.written_bytes, self.kv.pending_write_bytes), (data.nbytes, 0))

    def test_drain_reports_a_failed_background_job(self):
        def job(write):
            raise OSError("disk full")
        self.kv._schedule(self.col.entries[0], job, 100)
        with self.assertRaises(RuntimeError):
            self.kv.drain()
        self.assertEqual(self.kv.pending_write_bytes, 0, "an unwritten job releases its reservation")

    def test_forget_waits_and_removes_files(self):
        self.kv.store_chunk(self.col, 0)
        self.kv.store_q8_chunk(self.col, 1)
        self.kv._forget(self.col)
        self.pool.wait_idle_all()
        self.assertEqual(os.listdir(self.dir.name), [])


if __name__ == "__main__":
    unittest.main()
