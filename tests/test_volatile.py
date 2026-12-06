"""Model-free checks of the VOLATILE state (purgeable KV, 2026-12-02):  python -m tests.test_volatile

Real Mach purgeable regions where macOS behaviour is not needed (park, take back, free); FakeRegion
where a purge has to happen on demand (macOS purges only under memory pressure)."""

import os
import tempfile
import unittest
from types import SimpleNamespace as NS

import mlx.core as mx
import numpy as np

from engine import osmem
from engine.core import MzCore
from engine.kv_state import Column, KVStateManager
from engine.profile import DeviceProfile
from engine.purgeable import FakeRegion, PurgeableRegion
from engine.threadpool import ThreadPool
from policy.policy import ThriftPolicy
from policy.write_budget import WriteBudget
from engine.types import KVState

L, H, D, N = 2, 2, 8, 16


class RegionTest(unittest.TestCase):
    def test_real_region_roundtrip_and_footprint(self):
        r = PurgeableRegion(32 << 20)
        try:
            fp0 = osmem.footprint()
            r.array()[:] = 7
            fp1 = osmem.footprint()
            r.make_volatile()
            fp2 = osmem.footprint()
            self.assertGreater(fp1 - fp0, 30 << 20, "touched pages count toward the footprint")
            self.assertGreater(fp1 - fp2, 30 << 20, "volatile pages do not")
            with self.assertRaises(AssertionError):
                r.array()                                  # no access while volatile
            self.assertTrue(r.make_nonvolatile(), "no memory pressure here: not purged")
            self.assertTrue((r.array() == 7).all())
        finally:
            r.free()


class KVFixture:
    """Two parked-ready columns of one idle conversation; purges simulated with FakeRegion."""

    def setUp(self, fake=True):
        self.dir = tempfile.TemporaryDirectory()
        self.pool = ThreadPool()
        self.kv = KVStateManager(L, H, D, self.dir.name, "test", self.pool)
        if fake:
            self.kv.region_factory = FakeRegion
        self.ctx = self.kv.new_context("a", now=0.0)
        self.cols, self.orig = [], {}
        parent = self.kv.root_key
        for j in range(2):
            col = Column(f"c{j}", parent, j * N, N, L)
            col.refs.add("a")
            self.kv.columns[col.key] = col
            self.kv.children.setdefault(parent, []).append(col.key)
            for i, e in enumerate(col.entries):
                e.k = mx.random.normal((1, H, N, D)).astype(mx.float16)
                e.v = mx.random.normal((1, H, N, D)).astype(mx.float16)
                self.orig[(j, i)] = (np.array(e.k[0]), np.array(e.v[0]))
            self.cols.append(col)
            parent = col.key
        self.ctx.columns = list(self.cols)
        self.ctx.tokens, self.ctx.kv_len = list(range(2 * N)), 2 * N

    def tearDown(self):
        for key in list(self.kv.regions):
            self.kv._free_region(self.kv.columns[key])
        self.pool.wait_idle_all()
        self.pool.shutdown()
        self.dir.cleanup()

    def same_as_orig(self, j):
        for i, e in enumerate(self.cols[j].entries):
            np.testing.assert_array_equal(np.array(e.k[0]), self.orig[(j, i)][0])
            np.testing.assert_array_equal(np.array(e.v[0]), self.orig[(j, i)][1])


class VolatileKVTest(KVFixture, unittest.TestCase):
    def test_park_then_take_back_with_a_real_region(self):
        self.kv.region_factory = PurgeableRegion
        moved = self.kv.park_columns(self.cols)
        self.assertEqual(moved, 2 * L * self.kv.cell_bytes(N))
        self.assertTrue(all(e.state == KVState.VOLATILE and e.k is None for c in self.cols for e in c.entries))
        self.assertEqual(self.kv.resident_bytes(), moved, "VOLATILE still counts as ours until purged")
        self.assertEqual(self.kv.volatile_bytes(), moved)
        self.assertEqual(self.kv.refresh_volatile(), 0)
        self.assertTrue(self.kv.reclaim_column(self.cols[0]))
        self.assertNotIn("c0", self.kv.regions, "the region is freed once the data is back in MLX")
        mx.clear_cache()
        self.same_as_orig(0)                               # mx.array copied: valid after the region is gone
        self.assertEqual(self.kv.volatile_counts, {"parked": 2, "kept": 1, "purged": 0})

    def test_purge_with_ssd_copies_falls_back_to_stored(self):
        for j in (0, 1):
            for i in range(L):
                self.kv.store_chunk(self.cols[j], i)       # write, then make RAW again from the copy
                self.kv.read_job(self.cols[j], i)
                self.kv.materialize(self.cols[j], i)
        self.kv.park_columns(self.cols)
        self.kv.regions["c0"].purge()
        self.assertEqual(self.kv.refresh_volatile(), 1)
        self.assertTrue(all(e.state == KVState.STORED for e in self.cols[0].entries))
        self.assertEqual(self.kv.resident_bytes(), L * self.kv.cell_bytes(N), "only c1 is still in RAM")
        for i in range(L):
            self.kv.read_job(self.cols[0], i)
            self.kv.materialize(self.cols[0], i)
        self.same_as_orig(0)

    def test_purge_without_copy_drops_the_column(self):
        self.kv.park_columns(self.cols)
        self.kv.regions["c1"].purge()
        self.assertFalse(self.kv.reclaim_column(self.cols[1]))
        self.assertTrue(self.cols[1].dropped)
        self.assertNotIn("c1", self.kv.regions)
        self.assertTrue(self.kv.reclaim_column(self.cols[0]))
        self.same_as_orig(0)

    def test_store_from_volatile_writes_the_parked_data_then_frees_the_region(self):
        self.kv.park_columns(self.cols)
        nb = self.kv.cell_bytes(N)
        self.assertEqual(self.kv.store_chunk(self.cols[0], 1), (nb, nb, "stored"))
        self.assertIn("c0", self.kv.regions, "layer 0 is still VOLATILE")
        self.assertEqual(self.kv.store_chunk(self.cols[0], 0), (nb, nb, "stored"))
        self.assertNotIn("c0", self.kv.regions)
        for i in range(L):
            self.kv.read_job(self.cols[0], i)
            self.kv.materialize(self.cols[0], i)
        self.same_as_orig(0)

    def test_partly_written_column_is_dropped_when_purged(self):
        self.kv.park_columns(self.cols)
        self.kv.store_chunk(self.cols[0], 1)
        self.kv.revolatile()
        self.kv.regions["c0"].purge()
        self.kv.refresh_volatile()
        self.assertTrue(self.cols[0].dropped, "layer 0 had no copy: the column is recomputed")
        self.assertEqual(self.cols[0].f16_layers, set(), "the partial copy is deleted")

    def test_drop_and_forget_free_the_region(self):
        self.kv.park_columns(self.cols)
        self.assertEqual(self.kv.drop_column(self.cols[1]), L * self.kv.cell_bytes(N))
        self.assertNotIn("c1", self.kv.regions)
        self.kv.release_context(self.ctx)
        self.assertEqual(self.kv.regions, {})

    def test_cannot_park_twice_or_a_dropped_column(self):
        self.kv.drop_column(self.cols[1])
        self.assertEqual(self.kv.park_columns(self.cols), L * self.kv.cell_bytes(N))
        self.assertEqual(self.kv.park_columns(self.cols), 0)


class PolicyFixture(KVFixture):
    def setUp(self):
        super().setUp()
        model = NS(model=NS(layers=[None] * L))
        self.eng = NS(kv=self.kv, profile=DeviceProfile(), core=MzCore(model, self.kv, None, self.pool,
                                                                      DeviceProfile()))
        self.policy = ThriftPolicy(0, budget="fixed", admission="always", survival=NS(p_return=lambda *a, **k: .5),
                                   write_budget=WriteBudget(bytes_per_day=2**40))
        self.policy.attach(self.eng)
        self.ctx.last_used = 0.0


class VolatilePolicyTest(PolicyFixture, unittest.TestCase):
    def test_release_takes_a_volatile_column_whole(self):
        self.kv.park_columns(self.cols)
        st = self.policy.release(self.eng, need=1, now=10.0)   # one byte asked: the whole first column goes
        cell = self.kv.cell_bytes(N)
        self.assertEqual(st.freed_bytes % (L * cell), 0)
        released = [c for c in self.cols if c.key not in self.kv.regions]
        self.assertTrue(released and all(e.state == KVState.STORED for c in released for e in c.entries))
        self.assertTrue(all(r.volatile for r in self.kv.regions.values()), "the rest is volatile again")

    def test_store_bytes_counts_volatile_cells_without_a_copy(self):
        self.kv.park_columns(self.cols)
        self.assertEqual(self.policy.store_bytes(self.kv, self.cols[0], 0), self.kv.cell_bytes(N))
        cands = self.policy.candidates(self.eng, now=10.0)
        self.assertEqual(len(cands), 2)
        self.assertEqual(cands[0].unbacked, L * self.kv.cell_bytes(N))


class BatchControllerVolatileTest(PolicyFixture, unittest.TestCase):
    """The relief experiment's controller with VOLATILE columns present."""

    def controller(self, free_mib, **kw):
        from benchmarks.pressure.llm_load import BatchController
        sig = os.path.join(self.dir.name, "signals.csv")
        page = 16384
        with open(sig, "w") as f:
            f.write("page_size,total_pages,free_count,inactive_count\n")
            f.write(f"{page},{(16 << 30) // page},{(free_mib << 20) // page},0\n")
        self.eng.weights = None
        c = BatchController(self.eng, sig, "watermark", os.path.join(self.dir.name, "checks.csv"),
                               transient_mib=0, **kw)
        self.addCleanup(c.log.close)
        return c

    def test_below_the_line_releases_instead_of_parking(self):
        self.kv.park_columns(self.cols)
        out = self.controller(free_mib=1024).check("idle")
        self.assertGreater(out["release_mib"], 0)
        self.assertEqual(out["parked_cols"], 0)
        self.assertEqual(self.kv.regions, {}, "both VOLATILE columns written and freed")

    def test_a_purge_is_seen_before_the_rule_reads_our_memory(self):
        self.kv.park_columns(self.cols)
        self.kv.regions["c0"].purge()
        out = self.controller(free_mib=8192).check("idle")
        self.assertEqual(out["volatile_purged_cols"], 1)
        self.assertEqual(out["own_mib"], L * self.kv.cell_bytes(N) / 2**20)


class ReleaseToPurgeableTest(PolicyFixture, unittest.TestCase):
    """--release-to-volatile: KVThrift's decisions, but released KV stays purgeable."""

    def policy_with(self, admission):
        self.kv.volatile_free = True
        pol = ThriftPolicy(0, budget="fixed", admission=admission, survival=NS(p_return=lambda *a, **k: .5),
                           write_budget=WriteBudget(bytes_per_day=2**40), release_to_volatile=True)
        pol.attach(self.eng)
        return pol

    def test_store_decision_keeps_a_purgeable_copy_with_an_ssd_backup(self):
        st = self.policy_with("always").release(self.eng, need=10**12, now=10.0)
        full = 2 * L * self.kv.cell_bytes(N)
        self.assertEqual(st.freed_bytes, full)
        self.assertEqual(st.written_bytes, full)
        self.assertEqual(st.parked_cols, 2)
        self.assertEqual(self.kv.resident_bytes(), 0, "purgeable bytes count as free")
        self.assertEqual(self.kv.volatile_bytes(), full)
        self.assertTrue(all(e.state == KVState.VOLATILE and e.backup for c in self.cols for e in c.entries))
        self.assertTrue(all(r.volatile for r in self.kv.regions.values()))
        self.kv.regions["c0"].purge()                      # macOS needed the pages: the SSD copy remains
        self.assertEqual(self.kv.refresh_volatile(), 1)
        self.assertTrue(all(e.state == KVState.STORED for e in self.cols[0].entries))
        self.assertTrue(self.kv.reclaim_column(self.cols[1]))   # not purged: back from memory
        self.same_as_orig(1)
        self.assertTrue(all(e.state == KVState.RAW and e.backup for e in self.cols[1].entries))

    def test_drop_decision_writes_nothing_and_a_purge_drops(self):
        st = self.policy_with("never").release(self.eng, need=10**12, now=10.0)
        self.assertEqual(st.written_bytes, 0)
        self.assertEqual(st.freed_bytes, 2 * L * self.kv.cell_bytes(N))
        self.assertEqual(st.dropped_cols, 0, "made purgeable, not dropped")
        self.kv.regions["c0"].purge()
        self.kv.refresh_volatile()
        self.assertTrue(self.cols[0].dropped, "purged without a copy: recompute, as a drop would")
        self.assertTrue(self.kv.reclaim_column(self.cols[1]))
        self.same_as_orig(1)

    def test_purgeable_columns_are_not_released_again(self):
        pol = self.policy_with("always")
        pol.release(self.eng, need=10**12, now=10.0)
        self.assertEqual(pol.candidates(self.eng, now=11.0), [], "nothing resident left to release")

    def test_controller_counts_our_purgeable_kv_as_available(self):
        from benchmarks.pressure.llm_load import BatchController
        sig = os.path.join(self.dir.name, "signals.csv")
        page = 16384
        with open(sig, "w") as f:
            f.write("page_size,total_pages,free_count,inactive_count,swapouts\n")
            f.write(f"{page},{(16 << 30) // page},{(8192 << 20) // page},0,0\n")
        self.eng.weights = None
        c = BatchController(self.eng, sig, "watermark", os.path.join(self.dir.name, "checks.csv"),
                            transient_mib=0, admission="always", release_to_volatile=True)
        self.addCleanup(c.log.close)
        self.kv.park_columns(self.cols)
        out = c.check("idle")
        vol = self.kv.volatile_bytes() / 2**20
        self.assertGreater(vol, 0)
        self.assertAlmostEqual(out["avail_mib"] - out["avail_os_mib"], vol)
        self.assertEqual(out["own_mib"], 0)
        self.assertEqual(out["swap_delta_mib"], 0)


if __name__ == "__main__":
    unittest.main()
