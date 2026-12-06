"""Model-free checks for experiment 1a (pressure_score).   python -m tests.test_pressure_score"""

import json
import os
import tempfile
import unittest

import numpy as np

import pandas as pd

from benchmarks.pressure import features
from benchmarks.pressure.labels import label_run, seconds_to_next
from benchmarks.pressure.pressure import build_schedule


class ScheduleTest(unittest.TestCase):
    def test_step_starts_everything_at_once(self):
        s = build_schedule("step", 4)
        self.assertEqual([e[:2] for e in s], [(0.0, "start")] * 4)

    def test_ramp_is_spread_over_50_s(self):
        s = build_schedule("ramp", 5)
        self.assertEqual([round(e[0], 6) for e in s], [0, 10, 20, 30, 40])
        self.assertTrue(all(e[1] == "start" for e in s))

    def test_burst_three_cycles_of_six_seconds(self):
        s = build_schedule("burst", 2)
        starts = sorted(e[0] for e in s if e[1] == "start")
        stops = sorted(e[0] for e in s if e[1] == "stop")
        self.assertEqual(starts, [0, 0, 20, 20, 40, 40])
        self.assertEqual(stops, [6, 6, 26, 26, 46, 46])
        self.assertEqual(len({e[2] for e in s}), 6)     # every started process has its own id

    def test_saw_stops_each_cycle(self):
        s = build_schedule("saw", 5)
        stops = [e for e in s if e[1] == "stop"]
        self.assertEqual(sorted({e[0] for e in stops}), [25, 55])
        started = {e[2] for e in s if e[1] == "start"}
        self.assertEqual({e[2] for e in stops}, started)

    def test_controls(self):
        self.assertEqual(build_schedule("none", 0), [])
        self.assertEqual(build_schedule("cpu", 0), [(0.0, "start", 0)])
        with self.assertRaises(ValueError):
            build_schedule("ramp", 0)

    def test_window_scaling(self):
        s = build_schedule("burst", 1, window_s=30.0)
        self.assertEqual([e[0] for e in s], [0, 3, 10, 13, 20, 23])

    def test_random_method_uses_the_hog(self):
        from benchmarks.pressure.pressure import PressureRunner
        cmd = PressureRunner(method="random", shape="ramp")._cmd()
        self.assertIn("benchmarks.pressure.hog", cmd)
        self.assertIn("--timeout", cmd)
        self.assertEqual(PressureRunner(method="lfsr32", shape="ramp")._cmd()[0], "stress-ng")

    def test_hog_data_does_not_compress(self):
        import zlib
        from benchmarks.pressure.hog import fill_random
        buf = np.empty(4 * 2**20, dtype=np.uint8)
        fill_random(buf, seed=1)
        self.assertGreater(len(zlib.compress(buf.tobytes(), 6)) / buf.nbytes, 0.99)
        other = np.empty_like(buf)
        fill_random(other, seed=2)
        self.assertFalse(np.array_equal(buf[:4096], other[:4096]))   # different seeds, different pages

    def test_rand_set_refused(self):
        from benchmarks.pressure.pressure import PressureRunner
        with self.assertRaises(ValueError):
            PressureRunner(method="rand-set")


class SamplerTailTest(unittest.TestCase):
    def test_counts_cumulative_swapouts_and_skips_partial_rows(self):
        from benchmarks.pressure.run_control import SamplerTail
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "signals.csv")
            with open(path, "w") as f:
                f.write("t_mono,swapouts,page_size\r\n1.0,100,16384\r\n1.25,100,16")   # last row half written
            tail = SamplerTail(path)
            tail.poll()
            self.assertEqual(tail.last["swapouts"], "100")
            self.assertEqual(tail.swapped_out_mib(), 0.0)
            with open(path, "a") as f:
                f.write("384\r\n1.5,164,16384\r\n")
            tail.poll()
            self.assertEqual(tail.last["t_mono"], "1.5")
            self.assertEqual(tail.last["page_size"], "16384")
            self.assertAlmostEqual(tail.swapped_out_mib(), 64 * 16384 / 2**20)    # 64 pages = 1 MiB


class BatchPlanTest(unittest.TestCase):
    def test_plan_size_and_uniqueness(self):
        from benchmarks.pressure.run_batch import build_plan
        plan = build_plan()
        self.assertEqual(len(plan), 35)
        keys = {tuple(r[k] for k in ("shape", "method", "target_frac", "victim_data", "rep")) for r in plan}
        self.assertEqual(len(keys), 35)
        self.assertEqual(plan, build_plan())                       # fixed shuffle
        self.assertNotEqual([r["shape"] for r in plan[:4]], ["step"] * 4)

    def test_existing_runs_cover_slots(self):
        from benchmarks.pressure.run_batch import build_plan, status
        with tempfile.TemporaryDirectory() as d:
            def run(name, valid=True, complete=True, **settings):
                os.makedirs(os.path.join(d, name))
                with open(os.path.join(d, name, "meta.json"), "w") as f:
                    json.dump({"name": name, "valid": valid, "complete": complete, "settings": settings}, f)
            base = dict(victim_mib=1024, victim_data="mixed", rep=1)
            run("t1_1a_control_ramp", shape="ramp", method="random", target_frac=1.0, **base)
            run("t2_1a_control_none", shape="none", method="zero-one", target_frac=1.0, **base)   # method ignored
            run("t3_1a_control_ramp_bad", valid=False, shape="ramp", method="random", target_frac=1.0,
                victim_mib=1024, victim_data="mixed", rep=2)
            run("t4_1a_control_ramp_lfsr", shape="ramp", method="lfsr32", target_frac=1.0, **base)  # not planned
            st = status(build_plan(), d)
            done = {name for _, name in st if name}
            self.assertEqual(done, {"t1_1a_control_ramp", "t2_1a_control_none"})
            self.assertEqual(sum(1 for _, n in st if n is None), 33)


class ConfirmPlanTest(unittest.TestCase):
    def test_blocks(self):
        from benchmarks.pressure.run_batch import build_confirm_plan
        plan = build_confirm_plan(0.85, 0.8)
        self.assertEqual(len(plan), 70)
        self.assertEqual(plan, build_confirm_plan(0.85, 0.8))                 # fixed shuffle
        for b in range(1, 11):
            blk = [r for r in plan if r["block"] == b]
            self.assertEqual(sorted(r["position"] for r in blk), list(range(1, 8)))
            self.assertEqual(sorted(r["shape"] for r in blk).count("ramp"), 2)
            self.assertEqual(sum(r["shape"] == "saw" for r in blk), 2)
            self.assertEqual({r["victim_data"] for r in blk if r["shape"] == "ramp"}, {"mixed", "random"})
            self.assertTrue(all(r["target_frac"] == 0.85 for r in blk if r["shape"] in ("step", "burst")))
            self.assertTrue(all(r["rep"] == b for r in blk))
        self.assertEqual(sum(r["shape"] == "none" for r in plan), 5)
        self.assertEqual(sum(r["shape"] == "cpu" for r in plan), 5)
        first = [r["shape"] for r in plan if r["position"] == 1]
        self.assertGreater(len(set(first)), 2)                            # the first slot is not always one shape

    def test_block_is_matched(self):
        from benchmarks.pressure.run_batch import build_confirm_plan, status, blocks_in_boot
        plan = build_confirm_plan(0.85, 0.8)
        r = plan[0]
        with tempfile.TemporaryDirectory() as d:
            for name, block in (("a_1a_control_x", r["block"]), ("b_1a_control_x", r["block"] + 1)):
                os.makedirs(os.path.join(d, name))
                settings = {k: r[k] for k in ("shape", "method", "target_frac", "victim_mib", "victim_data", "rep")}
                with open(os.path.join(d, name, "meta.json"), "w") as f:
                    json.dump({"name": name, "valid": True, "complete": True, "boot": "B1",
                               "settings": {**settings, "block": block}}, f)
            st = status(plan, d)
            self.assertEqual([n for _, n in st if n], ["a_1a_control_x"])   # the other block does not count
            self.assertEqual(blocks_in_boot(d, "B1"), {r["block"], r["block"] + 1})
            self.assertEqual(blocks_in_boot(d, "B2"), set())

    def test_stage0(self):
        from benchmarks.pressure.run_batch import build_stage0_plan
        plan = build_stage0_plan()
        self.assertEqual(len(plan), 12)
        self.assertEqual(sorted(r["target_frac"] for r in plan if r["shape"] == "saw"), [0.7, 0.8, 0.9])


class Stage0Test(unittest.TestCase):
    def test_largest_load_that_harms_without_a_stop(self):
        from benchmarks.pressure.stage0 import block_growth, recommend
        rows = []
        for shape in ("step", "burst", "ramp", "saw"):
            for f in (0.7, 0.8, 0.9):
                stop = "swapped out" if (shape == "saw" and f == 0.9) else ""
                onsets = 0 if (shape == "burst" and f == 0.7) else 1
                rows.append({"shape": shape, "target_frac": f, "safety_stop": stop, "onsets": onsets,
                             "complete": True, "swap_start_mib": 0.0, "swap_end_mib": 100.0 * f})
        best, t = recommend(pd.DataFrame(rows))
        self.assertEqual(best, {"sudden": 0.9, "gradual": 0.8})
        # 2 ramp + 2 saw at 0.8, step + burst at 0.9
        self.assertAlmostEqual(block_growth(t, best), 4 * 80.0 + 2 * 90.0)


class FrozenTest(unittest.TestCase):
    def test_fixed_persist_and_random(self):
        from benchmarks.pressure import frozen
        t = np.arange(0.0, 5.0, 0.25)
        calm = pd.DataFrame({"run": "r", "t": t, "x": np.where((t >= 1) & (t < 1.5) | (t >= 3), 0.7, 0.1)})
        _, now = frozen.score({"kind": "fixed", "column": "x", "threshold": 0.6}, calm)
        _, held = frozen.score({"kind": "fixed", "column": "x", "threshold": 0.6, "persist_s": 1.0}, calm)
        self.assertEqual(int(now.sum()), 2 + 8)
        self.assertEqual(list(t[held]), [3.75, 4.0, 4.25, 4.5, 4.75])     # needs (t - 1, t] all above
        _, inv = frozen.score({"kind": "fixed", "column": "x", "sign": -1.0, "threshold": -0.2}, calm)
        self.assertEqual(int(inv.sum()), 10)                                # x <= 0.2
        _, r1 = frozen.score({"kind": "random", "rate": 0.5, "seed": 1}, calm)
        _, r2 = frozen.score({"kind": "random", "rate": 0.5, "seed": 1}, calm)
        self.assertTrue((r1 == r2).all())

    def test_zmean_skips_missing_features(self):
        from benchmarks.pressure import frozen
        calm = pd.DataFrame({"a": [0.5, 0.2, np.nan, np.nan], "b": [1.0, 1.0, 3.0, np.nan]})
        feats = [{"name": "a", "sign": -1.0, "mean": 0.5, "std": 0.1},     # less a -> higher score
                 {"name": "b", "sign": 1.0, "mean": 1.0, "std": 1.0}]
        s, alarm = frozen.score({"kind": "zmean", "features": feats, "threshold": 1.0}, calm)
        np.testing.assert_allclose(s[:3], [0.0, 1.5, 2.0])                 # row 3 uses b alone
        self.assertTrue(np.isnan(s[3]))                                     # every feature missing
        self.assertEqual(list(alarm), [False, True, True, False])


def synthetic_touches(slow_spans=(), stall_spans=(), end=100.0, rate=400, base_us=10.0, slow_us=500.0):
    t = np.arange(0.0, end, 1.0 / rate)
    keep = np.ones(len(t), bool)
    for a, b in stall_spans:
        keep &= ~((t >= a) & (t < b))
    t = t[keep]
    lat = np.full(len(t), base_us)
    for a, b in slow_spans:
        lat[(t >= a) & (t < b)] = slow_us
    return t, lat


class LabelTest(unittest.TestCase):
    def setUp(self):
        self.t_grid = np.arange(0.0, 100.0, 0.25)
        self.t_touch, self.lat = synthetic_touches(slow_spans=[(50, 55), (57, 58), (70, 71)],
                                                   stall_spans=[(85, 86.5)])
        self.df, self.onsets, self.base = label_run(self.t_grid, self.t_touch, self.lat, (0.0, 20.0), k=5.0)

    def at(self, t, col):
        return self.df.loc[np.isclose(self.df["t"], t), col].item()

    def test_base_is_the_quiet_p99(self):
        self.assertAlmostEqual(self.base, 10.0)

    def test_onsets(self):
        # A span starting at 50 s shows on the next grid point: the window (49, 50] holds one slow
        # touch of 400, the window (49.25, 50.25] holds 100.  57-58 is within 3 s of the 50-55
        # episode, so it is not a new onset.  The stall shows once the window has < 100 touches.
        self.assertEqual([round(x, 2) for x in self.onsets], [50.25, 70.25, 85.75])

    def test_calm_and_labels(self):
        self.assertEqual(self.at(45.0, "calm"), 1)
        self.assertEqual(self.at(45.0, "y_3"), 0)          # onset is 5 s away
        self.assertEqual(self.at(48.0, "y_3"), 1)          # onset 2.25 s away
        self.assertEqual(self.at(47.25, "y_3"), 1)         # exactly 3 s away: (t, t+3] includes it
        self.assertEqual(self.at(47.0, "y_3"), 0)
        self.assertEqual(self.at(56.0, "calm"), 0)         # less than 3 s after the slow span
        self.assertTrue(np.isnan(self.at(56.0, "y_3")))    # not calm: not a prediction sample
        self.assertEqual(self.at(62.0, "calm"), 1)

    def test_unobserved_future_is_unknown(self):
        last = self.df.loc[self.df["calm"] == 1, "t"].max()          # 99.75: the victim's last window
        self.assertAlmostEqual(self.at(last - 3.0, "observed_s"), 3.0)
        self.assertEqual(self.at(last - 3.0, "y_3"), 0)               # (t, t+3] fully observed, no onset
        self.assertTrue(np.isnan(self.at(last - 2.75, "y_3")))        # 2.75 s observed: unknown, not "no"
        self.assertEqual(self.at(last - 2.75, "y_1"), 0)

    def test_start_is_not_labelled(self):
        self.assertTrue(np.isnan(self.at(2.0, "calm")))    # less than 1 s window + 3 s calm history

    def test_absolute_definition(self):
        _, onsets, _ = label_run(self.t_grid, self.t_touch, self.lat, (0.0, 20.0), harm="abs", abs_us=400.0)
        self.assertEqual([round(x, 2) for x in onsets], [50.25, 70.25, 85.75])
        _, onsets, _ = label_run(self.t_grid, self.t_touch, self.lat, (0.0, 20.0), harm="abs", abs_us=1000.0)
        self.assertEqual([round(x, 2) for x in onsets], [85.75])          # only the stall is that slow

    def test_slowfrac_definition(self):
        _, onsets, _ = label_run(self.t_grid, self.t_touch, self.lat, (0.0, 20.0), harm="slowfrac")
        self.assertEqual([round(x, 2) for x in onsets], [50.25, 70.25, 85.75])

    def test_safety_stop_cuts_the_recording(self):
        df, onsets, _ = label_run(self.t_grid, self.t_touch, self.lat, (0.0, 20.0), k=5.0, t_end=60.0)
        self.assertEqual([round(x, 2) for x in onsets], [50.25])            # 70.25 and 85.75 are after the stop
        row = df.loc[np.isclose(df["t"], 45.0)].iloc[0]
        self.assertAlmostEqual(row["observed_s"], 15.0)
        self.assertTrue(np.isnan(df.loc[np.isclose(df["t"], 62.0), "calm"].item()))   # after the stop: unknown
        self.assertTrue(np.isnan(df.loc[np.isclose(df["t"], 58.0), "y_3"].item()))    # (58, 61] crosses it

    def test_seconds_to_next(self):
        out = seconds_to_next(np.array([0.0, 1.0, 5.0]), [1.0, 4.0])
        self.assertEqual(list(out), [1.0, 3.0, np.inf])


def synthetic_signals(n=40, dt=0.25, stale_rows=(), total=1_000_000, free=20_000, inactive=10_000, spec=30_000):
    rows = []
    for i in range(n):
        rows.append({"t_mono": i * dt, "stale": int(i in stale_rows), "level": 1, "swap_used_bytes": 0,
                     "total_pages": total, "page_size": 16384, "free_count": free + 100 * i,
                     "inactive_count": inactive, "speculative_count": spec, "compressor_page_count": 1000,
                     "total_uncompressed_pages_in_compressor": 3000,
                     "compressions": 1000 * i, "decompressions": 0, "swapouts": 0, "swapins": 0, "pageins": 0})
    for i in stale_rows:                     # a stale read repeats the previous counters
        for k in ("compressions", "free_count"):
            rows[i][k] = rows[i - 1][k]
    return pd.DataFrame(rows)


class FeatureTest(unittest.TestCase):
    def test_rates_skip_stale_rows(self):
        f = features.compute(synthetic_signals(stale_rows=(10,)))
        self.assertAlmostEqual(f.loc[5, "compress__rate"], 4000.0)
        self.assertAlmostEqual(f.loc[10, "compress__rate"], 4000.0)   # stale: carries the last fresh rate
        self.assertAlmostEqual(f.loc[11, "compress__rate"], 4000.0)   # 2000 pages over 0.5 s
        self.assertAlmostEqual(f.loc[20, "compress__ma1"], 4000.0)

    def test_level_changes(self):
        f = features.compute(synthetic_signals())
        self.assertAlmostEqual(f.loc[20, "avail__now"], (20_000 + 2000 + 10_000) / 1e6)
        self.assertAlmostEqual(f.loc[20, "avail__d1"], 400 / 1e6)     # 4 rows of +100 pages
        self.assertAlmostEqual(f.loc[20, "comp_ratio__now"], 3.0)
        self.assertTrue(np.isnan(f.loc[2, "avail__d1"]))               # no row 1 s back yet

    def test_old_score_versions_differ_only_in_avail(self):
        f = features.compute(synthetic_signals(n=8))
        row = f.iloc[-1]
        # fixed avail ~0.031 scores 0.6 on the avail term; with speculative ~0.061 only ~0.29
        self.assertGreater(row["old_score_fixed"], row["old_score_orig"])
        self.assertAlmostEqual(row["old_score_fixed"], 0.6)

    def test_groups_cover_features(self):
        self.assertEqual(len(features.FEATURES), len(set(features.FEATURES)))
        f = features.compute(synthetic_signals(n=8))
        for col in features.FEATURES:
            self.assertIn(col, f.columns)


def write_synthetic_run(root, name, shape, slow_starts, seed, lead=4.0, length=100.0, slow_us=500.0):
    """A run directory in the layout run_control writes: decompressions rise `lead` s before each
    slow span (3 s long); compressions are noise only."""
    rng = np.random.default_rng(seed)
    d = os.path.join(root, name)
    os.makedirs(d)
    t = np.arange(0.0, length, 0.25)
    dec_rate = 1000 + rng.normal(0, 100, len(t))
    for s0 in slow_starts:
        dec_rate[(t >= s0 - lead) & (t < s0 + 3)] = 20000
    comp_rate = 5000 + rng.normal(0, 2000, len(t)).clip(-4000)
    sig = synthetic_signals(n=len(t))
    sig["t_mono"] = t
    sig["decompressions"] = np.cumsum(dec_rate * 0.25)
    sig["compressions"] = np.cumsum(comp_rate * 0.25)
    sig.to_csv(os.path.join(d, "signals.csv"), index=False)
    tt, lat = synthetic_touches(slow_spans=[(s0, s0 + 3) for s0 in slow_starts], end=length, slow_us=slow_us)
    pd.DataFrame({"t_mono": tt, "lat_us": lat}).to_csv(os.path.join(d, "touches.csv"), index=False)
    pd.DataFrame({"t_mono": [0.0, 20.0, 80.0, 100.0],
                  "phase": ["baseline", "pressure", "recovery", "end"]}).to_csv(os.path.join(d, "phases.csv"), index=False)
    settings = {"shape": shape, "method": "zero-one", "target_frac": 1.0, "victim_mib": 1024,
                "victim_data": "mixed", "rep": seed}
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump({"settings": settings, "valid": True, "complete": True, "invalid_reasons": [],
                   "start_state": {"swap_used_mib": 100.0 * seed}, "boot": f"boot{seed // 2}"}, f)
    return d


class EvaluateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from benchmarks.pressure import dataset
        cls.tmp = tempfile.TemporaryDirectory()
        for i, (shape, starts) in enumerate([("step", [30, 60]), ("ramp", [40, 70]),
                                             ("step", [35, 65]), ("ramp", [45, 72])]):
            write_synthetic_run(cls.tmp.name, f"run{i}", shape, starts, seed=i)
        cls.rows, cls.runs = dataset.load_runs([cls.tmp.name])

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_loading(self):
        self.assertEqual(len(self.runs), 4)
        self.assertTrue(self.runs["used"].all())
        self.assertEqual(int(self.runs["onsets"].sum()), 8)
        self.assertEqual(set(self.rows["phase"]), {"baseline", "pressure", "recovery"})

    def test_decompress_is_found_and_noise_is_not(self):
        from benchmarks.pressure import evaluate as ev
        calm = ev.calm_rows(self.rows)
        events = ev.onset_events(self.rows)
        self.assertEqual([f[0] for f in ev.folds(calm)], ["ramp", "step"])     # leave one shape out
        res = {}
        for g in ("decompress", "compress"):
            score, thr = ev.oof_scores(calm, cols=ev.columns([g]))
            res[g] = ev.metrics(calm, events, score, thr)
        self.assertEqual(res["decompress"]["early_recall"], 1.0)
        self.assertGreater(res["decompress"]["median_lead_s"], 2.0)
        self.assertLess(res["compress"]["early_recall"], 0.5)
        self.assertLessEqual(res["decompress"]["false_alarm"], 0.1)

    def test_lead_stops_at_a_break(self):
        from benchmarks.pressure.evaluate import metrics
        t = np.arange(0.0, 20.0, 0.25)
        keep = ~((t > 8.0) & (t < 10.0))              # the victim was not calm in (8, 10)
        t = t[keep]
        calm = pd.DataFrame({"run": "r", "t": t, "to_onset": 20.0 - t, "observed_s": 30.0, "y_3": (20.0 - t <= 3).astype(float)})
        score = (((t >= 5) & (t <= 8)) | (t >= 10)).astype(float)
        events = pd.DataFrame({"run": ["r"], "t": [20.0]})
        m = metrics(calm, events, score, np.full(len(t), 0.5), lead_s=2.0)
        self.assertEqual(m["early_recall"], 1.0)
        self.assertAlmostEqual(m["median_lead_s"], 10.0)   # from 10 s, not from the earlier alarm at 5 s

    def test_no_calm_row_at_decision_time_is_a_miss(self):
        from benchmarks.pressure.evaluate import metrics
        t = np.arange(0.0, 15.0, 0.25)                # calm rows stop 5 s before the onset
        calm = pd.DataFrame({"run": "r", "t": t, "to_onset": 20.0 - t, "observed_s": 30.0, "y_3": 0.0})
        events = pd.DataFrame({"run": ["r"], "t": [20.0]})
        m = metrics(calm, events, np.ones(len(t)), np.full(len(t), 0.5), lead_s=2.0)
        self.assertEqual(m["early_recall"], 0.0)

    def test_event_table_agrees_with_metrics(self):
        from benchmarks.pressure import evaluate as ev
        calm = ev.calm_rows(self.rows)
        events = ev.onset_events(self.rows)
        score, thr = ev.oof_scores(calm, cols=ev.columns(["decompress"]))
        m = ev.metrics(calm, events, score, thr)
        tab = ev.event_table(calm, events, (score >= thr) & np.isfinite(score))
        self.assertAlmostEqual(tab["hit"].mean(), m["early_recall"])
        self.assertAlmostEqual(tab.loc[tab["hit"], "lead_s"].median(), m["median_lead_s"])

    def test_alarm_episodes(self):
        from benchmarks.pressure.evaluate import alarm_episodes
        t = np.arange(0.0, 40.0, 0.25)
        calm = pd.DataFrame({"run": "r", "t": t, "to_onset": np.where(t < 30, 30.0 - t, np.inf),
                             "observed_s": 39.75 - t})
        alarm = ((t >= 5) & (t < 7)) | ((t >= 25) & (t < 26)) | (t >= 38)
        ep = alarm_episodes(calm, alarm)
        self.assertEqual(list(ep["kind"]), ["false", "true", "unknown"])   # 7 s: onset 23 s away; 26 s: 4 s away
        self.assertAlmostEqual(ep.loc[0, "end"], 6.75)

    def test_confirm_applies_the_frozen_file(self):
        from benchmarks.pressure import confirm
        with tempfile.TemporaryDirectory() as d:          # the frozen harm rule is absolute: > 1 ms
            for i, (shape, starts) in enumerate([("step", [30, 60]), ("ramp", [40, 70]),
                                                 ("step", [35, 65]), ("ramp", [45, 72])]):
                write_synthetic_run(d, f"run{i}", shape, starts, seed=i, slow_us=2000.0)
            r = confirm.analyse([d])
        self.assertEqual(int(r["info"]["eligible"].sum()), 4)
        self.assertEqual(int(r["info"]["first_in_boot"].sum()), 2)            # runs 0, 2 open boots 0, 1
        self.assertEqual(len(r["tab"]), 8)
        self.assertEqual(set(r["verdicts"]), {"H1a", "H1b", "H2"})
        prim = r["tests"][r["tests"]["subset"] == "primary"]
        self.assertEqual(int(prim.loc[prim["b"] == "B_level", "events"].iloc[0]), 4)   # the ramp events
        self.assertTrue(r["tab"]["warnable"].all())                             # all after the 20 s pressure start

    def test_threshold_respects_ties(self):
        from benchmarks.pressure.evaluate import threshold
        score = np.array([0.0] * 60 + [0.5] * 35 + [0.8] * 5, float)
        thr = threshold(score, np.ones(100, bool), fa=0.05)
        self.assertGreater(thr, 0.5)                  # 0.5 itself would alarm on 40%
        self.assertLess(thr, 0.51)                    # but anything just above it is allowed:
        self.assertLessEqual((score >= thr).mean(), 0.05)
        self.assertTrue(0.6 >= thr)                   # a test score of 0.6 must alarm
        self.assertEqual(threshold(np.array([0.2, 0.3]), np.ones(2, bool), fa=1.0), 0.2)

    def test_nested_selection_holds_out_each_shape(self):
        from types import SimpleNamespace
        from benchmarks.pressure.analyze import Study, nested_selection
        a = SimpleNamespace(horizon=3.0, lead=2.0, far=10.0, fa=0.05)
        study = Study.from_rows(self.rows, a)
        inner = study.subset((study.calm["shape"] != "step").to_numpy())
        self.assertEqual(set(inner.calm["shape"]), {"ramp"})
        self.assertEqual(set(inner.events["run"]), set(inner.calm["run"]) & set(study.events["run"]))
        score, thr, picks = nested_selection(study, ["decompress", "compress", "avail"])
        self.assertEqual(list(picks["held_out"]), ["ramp", "step"])
        self.assertTrue((picks["selected"] == "decompress").all())
        self.assertTrue(np.isfinite(score).all())

    def test_exported_formula_reproduces_the_model(self):
        from types import SimpleNamespace
        from benchmarks.pressure.analyze import Study, fit_formula
        study = Study.from_rows(self.rows, SimpleNamespace(horizon=3.0, lead=2.0, far=10.0, fa=0.05))
        f = fit_formula(study, ["decompress", "avail"])
        self.assertLess(f["reproduction_max_abs_diff"], 1e-9)
        self.assertEqual([x["log1p"] for x in f["features"]], [True, True, True, False, False, False])
        json.dumps(f)                                  # plain JSON, nothing sklearn-specific

    def test_fixed_score_threshold(self):
        from benchmarks.pressure import evaluate as ev
        calm = ev.calm_rows(self.rows)
        score, thr = ev.oof_scores(calm, fixed="old_score_fixed")
        self.assertTrue(np.isfinite(thr).all())
        self.assertTrue(np.array_equal(score, calm["old_score_fixed"].to_numpy(float)))


if __name__ == "__main__":
    unittest.main()
