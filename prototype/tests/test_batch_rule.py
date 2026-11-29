import math
import unittest

from pressure_score.batch_rule import BatchRule

TOTAL = 16384.0            # F = 1638.4, R = 1024, T = 512: line at 3174.4 MiB + new KV


def rule(mode="ttx", **kw):
    kw.setdefault("reclaim_mibps", 180.0)       # the numbers below were worked out with u = 180
    kw.setdefault("slopes", 1)                  # one slope: the arithmetic stays readable
    return BatchRule(mode, TOTAL, **kw)


class BatchRuleTest(unittest.TestCase):
    def test_hold_when_room_and_no_drop(self):
        r = rule()
        out = r.check(0.0, 5000.0, 500.0, 100.0, 5.0)
        self.assertEqual(out["reason"], "hold")
        self.assertTrue(math.isinf(out["ttx_s"]))

    def test_below_releases_whole_batches(self):
        r = rule("watermark")
        out = r.check(0.0, 3000.0, 500.0, 100.0, 5.0)          # M = 3000 - 3174.4 - 100 = -274.4
        self.assertEqual(out["reason"], "below")
        self.assertEqual(out["release_mib"], 2 * 192.0)

    def test_own_growth_is_not_an_external_drop(self):
        r = rule()
        r.check(0.0, 6000.0, 500.0, 0.0, 1.0)
        out = r.check(5.0, 5500.0, 1000.0, 0.0, 1.0)            # avail fell exactly by our KV growth
        self.assertEqual(out["r_mibps"], 0.0)

    def test_external_drop_fires_early_only_in_ttx_mode(self):
        for mode, want in (("ttx", "early"), ("watermark", "hold")):
            r = rule(mode)
            r.check(0.0, 5000.0, 500.0, 0.0, 1.0)
            out = r.check(2.0, 4400.0, 500.0, 0.0, 1.0)         # 300 MiB/s from someone else
            # M = 4400 - 3174.4 = 1225.6, TTX = 4.09 s; L = 1 + 192/180 = 2.07 s -> hold
            self.assertEqual(out["reason"], "hold")
            out = r.check(4.0, 3700.0, 500.0, 0.0, 1.0)         # M = 525.6, r = 350, TTX = 1.5 s <= L
            self.assertEqual(out["reason"], want)
            self.assertTrue(out["cannot_keep_up"])

    def test_noise_below_floor_is_ignored(self):
        r = rule()
        r.check(0.0, 3500.0, 500.0, 0.0, 10.0)
        out = r.check(2.0, 3420.0, 500.0, 0.0, 10.0)            # 40 MiB/s < 50
        self.assertEqual(out["r_mibps"], 0.0)
        self.assertEqual(out["reason"], "hold")

    def test_interval_after_release_is_skipped_but_history_kept(self):
        r = rule()
        r.check(0.0, 5000.0, 1000.0, 0.0, 1.0)
        r.check(2.0, 4800.0, 1000.0, 0.0, 1.0)                  # 100 MiB/s
        r.released()                                             # own drops now, avail may rise later
        out = r.check(4.0, 4800.0, 808.0, 0.0, 1.0)              # would read as +96 MiB/s: skipped
        self.assertEqual(out["r_mibps"], 100.0)                  # the slope before the release survives
        out = r.check(6.0, 4600.0, 808.0, 0.0, 1.0)
        self.assertEqual(out["r_mibps"], 100.0)

    def test_rate_needs_min_gap(self):
        r = rule()
        r.check(0.0, 5000.0, 500.0, 0.0, 1.0)
        out = r.check(0.5, 4000.0, 500.0, 0.0, 1.0)
        self.assertEqual(out["r_mibps"], 0.0)

    def test_rate_is_median_of_recent_slopes(self):
        r = rule(slopes=3)
        for t, a in ((0, 6000), (1, 5900), (2, 5300), (3, 5200)):   # 100, 600 (one jump), 100 MiB/s
            out = r.check(float(t), float(a), 500.0, 0.0, 1.0)
        self.assertEqual(out["r_mibps"], 100.0)

    def test_dynamic_equals_watermark_without_trend(self):
        for avail in (5000.0, 3300.0, 3000.0):
            w = rule("watermark").check(0.0, avail, 500.0, 0.0, 1.0)
            d = rule("dynamic").check(0.0, avail, 500.0, 0.0, 1.0)
            self.assertEqual(w["release_mib"], d["release_mib"])

    def test_dynamic_adds_at_most_one_batch_and_acts_below_the_line(self):
        r = rule("dynamic")
        r.check(0.0, 3500.0, 500.0, 0.0, 1.0)
        out = r.check(2.0, 2900.0, 500.0, 0.0, 1.0)              # 300 MiB/s, M = -274.4, H = 2.07 s
        self.assertEqual(out["reason"], "below")
        self.assertEqual(out["extra_mib"], 192.0)                # r * H = 620 MiB, capped at one batch
        self.assertEqual(out["extra_batches"], 1)
        self.assertEqual(out["release_mib"], 3 * 192.0)          # watermark would ask for 2

    def test_dynamic_starts_above_the_line_when_trend_eats_the_room(self):
        r = rule("dynamic")
        r.check(0.0, 3400.0, 500.0, 0.0, 1.0)
        out = r.check(2.0, 3274.4, 500.0, 0.0, 1.0)              # 62.8 MiB/s, M = 100, r * H = 130
        self.assertEqual(out["reason"], "dynamic")
        self.assertEqual(out["release_mib"], 192.0)

    def test_shortfall_compares_mib(self):
        r = rule("dynamic")
        r.check(0.0, 3174.4, 500.0, 0.0, 1.0)
        out = r.check(2.0, 2974.4, 500.0, 0.0, 1.0, releasable_mib=50.0)   # M = -200, r = 100, H = 2.07
        self.assertAlmostEqual(out["projected_need_mib"], 100 * (1 + 192 / 180) + 200, places=3)
        self.assertAlmostEqual(out["shortfall_mib"], out["projected_need_mib"] - 50.0, places=3)

    def test_old_slopes_expire(self):
        r = rule("dynamic", max_age_s=10.0)
        r.check(0.0, 5000.0, 500.0, 0.0, 1.0)
        out = r.check(2.0, 4600.0, 500.0, 0.0, 1.0)              # 200 MiB/s while the app grows
        self.assertEqual(out["r_mibps"], 200.0)
        for t in (4.0, 8.0, 12.0):                               # every later interval starts with our release
            r.released()
            out = r.check(t, 4600.0, 500.0, 0.0, 1.0)
        self.assertEqual(out["r_mibps"], 200.0 if 12.0 - 2.0 <= 10.0 else 0.0)
        r.released()
        out = r.check(13.0, 4600.0, 500.0, 0.0, 1.0)             # the ramp slope ended 11 s ago: expired
        self.assertEqual(out["r_mibps"], 0.0)
        self.assertEqual(out["extra_batches"], 0)

    def test_dynamic_reports_watermark_share(self):
        r = rule("dynamic")
        r.check(0.0, 3500.0, 500.0, 0.0, 1.0)
        out = r.check(2.0, 2900.0, 500.0, 0.0, 1.0)              # watermark part: 2 batches
        self.assertEqual(out["base_release_mib"], 2 * 192.0)
        self.assertEqual(out["release_mib"] - out["base_release_mib"], 192.0)

    def test_levels(self):
        # M = 3174.4 - 3174.4 - need of the turn; r from two readings 2 s apart
        def run(avail_now, releasable, protected=0.0, weights=4500.0, allow=True, drop=0.0):
            r = rule("dynamic", tiers=True, allow_weights=allow)
            r.check(0.0, avail_now + drop, 500.0, 0.0, 1.0)
            return r.check(2.0, avail_now, 500.0, 0.0, 1.0, releasable, protected, weights)
        self.assertEqual(run(4000.0, 1000.0)["level"], 0)                     # room, no trend
        out = run(3074.4, 1000.0)                                              # need 100 <= Q
        self.assertEqual((out["level"], out["release_mib"]), (1, 192.0))
        out = run(2674.4, 1000.0)                                              # need 500: Q < need <= KV
        self.assertEqual(out["level"], 2)
        self.assertTrue(out["whole_conversations"])
        self.assertAlmostEqual(out["release_mib"], 576.0)                     # the batch rule asked for more
        out = run(2174.4, 600.0, protected=100.0)                              # need 1000 > KV 600
        self.assertEqual(out["level"], 3)
        self.assertTrue(out["include_protected"])
        self.assertAlmostEqual(out["release_mib"], 1152.0)                    # the batch rule's own share
        self.assertAlmostEqual(out["weights_mib"], 1000.0 - 600.0 - 100.0)
        self.assertEqual(run(2174.4, 600.0, allow=False)["weights_mib"], 0.0)
        out = run(2174.4, 0.0, weights=100.0)                                  # never more than is loaded
        self.assertEqual(out["weights_mib"], 100.0)

    def test_trend_counts_in_need(self):
        r = rule("dynamic", tiers=True)
        r.check(0.0, 3974.4, 500.0, 0.0, 1.0)
        out = r.check(2.0, 3574.4, 500.0, 0.0, 1.0, 5000.0)                  # M = 400, r = 200, H = 2.07
        self.assertAlmostEqual(out["need_full_mib"], 200 * (1 + 192 / 180) - 400, places=3)
        self.assertEqual(out["level"], 1)

    def test_resume_needs_room_for_the_weights(self):
        r = rule("dynamic", tiers=True, allow_weights=True)
        line = 0.10 * TOTAL + 1024.0
        self.assertFalse(r.resume_ok(line + 1000.0, 1500.0))
        self.assertTrue(r.resume_ok(line + 1500.0 + 512.0 + 0.1, 1500.0))

    def test_level3_moves_only_what_is_needed(self):
        # the reviewer's case: 200 MiB missing, little unprotected KV, 1024 MiB protected
        r = rule("watermark", tiers=True, allow_weights=True)
        out = r.check(0.0, 2974.4, 500.0, 0.0, 1.0, 50.0, 1024.0, 4500.0)   # M = -200, no trend
        self.assertEqual(out["level"], 3)
        self.assertEqual(out["release_mib"], 384.0)                           # 2 batches (the watermark share), not 1074
        self.assertEqual(out["weights_mib"], 0.0)                             # KV covers it: no weights

    def test_weights_cooldown_after_reload(self):
        r = rule("watermark", tiers=True, allow_weights=True, weights_cooldown_s=60.0)
        out = r.check(0.0, 2174.4, 500.0, 0.0, 1.0, 100.0, 0.0, 4500.0)      # M = -1000, KV 100
        self.assertGreater(out["weights_mib"], 0.0)
        r.weights_reloaded(10.0)
        out = r.check(30.0, 2174.4, 500.0, 0.0, 1.0, 100.0, 0.0, 4500.0)
        self.assertTrue(out["weights_blocked"])
        self.assertEqual(out["weights_mib"], 0.0)
        out = r.check(71.0, 2174.4, 500.0, 0.0, 1.0, 100.0, 0.0, 4500.0)
        self.assertGreater(out["weights_mib"], 0.0)

    def test_transient_grows_with_context(self):
        r = rule("watermark", transient_per_token_mib=0.25)
        out = r.check(0.0, 5000.0, 500.0, 0.0, 1.0, context_tokens=1000)
        self.assertEqual(out["transient_mib"], 512.0)                         # short: the floor T0
        out = r.check(2.0, 5000.0, 500.0, 0.0, 1.0, context_tokens=4000)
        self.assertEqual(out["transient_mib"], 1000.0)
        self.assertAlmostEqual(out["M_mib"], 5000.0 - 0.10 * TOTAL - 1024.0 - 1000.0, places=6)


if __name__ == "__main__":
    unittest.main()
