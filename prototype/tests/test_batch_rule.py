import math
import unittest

from pressure_score.batch_rule import BatchRule

TOTAL = 16384.0            # F = 1638.4, R = 1024, T = 512: line at 3174.4 MiB + new KV


def rule(mode="ttx", **kw):
    kw.setdefault("reclaim_mibps", 180.0)       # the numbers below were worked out with u = 180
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

    def test_release_clears_rate_history(self):
        r = rule()
        r.check(0.0, 5000.0, 1000.0, 0.0, 1.0)
        r.released()                                             # own drops now, avail may rise later
        out = r.check(2.0, 5000.0, 808.0, 0.0, 1.0)
        self.assertEqual(out["r_mibps"], 0.0)

    def test_rate_needs_min_gap(self):
        r = rule()
        r.check(0.0, 5000.0, 500.0, 0.0, 1.0)
        out = r.check(0.5, 4000.0, 500.0, 0.0, 1.0)
        self.assertEqual(out["r_mibps"], 0.0)


if __name__ == "__main__":
    unittest.main()
