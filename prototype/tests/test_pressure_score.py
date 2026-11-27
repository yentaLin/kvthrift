"""Model-free checks for experiment 1a (pressure_score).   python -m tests.test_pressure_score"""

import unittest

from pressure_score.pressure import build_schedule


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

    def test_rand_set_refused(self):
        from pressure_score.pressure import PressureRunner
        with self.assertRaises(ValueError):
            PressureRunner(method="rand-set")


if __name__ == "__main__":
    unittest.main()
