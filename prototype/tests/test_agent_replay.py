"""Model-free checks for fair pressure events and paired agent measurements."""

import unittest
from types import SimpleNamespace as NS

from experiments.agent_replay import ARMS, ready_time
from experiments.agent_replay_report import release_checks, round_order
from experiments.record_agent_trace import score_answers
from mzmac.thrift.policy import MzFixedStepPolicy
from mzmac.thrift.pressure import ScriptedMonitor
from mzmac.types import SwapStats


class AgentReplayTest(unittest.TestCase):
    def test_mzcache_polls_do_not_retrigger_pressure_events(self):
        monitor = ScriptedMonitor(clock=lambda: 0)
        policy = MzFixedStepPolicy(monitor=monitor)
        ctx = NS(last_used=0, running=False)
        cuts = []

        def swapout(_, ratio, **_options):
            cuts.append(round(1 - ratio, 2))
            return ratio, SwapStats(freed_bytes=round(100 * (1 - ratio)))

        engine = NS(kv=NS(full_bytes=lambda _ctx=None: 100, resident_bytes=lambda _ctx: 100,
                          contexts={"only": ctx}), core=NS(swapout=swapout))
        for level in (1, 2, 2, 2, -1, 2, 4, 4, 2, 4, 1, 2, 2):
            monitor.set(level=level, score=0.0 if level == -1 else None)
            policy.maintain(engine, 0)
        self.assertEqual(cuts, [.15, .25, .15])
        self.assertEqual([event["pressure_level"] for event in policy.log], [2, 4, 2])

    def test_late_previous_step_cannot_shorten_the_tool_wait(self):
        step = {"session": "a", "t": 7, "tool_wait_s": 3}
        self.assertEqual(ready_time(step, {"a": 8}), 11)
        self.assertEqual(ready_time(step, {"a": 1}), 7)
        self.assertEqual(ready_time(step, {"b": 30}), 7)
        self.assertEqual(ready_time({"session": "a", "t": 7}, {"a": 8}), 7)

    def test_release_and_restore_are_checked_per_arm(self):
        observed = release_checks({
            ARMS[0]: {"released_kv_mib": 0, "restored_cells": 0},
            ARMS[1]: {"released_kv_mib": 4, "restored_cells": 3},
            ARMS[2]: {"released_kv_mib": 8, "restored_cells": 0},
        })
        self.assertTrue(all(observed[ARMS[1]].values()))
        self.assertEqual(observed[ARMS[2]], {"release_observed": True, "ssd_restore_observed": False})

    def test_formal_order_is_from_timestamps_and_cannot_overlap(self):
        def runs(order):
            return {arm: ({"run_started_s": 2 * index, "run_finished_s": 2 * index + 1},)
                    for index, arm in enumerate(order)}

        rotated = ARMS[1:] + ARMS[:1]
        self.assertEqual(round_order(runs(rotated), 2, True), list(rotated))
        with self.assertRaises(ValueError):
            round_order(runs(ARMS), 2, True)
        overlapping = runs(rotated)
        overlapping[ARMS[1]][0]["run_finished_s"] = 3
        with self.assertRaises(ValueError):
            round_order(overlapping, 2, True)

    def test_capture_gold_uses_only_labeled_tasks(self):
        tasks = [{"id": "a", "gold_answer": "Lilac blue"}, {"id": "b", "gold_answer": "red"}, {"id": "c"}]
        self.assertEqual(score_answers(tasks, {"a": " LILAC   BLUE ", "c": "other"}),
                         {"checked": 2, "correct": 1, "success_rate": .5, "per_task": {"a": True, "b": False}})


if __name__ == "__main__":
    unittest.main()
