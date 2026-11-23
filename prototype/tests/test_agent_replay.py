"""Model-free checks for fair pressure events and paired agent measurements."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace as NS

from experiments.agent_replay import ARMS, dispatch_lateness_ms, ready_time
from experiments.agent_replay_report import request_lateness, round_order
from experiments import agent_replay_report as report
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
        self.assertEqual(ready_time({"session": "a", "t": 0, "tool_wait_s": 3}, {"a": -2}), 1)

    def test_dispatch_lateness_excludes_tool_wait(self):
        ready = ready_time({"session": "a", "t": 7, "tool_wait_s": 3}, {"a": 8})
        self.assertEqual(dispatch_lateness_ms(ready, ready), 0)
        self.assertEqual(dispatch_lateness_ms(11.25, ready), 250)
        self.assertEqual(request_lateness({"t": "11.25", "dependency_ready_s": "11", "lateness_ms": "4250"}), 250)
        self.assertEqual(request_lateness({"lateness_ms": "20"}), 20)

    def test_formal_round_accepts_no_ssd_restores_but_checks_releases_per_arm(self):
        request = {"session": "a", "scheduled_s": "7", "returning": "1", "tool_wait_s": "3",
                   "ttft_ms": "10", "request_ms": "20", "recomputed_tokens": "0", "lateness_ms": "0"}
        runs = {
            policy: ({"round": 1, "policy": policy, "boot": "test-boot", "scripted": False,
                      "hold_mib": 4, "victim_mib": 4, "start_footprint": 1024,
                      "starting_swap": 0, "post_warmup_swap": 0,
                      "run_started_s": 2 * i, "run_finished_s": 2 * i + 1}, [], {"a:1": request})
            for i, policy in enumerate(ARMS)
        }
        results = {
            policy: {"policy": policy, "released_kv_mib": i, "restored_cells": 0, "dropped_returns": 0,
                     "background_slowdown": 1.1, "holder_peak_mib": 4, "survival_fit_sha256": "test-fit"}
            for i, policy in enumerate(ARMS)
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(report, "read_run", side_effect=lambda path: runs[path.name]),
            patch.object(report, "summarize", side_effect=lambda meta, *_: results[meta["policy"]]),
            patch.object(report, "plot"),
        ):
            target = Path(tmp) / "formal"
            with patch("sys.argv", ["report", *ARMS, "--formal", "--out", str(target)]):
                report.main()
            observed = json.loads((target / "checks.json").read_text())["1"]["release_and_restore_by_arm"]
            for policy in ARMS[1:]:
                self.assertEqual(observed[policy], {"release_observed": True, "ssd_restore_observed": False})
            results[ARMS[2]]["released_kv_mib"] = 0
            with patch("sys.argv", ["report", *ARMS, "--formal", "--out", str(Path(tmp) / "invalid")]):
                with self.assertRaisesRegex(ValueError, f"missing release in {ARMS[2]}"):
                    report.main()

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
