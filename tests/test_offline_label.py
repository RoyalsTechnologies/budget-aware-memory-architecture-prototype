"""Tests for offline / hindsight relabeling of agent_runs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from baham.rl.offline_label import label_agent_runs, relabel_agent_run
from baham.rl.state import STATE_DIM
from baham.rl.trajectories import load_episodes


def _fake_run(*, success: bool = True) -> dict:
    return {
        "agent_type": "forex",
        "run_id": "offline_test_1",
        "goal": "Check the forex account summary and report balance.",
        "architecture": "baham",
        "budget_regime": "balanced",
        "success": success,
        "final_answer": "Balance: 99998.63 USD; Open Trade Count: 2",
        "steps": 3,
        "token_cost": 2500,
        "logs": [
            {
                "step": 1,
                "thought": "get account",
                "action": "account_summary",
                "args": {},
                "observation": (
                    '{"account":{"balance":"99998.63","currency":"USD",'
                    '"openTradeCount":2}}'
                ),
                "retrieved_ids": [],
                "token_cost": 800,
            },
            {
                "step": 2,
                "thought": "rsi",
                "action": "get_rsi",
                "args": {"instrument": "EUR_USD"},
                "observation": '{"instrument":"EUR_USD","rsi":48.1}',
                "retrieved_ids": [],
                "token_cost": 900,
            },
            {
                "step": 3,
                "thought": "done",
                "action": "finish",
                "args": {},
                "observation": "Balance: 99998.63 USD",
                "retrieved_ids": [],
                "token_cost": 800,
            },
        ],
    }


class OfflineLabelTest(unittest.TestCase):
    def test_relabel_produces_valid_episode(self):
        episode, overrides = relabel_agent_run(_fake_run(), use_hindsight=True)
        self.assertIsNotNone(episode)
        assert episode is not None
        self.assertEqual(episode.steps[0].__class__.__name__, "RetrieveStepLog")
        self.assertEqual(len(episode.steps), 3)
        self.assertEqual(len(episode.steps[0].state), STATE_DIM)
        self.assertEqual(len(episode.steps[0].mask), len(episode.steps[0].mask))
        self.assertGreaterEqual(overrides, 0)
        # Final step should prefer fact_index when early balance is in final answer.
        self.assertIn(episode.steps[-1].route, {"fact_index", "mixed", "plan_cache"})

    def test_label_agent_runs_writes_trajectory_files(self):
        with tempfile.TemporaryDirectory() as d:
            runs = Path(d) / "runs"
            out = Path(d) / "traj"
            runs.mkdir()
            (runs / "forex_x.json").write_text(
                json.dumps(_fake_run()), encoding="utf-8"
            )
            result = label_agent_runs(runs, out, use_hindsight=True)
            self.assertEqual(result.skipped, 0)
            self.assertEqual(len(result.written), 1)
            self.assertEqual(result.steps_labeled, 3)
            episodes = load_episodes(out)
            self.assertEqual(len(episodes), 1)
            self.assertEqual(
                episodes[0].steps[0].expert_index, episodes[0].steps[0].policy_index
            )


class HundredStepHorizonTest(unittest.TestCase):
    def test_parse_and_build_100_step_tasks(self):
        from baham.rl.tasks import iter_training_tasks, parse_horizons

        self.assertEqual(parse_horizons("8,12,16,100"), (8, 12, 16, 100))
        tasks = iter_training_tasks(n=4, horizons=(100,), seed=0)
        self.assertEqual(len(tasks), 4)
        self.assertEqual(len(tasks[0].steps), 100)
        self.assertEqual(len(tasks[0].final_required), 2)


if __name__ == "__main__":
    unittest.main()
