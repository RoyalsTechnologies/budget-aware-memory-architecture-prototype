from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from baham.agents.forex import (
    DEFAULT_LONG_HORIZON_MAX_STEPS,
    ForexTask,
    _score_forex_answer,
    load_forex_tasks,
)


class ForexTasksTest(unittest.TestCase):
    def test_load_long_horizon_forex_tasks_file(self):
        path = Path("data/tasks/long_horizon_forex.jsonl")
        tasks = load_forex_tasks(path)
        self.assertGreaterEqual(len(tasks), 2)
        self.assertTrue(all(t.long_horizon for t in tasks))
        self.assertTrue(all(t.max_steps >= 30 for t in tasks))
        self.assertTrue(all(t.success_checks for t in tasks))
        self.assertTrue(all(t.early_checks for t in tasks))

    def test_load_forex_tasks_from_temp_jsonl(self):
        row = {
            "task_id": "fx_test",
            "goal": "Phase A then finish",
            "success_checks": ["RSI"],
            "max_steps": 120,
            "long_horizon": True,
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tasks.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            tasks = load_forex_tasks(path)
        self.assertEqual(len(tasks), 1)
        task = tasks[0]
        self.assertIsInstance(task, ForexTask)
        self.assertEqual(task.task_id, "fx_test")
        self.assertEqual(task.max_steps, 120)
        self.assertEqual(task.early_checks, [])

    def test_score_forex_answer_normalizes_currency(self):
        score, passed, total = _score_forex_answer(
            "Account balance is 99998.63 USD with RSI for EUR_USD.",
            ["99998.63", "EUR_USD", "missing"],
        )
        self.assertEqual(total, 3)
        self.assertEqual(passed, 2)
        self.assertAlmostEqual(score, 2 / 3)

    def test_score_forex_answer_requires_final_report_and_aliases(self):
        from baham.agents.base import AgentStepLog

        logs = [
            AgentStepLog(
                1,
                "",
                "get_rsi",
                {"instrument": "USDCAD", "granularity": "H4"},
                '{"instrument": "USD_CAD", "rsi": 52.57, "granularity": "H4"}',
                [],
                0,
                0.0,
            ),
            AgentStepLog(
                2,
                "",
                "account_summary",
                {},
                '{"account": {"openTradeCount": 35, "balance": "100901.98"}}',
                [],
                0,
                0.0,
            ),
        ]
        score, passed, total = _score_forex_answer(
            (
                "Finish the goal. currency=USD; balance=100901.98; "
                "USDCAD RSI 52.57 on H4; open trade count 35"
            ),
            ["USDCAD", "RSI", "open trade", "H4"],
            logs=logs,
        )
        self.assertEqual(total, 4)
        self.assertEqual(passed, 4)
        self.assertEqual(score, 1.0)

        _score, omitted_passed, _total = _score_forex_answer(
            "Finish the goal. currency=USD; balance=100901.98",
            ["USDCAD", "RSI", "open trade", "H4"],
            logs=logs,
        )
        self.assertEqual(omitted_passed, 0)

    def test_default_long_horizon_max_steps(self):
        self.assertGreaterEqual(DEFAULT_LONG_HORIZON_MAX_STEPS, 100)
