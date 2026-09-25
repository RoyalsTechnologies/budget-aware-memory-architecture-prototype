import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from baham.agents.build_workspace import prepare_build_workspace, scan_workspace_text
from baham.agents.coding import load_coding_tasks
from baham.coding_evaluation import (
    BENCHMARK_ARCHITECTURES,
    aggregate_by_architecture,
    run_coding_evaluation,
)
from baham.config import PROJECT_ROOT
from baham.models import BudgetRegime


class CodingEvaluationTest(unittest.TestCase):
    def test_load_long_horizon_app_tasks(self):
        tasks = load_coding_tasks(PROJECT_ROOT / "data/tasks/long_horizon_apps.jsonl")
        self.assertGreaterEqual(len(tasks), 3)
        self.assertTrue(all(t.allow_write for t in tasks))
        self.assertTrue(all(t.max_steps >= 80 for t in tasks))

    def test_prepare_build_workspace_copies_template(self):
        tasks = load_coding_tasks(PROJECT_ROOT / "data/tasks/long_horizon_apps.jsonl")
        with TemporaryDirectory() as d:
            ws = prepare_build_workspace(tasks[0], Path(d))
            self.assertTrue((ws / "README.md").exists())

    def test_run_coding_evaluation_writes_summary(self):
        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": (
                    '{"thought":"finish","action":"finish","args":{},'
                    '"final_answer":"Built app/ package with argparse add list done and tests/test_todo.py"}'
                ),
                "usage": {"total_tokens": 20},
                "latency_ms": 1,
            }

        with TemporaryDirectory() as d:
            out = Path(d)
            task_file = out / "one_task.jsonl"
            task_file.write_text(
                Path(PROJECT_ROOT / "data/tasks/long_horizon_apps.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
                + "\n",
                encoding="utf-8",
            )
            with patch("baham.agents.base.call_chat", side_effect=fake_chat):
                rows = run_coding_evaluation(
                    task_file,
                    out / "eval",
                    limit=1,
                )
            # 1 task × every benchmark architecture × every budget regime.
            expected_rows = len(BENCHMARK_ARCHITECTURES) * len(list(BudgetRegime))
            self.assertEqual(len(rows), expected_rows)
            self.assertTrue((out / "eval" / "summary.csv").exists())
            self.assertTrue((out / "eval" / "manifest.json").exists())
            agg = aggregate_by_architecture(rows)
            self.assertIn("baham", agg)
            self.assertIn("ci95_cost", agg["baham"])
            self.assertEqual(agg["baham"]["seed_count"], 1.0)

    def test_run_coding_evaluation_supports_repeated_seeds(self):
        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": (
                    '{"thought":"finish","action":"finish","args":{},'
                    '"final_answer":"Built app/ package with argparse add list done and tests/test_todo.py"}'
                ),
                "usage": {"total_tokens": 20},
                "latency_ms": 1,
            }

        with TemporaryDirectory() as d:
            out = Path(d)
            task_file = out / "one_task.jsonl"
            task_file.write_text(
                Path(PROJECT_ROOT / "data/tasks/long_horizon_apps.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
                + "\n",
                encoding="utf-8",
            )
            with patch("baham.agents.base.call_chat", side_effect=fake_chat):
                rows = run_coding_evaluation(
                    task_file,
                    out / "eval",
                    architectures=[],
                    budget_regimes=[BudgetRegime.BALANCED],
                    limit=1,
                    seeds=[0, 1],
                )
            expected_rows = len(BENCHMARK_ARCHITECTURES) * 2
            self.assertEqual(len(rows), expected_rows)
            self.assertEqual(sorted({r.seed for r in rows}), [0, 1])
            manifest = (out / "eval" / "manifest.json").read_text(encoding="utf-8")
            self.assertIn('"seeds": [', manifest)
            agg = aggregate_by_architecture(rows)
            self.assertEqual(agg["baham"]["seed_count"], 2.0)

    def test_early_recall_scans_workspace_files(self):
        with TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "app").mkdir()
            (ws / "app" / "config.py").write_text(
                "DEFAULT_LOCALE='en'\n", encoding="utf-8"
            )
            text = scan_workspace_text(ws)
            self.assertIn("DEFAULT_LOCALE", text)

    def test_infer_early_recall_checks_from_forex_logs(self):
        from baham.coding_evaluation import (
            infer_early_recall_checks,
            measure_agent_delayed_recall,
        )

        logs = [
            type(
                "Log",
                (),
                {
                    "action": "account_summary",
                    "observation": '{"account":{"balance":"99999.09","currency":"USD"}}',
                },
            )(),
            type(
                "Log",
                (),
                {
                    "action": "get_rsi",
                    "observation": "EUR_USD RSI=42 neutral",
                },
            )(),
            type("Log", (), {"action": "finish", "observation": "done"})(),
        ]
        checks = infer_early_recall_checks(logs, "Analyze EUR_USD")
        self.assertIn("99999.09", checks)
        self.assertIn("EUR_USD", checks)
        self.assertNotIn("USD", checks)  # bare currency is too weak
        score, used = measure_agent_delayed_recall(
            logs=logs,
            final_answer="Account balance 99999.09 USD; EUR_USD RSI was 42.",
            goal="Analyze EUR_USD",
        )
        self.assertEqual(score, 1.0)
        self.assertTrue(used)

    def test_currency_formatting_does_not_break_delayed_recall(self):
        from baham.coding_evaluation import measure_agent_delayed_recall

        logs = [
            type(
                "Log",
                (),
                {
                    "action": "account_summary",
                    "observation": '{"account":{"balance":"99998.63","currency":"USD"}}',
                },
            )(),
            type("Log", (), {"action": "finish", "observation": "done"})(),
        ]
        score, checks = measure_agent_delayed_recall(
            logs=logs,
            final_answer="Account Summary:\n- Balance: $99,998.63 USD\n- Open Trade Count: 2",
            goal="Check the forex account summary",
        )
        self.assertIn("99998.63", checks)
        self.assertEqual(score, 1.0)

    def test_account_goal_ignores_wandering_market_tools(self):
        """Account-summary goals must not require EUR_USD if the agent wanders."""
        from baham.coding_evaluation import measure_agent_delayed_recall

        logs = [
            type(
                "Log",
                (),
                {
                    "action": "account_summary",
                    "observation": '{"account":{"balance":"99998.63","openTradeCount":2}}',
                },
            )(),
            type(
                "Log",
                (),
                {
                    "action": "get_rsi",
                    "observation": '{"instrument":"EUR_USD","rsi":48.15}',
                },
            )(),
            type("Log", (), {"action": "finish", "observation": "done"})(),
        ]
        score, checks = measure_agent_delayed_recall(
            logs=logs,
            final_answer="Balance: $99,998.63 USD; open trades: 2",
            goal="Check the forex account summary and report balance, currency, and open trade count.",
        )
        self.assertIn("99998.63", checks)
        self.assertNotIn("EUR_USD", checks)
        self.assertEqual(score, 1.0)

        # Wandering finish that drops the balance still fails recall.
        score_bad, _ = measure_agent_delayed_recall(
            logs=logs,
            final_answer="Completed after get_rsi for EUR_USD.",
            goal="Check the forex account summary and report balance, currency, and open trade count.",
        )
        self.assertEqual(score_bad, 0.0)

    def test_forgot_early_facts_scores_zero(self):
        from baham.coding_evaluation import measure_agent_delayed_recall

        logs = [
            type(
                "Log",
                (),
                {
                    "action": "account_summary",
                    "observation": '{"account":{"balance":"99999.09"}}',
                },
            )(),
            type(
                "Log",
                (),
                {"action": "get_prices", "observation": "EUR_USD bid=1.08"},
            )(),
            type("Log", (), {"action": "finish", "observation": "done"})(),
        ]
        score, checks = measure_agent_delayed_recall(
            logs=logs,
            final_answer="Trade completed. No further details.",
            goal="Analyze EUR_USD",
        )
        self.assertTrue(checks)
        self.assertEqual(score, 0.0)

    def test_aggregate_skips_unmeasured_delayed_recall(self):
        from baham.web.app import _mean_delayed_recall

        rows = [
            {
                "delayed_recall_success": 0.0,
                "delayed_recall_measured": 0,
            },
            {
                "delayed_recall_success": 1.0,
                "delayed_recall_measured": 1,
            },
        ]
        self.assertEqual(_mean_delayed_recall(rows), 1.0)
        # Legacy eval rows without the flag still count as measured.
        self.assertEqual(
            _mean_delayed_recall([{"delayed_recall_success": 0.5}]),
            0.5,
        )


if __name__ == "__main__":
    unittest.main()
