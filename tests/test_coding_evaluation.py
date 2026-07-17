import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from baham.agents.build_workspace import prepare_build_workspace, scan_workspace_text
from baham.agents.coding import load_coding_tasks
from baham.coding_evaluation import aggregate_by_architecture, run_coding_evaluation
from baham.config import PROJECT_ROOT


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
            self.assertEqual(len(rows), 9)  # 1 task × 3 arch × 3 regimes
            self.assertTrue((out / "eval" / "summary.csv").exists())
            self.assertTrue((out / "eval" / "manifest.json").exists())
            agg = aggregate_by_architecture(rows)
            self.assertIn("baham", agg)

    def test_early_recall_scans_workspace_files(self):
        with TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "app").mkdir()
            (ws / "app" / "config.py").write_text("DEFAULT_LOCALE='en'\n", encoding="utf-8")
            text = scan_workspace_text(ws)
            self.assertIn("DEFAULT_LOCALE", text)


if __name__ == "__main__":
    unittest.main()
