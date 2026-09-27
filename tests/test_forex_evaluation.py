import unittest
from pathlib import Path

from baham.agents.forex import ForexTask, load_forex_tasks
from baham.forex_evaluation import _task_with_step_cap


class ForexEvaluationTests(unittest.TestCase):
    def test_defense_task_file_loads_two_tasks(self) -> None:
        tasks = load_forex_tasks(Path("data/tasks/defense_forex.jsonl"))
        self.assertEqual(len(tasks), 2)
        self.assertEqual(tasks[0].task_id, "fx001_portfolio_audit_defense")
        self.assertEqual(tasks[0].task_type, "PORTFOLIO_SUMMARY")
        self.assertFalse(tasks[0].allow_orders)
        self.assertEqual(tasks[1].max_steps, 40)

    def test_step_cap_overrides_task_horizon(self) -> None:
        task = ForexTask(
            task_id="t",
            goal="g",
            success_checks=["RSI"],
            early_checks=["balance"],
            task_type="RISK_VALIDATION",
            expected_action="REJECT",
            relevant_memory_ids=["M001"],
            delay=46,
            is_memory_probe=True,
            max_steps=200,
        )
        capped = _task_with_step_cap(task, 16)
        self.assertEqual(capped.max_steps, 16)
        self.assertEqual(task.max_steps, 200)
        self.assertEqual(capped.task_type, "RISK_VALIDATION")
        self.assertEqual(capped.expected_action, "REJECT")
        self.assertEqual(capped.relevant_memory_ids, ["M001"])
        self.assertEqual(capped.delay, 46)
        self.assertTrue(capped.is_memory_probe)
        self.assertEqual(_task_with_step_cap(task, None).max_steps, 200)


if __name__ == "__main__":
    unittest.main()
