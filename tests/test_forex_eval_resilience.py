"""A long forex evaluation survives a failing task and can resume."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from baham.agents.forex import ForexAgentResult
from baham.forex_evaluation import run_forex_evaluation
from baham.models import Architecture, BudgetRegime

TASKS = Path("data/tasks/long_horizon_forex.jsonl")


def _ok(task, **kwargs) -> ForexAgentResult:
    return ForexAgentResult(
        agent_type="forex",
        goal=task.goal,
        architecture=str(kwargs.get("architecture", "baham")),
        budget_regime="balanced",
        success=True,
        final_answer="ok",
        steps=3,
        token_cost=300,
        task_id=task.task_id,
        score=1.0,
        checks_passed=len(task.success_checks),
        checks_total=len(task.success_checks),
        delayed_recall_success=1.0,
        early_checks=list(task.early_checks or []),
    )


class ResilienceTest(unittest.TestCase):
    def _run(self, out: Path, fake, resume: bool = False):
        with patch("baham.forex_evaluation.run_forex_task", side_effect=fake):
            return run_forex_evaluation(
                TASKS,
                out,
                architectures=[Architecture.BAHAM],
                budget_regimes=[BudgetRegime.BALANCED],
                model="mock",
                limit=2,
                seeds=[0],
                enforce_horizon=False,
                resume=resume,
            )

    def test_failure_is_recorded_and_run_continues_then_resume_retries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            tasks_seen: list[str] = []

            def flaky(task, **kwargs):
                tasks_seen.append(task.task_id)
                if task.task_id.startswith("t02"):
                    raise RuntimeError("Model API HTTP 503: upstream busy")
                return _ok(task, **kwargs)

            rows = self._run(out, flaky)
            self.assertEqual(len(rows), 2)  # did not crash at t02
            saved = json.loads((out / "summary.json").read_text())
            errored = [r for r in saved if r["error"]]
            self.assertEqual(len(errored), 1)
            self.assertEqual(errored[0]["task_id"], "t02_trade_evaluation")
            self.assertIn("503", errored[0]["error"])
            self.assertEqual(errored[0]["success"], 0.0)

            retried: list[str] = []

            def healthy(task, **kwargs):
                retried.append(task.task_id)
                return _ok(task, **kwargs)

            rows = self._run(out, healthy, resume=True)
            self.assertEqual(retried, ["t02_trade_evaluation"])  # only the errored cell
            saved = json.loads((out / "summary.json").read_text())
            self.assertEqual(len(saved), 2)
            self.assertFalse(any(r["error"] for r in saved))

    def test_manifest_records_full_condition(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._run(out, _ok)
            extra = json.loads((out / "manifest.json").read_text())
            blob = json.dumps(extra)
            for key in (
                "agent_temperature",
                "rule_gate",
                "harness_steering",
                "enforce_horizon",
            ):
                self.assertIn(key, blob)


if __name__ == "__main__":
    unittest.main()
