"""Strict comparison mode: the model's own answer is scored and no harness assist runs.

The fidelity audits found that the shared harness wrote log facts into every
final answer and steered actions from the full log, which neutralised the
memory mechanisms under test. Each test fails if strict mode lets one of those
paths back in, or if legacy (non-strict) behaviour changes.
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from baham.agents.base import RealMemoryAgent, compact_observation_for_prompt
from baham.budgets import get_budget
from baham.models import Architecture, BudgetRegime

try:  # unittest discover -s tests
    from test_adaptive_rag_paper import GOAL, FakeChat, live_tools
except ImportError:  # python -m unittest tests.test_strict_comparison
    from tests.test_adaptive_rag_paper import GOAL, FakeChat, live_tools


def act(action: str, args: dict | None = None, **extra) -> str:
    return json.dumps({"thought": "t", "action": action, "args": args or {}, **extra})


FINISH_HOLD = act("finish", final_answer="HOLD")
ACCOUNT = act("account_summary")


def run(arch: str, script: list[str], *, strict: bool, max_steps: int = 4, **kw):
    agent = RealMemoryAgent(
        GOAL,
        live_tools(),
        architecture=arch,
        budget_regime="balanced",
        max_steps=max_steps,
        strict_comparison=strict,
        **kw,
    )
    chat = FakeChat(script)
    with patch("baham.agents.base.call_chat", side_effect=chat):
        result = agent.run("forex", orchestrator="langgraph")
    return agent, chat, result


class StrictComparisonTest(unittest.TestCase):
    def test_strict_scores_the_models_own_answer(self):
        for arch in ("budgeted_retrieval", "fixed_rag", "baham"):
            _, _, result = run(arch, [ACCOUNT, FINISH_HOLD], strict=True)
            self.assertEqual(result.final_answer, "HOLD", arch)

    def test_legacy_mode_still_salvages(self):
        # Non-strict behaviour is unchanged: log facts are appended.
        _, _, result = run("fixed_rag", [ACCOUNT, FINISH_HOLD], strict=False)
        self.assertIn("100901.98", result.final_answer)

    def test_unfinished_run_has_no_answer_and_fails(self):
        _, _, result = run("budgeted_retrieval", [ACCOUNT], strict=True, max_steps=3)
        self.assertFalse(result.success)
        self.assertEqual(result.final_answer, "")

    def test_strict_forces_every_assist_off(self):
        agent, _, _ = run(
            "fixed_rag",
            [FINISH_HOLD],
            strict=True,
            harness_steering=True,
            policy_rule_assist=True,
        )
        self.assertFalse(agent.harness_steering)
        self.assertFalse(agent.policy_rule_assist)

    def test_repeated_actions_are_not_rejected(self):
        _, _, result = run(
            "budgeted_retrieval", [ACCOUNT, ACCOUNT, ACCOUNT, FINISH_HOLD], strict=True
        )
        repeats = [log for log in result.logs if log.action == "account_summary"]
        self.assertEqual(len(repeats), 3)
        for log in repeats:
            self.assertNotIn("Rejected repeated action", log.observation)

    def test_no_progress_hints_in_prompts(self):
        _, chat, _ = run(
            "fixed_rag", [ACCOUNT, ACCOUNT, FINISH_HOLD], strict=True, max_steps=4
        )
        for ctx in chat.agent_calls:
            text = "\n".join(m["content"] for m in ctx)
            self.assertNotIn("Next required call", text)
            self.assertNotIn("Required next workflow", text)

    def test_compaction_hints_off_without_steering(self):
        instruments = json.dumps(
            {"instruments": [{"name": f"P{i}_USD"} for i in range(30)]}
        )
        budget = get_budget(BudgetRegime.BALANCED)
        with_hints = compact_observation_for_prompt(
            instruments,
            architecture=Architecture.FIXED_RAG,
            budget=budget,
            action="list_instruments",
        )
        without = compact_observation_for_prompt(
            instruments,
            architecture=Architecture.FIXED_RAG,
            budget=budget,
            action="list_instruments",
            hints=False,
        )
        self.assertIn("next_action_hint", with_hints)
        self.assertNotIn("next_action_hint", without)

    def test_baham_only_nudges_off(self):
        agent, chat, _ = run("baham", [ACCOUNT, ACCOUNT, FINISH_HOLD], strict=True)
        self.assertFalse(agent._baham_should_nudge_finish())
        self.assertFalse(agent._baham_should_hard_stop(99))
        for ctx in chat.agent_calls:
            text = "\n".join(m["content"] for m in ctx)
            self.assertNotIn("Prefer action=finish", text)
            self.assertNotIn("Completed tools", text)


if __name__ == "__main__":
    unittest.main()


class MixedComparisonRefusedTest(unittest.TestCase):
    def test_paper_baselines_with_other_architectures_require_strict_mode(self):
        import tempfile
        from pathlib import Path

        from baham.forex_evaluation import run_forex_evaluation

        with patch.dict("os.environ", {"BAHAM_STRICT_COMPARISON": "false"}):
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "BAHAM_STRICT_COMPARISON"):
                    run_forex_evaluation(
                        Path("data/tasks/long_horizon_forex.jsonl"),
                        Path(tmp),
                        architectures=[
                            Architecture.BUDGETED_RETRIEVAL,
                            Architecture.BAHAM,
                        ],
                        limit=1,
                        seeds=[0],
                    )
