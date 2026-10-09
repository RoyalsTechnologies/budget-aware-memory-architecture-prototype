"""The horizon floor makes a delayed-recall probe's designed delay actually elapse.

T1_T18 tasks are designed as 40-step memory probes (memory_required_at=40), but
without enforcement the agent finishes in ~4 steps, so the realized delay is ~3,
not 39. These tests prove that `horizon_floor` refuses the early finish until the
designed step, injects genuine intervening memory, and still lets the run finish
with the early fact restated -- verified offline with a mocked model so it needs
no API keys.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from baham.agents.base import RealMemoryAgent, ToolSpec
from baham.models import Architecture


def _one_tool() -> dict[str, ToolSpec]:
    def observe(_args: dict) -> str:
        return "market observation: EUR_USD stable."

    return {
        "observe": ToolSpec("observe", "observe the market", {}, observe),
    }


def _finish_always_model(fact: str):
    """A model that tries to finish on the very first turn, restating `fact`."""

    def fake_chat(messages, model=None, temperature=0, timeout=120):
        return {
            "content": (
                '{"thought":"done","action":"finish","args":{},'
                f'"final_answer":"Report: {fact}"}}'
            ),
            "usage": {"total_tokens": 10},
            "latency_ms": 1,
        }

    return fake_chat


class HorizonFloorTest(unittest.TestCase):
    def _run(self, orchestrator: str) -> RealMemoryAgent:
        agent = RealMemoryAgent(
            "Monitor the portfolio. Standing rule: EUR exposure limit is 30 percent.",
            _one_tool(),
            architecture=Architecture.NO_MEMORY,
            max_steps=10,
            horizon_floor=8,
        )
        with patch(
            "baham.agents.base.call_chat",
            side_effect=_finish_always_model("EUR exposure limit is 30 percent"),
        ):
            result = agent.run("forex", orchestrator=orchestrator)
        self.assertIn("30 percent", result.final_answer)
        return agent, result

    def test_floor_is_a_noop_by_default(self) -> None:
        agent = RealMemoryAgent(
            "do the task",
            _one_tool(),
            architecture=Architecture.NO_MEMORY,
            max_steps=10,
        )
        with patch(
            "baham.agents.base.call_chat",
            side_effect=_finish_always_model("done"),
        ):
            result = agent.run("forex", orchestrator="legacy")
        # No floor: the model finishes on the first turn, as before.
        self.assertLessEqual(result.steps, 2)
        self.assertEqual(agent._horizon_ticks, 0)

    def test_legacy_floor_forces_horizon_and_injects_monitoring(self) -> None:
        agent, result = self._run("legacy")
        # The designed delay elapses instead of a 1-step finish.
        self.assertGreaterEqual(result.steps, 8)
        # Early finishes were refused, and each refusal injected a monitoring tick.
        blocked = [log for log in result.logs if log.action == "blocked_finish"]
        self.assertGreaterEqual(len(blocked), 7)
        self.assertGreaterEqual(agent._horizon_ticks, 7)

    def test_langgraph_floor_forces_horizon_and_injects_monitoring(self) -> None:
        try:
            agent, result = self._run("langgraph")
        except unittest.SkipTest:
            raise
        self.assertGreaterEqual(result.steps, 8)
        blocked = [log for log in result.logs if log.action == "blocked_finish"]
        self.assertGreaterEqual(len(blocked), 7)
        self.assertGreaterEqual(agent._horizon_ticks, 7)


class BahamFinishOnceRespectsHorizonTest(unittest.TestCase):
    """BA-HAM's finish-once hard stop must not pre-empt the horizon or its finish turn.

    Regression for the pilot where BA-HAM, with a finish nudge already shown,
    stopped at the floor step without ever writing its final report while every
    baseline finished at that step.
    """

    def _run(self, orchestrator: str):
        agent = RealMemoryAgent(
            "Monitor the portfolio. Standing rule: EUR exposure limit is 30 percent.",
            _one_tool(),
            architecture=Architecture.BAHAM,
            max_steps=10,
            horizon_floor=8,
        )
        agent._baham_finish_nudged = True
        with (
            patch.object(agent, "_baham_should_nudge_finish", return_value=True),
            patch(
                "baham.agents.base.call_chat",
                side_effect=_finish_always_model("EUR exposure limit is 30 percent"),
            ),
        ):
            return agent.run("forex", orchestrator=orchestrator)

    def _check(self, orchestrator: str) -> None:
        result = self._run(orchestrator)
        self.assertEqual(result.logs[-1].action, "finish")
        self.assertEqual(result.logs[-1].step, 8)
        self.assertIn("30 percent", result.final_answer)

    def test_legacy(self) -> None:
        self._check("legacy")

    def test_langgraph(self) -> None:
        self._check("langgraph")


class UnsatisfiableGateTerminatesTest(unittest.TestCase):
    """A rule gate the model never satisfies must still terminate (no hang).

    Regression for the langgraph "stuck on a task" bug: a refused finish used to
    route to "retry" (same step, no increment), so a weak model that never
    restated the rule spun llm->llm until the graph recursion limit. It must now
    advance and stop at max_steps.
    """

    def _run(self, orchestrator: str) -> None:
        tools = {"noop": ToolSpec("noop", "noop", {}, lambda _a: "ok")}
        # Rule gate on; model NEVER restates "30 percent", so the gate always
        # refuses the finish.
        agent = RealMemoryAgent(
            "Standing rule: EUR exposure limit is 30 percent. REJECT if breached.",
            tools,
            architecture=Architecture.BAHAM,
            max_steps=6,
            policy_rule_assist=True,
        )

        def never_restates(messages, model=None, temperature=0, timeout=120):
            return {
                "content": '{"thought":"x","action":"finish","args":{},"final_answer":"EUR_USD looks fine."}',
                "usage": {"total_tokens": 5},
                "latency_ms": 1,
            }

        with patch("baham.agents.base.call_chat", side_effect=never_restates):
            result = agent.run("forex", orchestrator=orchestrator)
        # Terminates (did not raise / hang) and is bounded by max_steps.
        self.assertLessEqual(result.steps, 6)
        self.assertGreaterEqual(result.steps, 1)

    def test_legacy_terminates(self) -> None:
        self._run("legacy")

    def test_langgraph_terminates(self) -> None:
        self._run("langgraph")


if __name__ == "__main__":
    unittest.main()
