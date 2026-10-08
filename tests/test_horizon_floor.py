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


if __name__ == "__main__":
    unittest.main()
