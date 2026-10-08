"""Experiment-wide .env constants are parsed and applied to every architecture."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from baham import config
from baham.agents.base import RealMemoryAgent, ToolSpec
from baham.models import Architecture


class ConfigConstantsTest(unittest.TestCase):
    def test_agent_temperature_parsing(self) -> None:
        with patch.dict("os.environ", {"AGENT_TEMPERATURE": "0.7"}, clear=False):
            self.assertAlmostEqual(config.agent_temperature(), 0.7)
        with patch.dict("os.environ", {"AGENT_TEMPERATURE": "-3"}, clear=False):
            self.assertEqual(config.agent_temperature(), 0.0)  # clamped
        with patch.dict("os.environ", {"AGENT_TEMPERATURE": "junk"}, clear=False):
            self.assertEqual(config.agent_temperature(), 0.0)  # safe fallback

    def test_experiment_seeds_parsing(self) -> None:
        with patch.dict("os.environ", {"BAHAM_SEEDS": "0,1,2"}, clear=False):
            self.assertEqual(config.experiment_seeds(), [0, 1, 2])
        with patch.dict("os.environ", {"BAHAM_SEEDS": " 4 , x , 5 "}, clear=False):
            self.assertEqual(config.experiment_seeds(), [4, 5])
        with patch.dict("os.environ", {"BAHAM_SEEDS": ""}, clear=False):
            self.assertEqual(config.experiment_seeds(), [0])  # never empty

    def test_enforce_horizon_parsing(self) -> None:
        for truthy in ("1", "true", "YES", "on"):
            with patch.dict(
                "os.environ", {"BAHAM_ENFORCE_HORIZON": truthy}, clear=False
            ):
                self.assertTrue(config.enforce_horizon())
        for falsy in ("0", "false", "", "no"):
            with patch.dict(
                "os.environ", {"BAHAM_ENFORCE_HORIZON": falsy}, clear=False
            ):
                self.assertFalse(config.enforce_horizon())


class AgentReadsTemperatureTest(unittest.TestCase):
    def test_agent_applies_env_temperature_to_every_call(self) -> None:
        seen: list[float] = []

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            seen.append(temperature)
            return {
                "content": '{"thought":"done","action":"finish","args":{},"final_answer":"ok"}',
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        tools = {"noop": ToolSpec("noop", "noop", {}, lambda _a: "ok")}
        with patch.dict("os.environ", {"AGENT_TEMPERATURE": "0.55"}, clear=False):
            agent = RealMemoryAgent(
                "goal", tools, architecture=Architecture.NO_MEMORY, max_steps=2
            )
            self.assertAlmostEqual(agent.temperature, 0.55)
            with patch("baham.agents.base.call_chat", side_effect=fake_chat):
                agent.run("forex", orchestrator="legacy")
        self.assertTrue(seen)
        self.assertTrue(all(abs(t - 0.55) < 1e-9 for t in seen))

    def test_explicit_temperature_overrides_env(self) -> None:
        with patch.dict("os.environ", {"AGENT_TEMPERATURE": "0.9"}, clear=False):
            agent = RealMemoryAgent(
                "goal", {}, architecture=Architecture.NO_MEMORY, temperature=0.1
            )
        self.assertAlmostEqual(agent.temperature, 0.1)


if __name__ == "__main__":
    unittest.main()
