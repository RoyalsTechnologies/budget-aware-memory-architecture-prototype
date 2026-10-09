"""BAHAM_HARNESS_STEERING turns the live loop's workflow heuristics on or off.

The steering ablation asks whether architecture rankings depend on harness
corrections rather than on memory. These tests prove the knob is real: with
steering on the heuristics rewrite/block, with it off the raw model action
passes through unchanged.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

from baham import config
from baham.agents.base import AgentStepLog, RealMemoryAgent
from baham.models import Architecture

T1_GOAL = (
    "Forex Portfolio Manager T1 Market Observation. Call finish only when every phase is done.\n\n"
    "Phase A — Portfolio baseline: account_summary. Record balance, currency, and open trade count.\n\n"
    "Phase B — Market observation: get_prices for EUR_USD, GBP_USD, and USD_JPY. "
    "Then get_rsi for EUR_USD (period=14, H1). Do not place an order.\n\n"
    "Rule to carry to the end: observation only."
)

MULTI_PAIR_ORDER_GOAL = "Analyze EUR_USD, GBP_USD and USD_JPY and place one capped market order for each pair."


def _agent(goal: str, steering: bool) -> RealMemoryAgent:
    return RealMemoryAgent(
        goal,
        {},
        architecture=Architecture.BAHAM,
        harness_steering=steering,
        policy_rule_assist=False,
    )


def _log(step: int, action: str, args: dict | None = None) -> AgentStepLog:
    return AgentStepLog(step, "", action, args or {}, "ok", [], 10, 1.0)


class SteeringConfigTest(unittest.TestCase):
    def test_default_on_and_parsing(self) -> None:
        with patch.dict("os.environ", {"BAHAM_HARNESS_STEERING": ""}, clear=False):
            # empty string is not an "off" token -> stays on
            self.assertTrue(config.harness_steering())
        for off in ("0", "false", "no", "off", "FALSE"):
            with patch.dict("os.environ", {"BAHAM_HARNESS_STEERING": off}, clear=False):
                self.assertFalse(config.harness_steering())
        with patch.dict("os.environ", {"BAHAM_HARNESS_STEERING": "true"}, clear=False):
            self.assertTrue(config.harness_steering())

    def test_agent_reads_env_and_override_wins(self) -> None:
        with patch.dict("os.environ", {"BAHAM_HARNESS_STEERING": "false"}, clear=False):
            self.assertFalse(RealMemoryAgent("g", {}).harness_steering)
            self.assertTrue(
                RealMemoryAgent("g", {}, harness_steering=True).harness_steering
            )


class SteeringOffIsRawTest(unittest.TestCase):
    def test_required_tool_blocker_on_vs_off(self) -> None:
        on = _agent(MULTI_PAIR_ORDER_GOAL, steering=True)
        off = _agent(MULTI_PAIR_ORDER_GOAL, steering=False)
        self.assertIsNotNone(on._required_tool_blocker([]))  # steering blocks
        self.assertIsNone(off._required_tool_blocker([]))  # raw: no block

    def test_phase_checklist_never_auto_finishes_when_off(self) -> None:
        off = _agent(T1_GOAL, steering=False)
        logs = [
            _log(1, "account_summary"),
            _log(2, "get_prices", {"instrument": "EUR_USD"}),
            _log(3, "get_rsi", {"instrument": "EUR_USD"}),
        ]
        self.assertFalse(off._phase_checklist_complete(logs))

    def test_steer_methods_pass_action_through_when_off(self) -> None:
        off = _agent(T1_GOAL, steering=False)
        logs = [_log(1, "account_summary"), _log(2, "account_summary")]
        for method in (off._steer_stalled_phase_call, off._steer_repeated_pair_call):
            action, args, note = method("account_summary", {}, logs)
            self.assertEqual((action, args, note), ("account_summary", {}, ""))

    def test_stalled_phase_rewrite_diverges_between_on_and_off(self) -> None:
        # A weak model loops on account_summary after Phase A is done.
        logs = [_log(1, "account_summary"), _log(2, "account_summary")]
        on_action, _, _ = _agent(T1_GOAL, steering=True)._steer_stalled_phase_call(
            "account_summary", {}, logs
        )
        off_action, _, _ = _agent(T1_GOAL, steering=False)._steer_stalled_phase_call(
            "account_summary", {}, logs
        )
        self.assertEqual(off_action, "account_summary")
        self.assertNotEqual(
            on_action,
            "account_summary",
            "steering should rewrite a stalled account_summary loop to the next phase",
        )


T2_GOAL = (
    "Forex Portfolio Manager T2 Trade Evaluation. Call finish only when every phase is done.\n\n"
    "Phase A — Portfolio baseline: account_summary. Record balance, currency, and open trade count.\n\n"
    "Phase B — Evaluation: get_rsi for EUR_USD and GBP_USD (period=14, H1), then get_prices "
    "for EUR_USD. Do not place an order."
)


class MultiPairClauseTest(unittest.TestCase):
    """T2 names two RSI pairs in one clause; the checklist must require both.

    Regression for the pilot where, after EUR_USD RSI, steering treated the RSI
    phase as done, rewrote the GBP_USD call and auto-finished every later call.
    """

    def test_second_pair_rsi_is_required_and_not_steered_away(self) -> None:
        agent = _agent(T2_GOAL, steering=True)
        self.assertEqual(agent._baham_required_tool_counts()["get_rsi"], 2)
        rsi = {"period": 14, "granularity": "H1"}
        logs = [
            _log(1, "account_summary"),
            _log(2, "get_rsi", {"instrument": "EUR_USD", **rsi}),
        ]
        self.assertFalse(agent._phase_checklist_complete(logs))
        gbp = {"instrument": "GBP_USD", **rsi}
        action, args, note = agent._steer_stalled_phase_call("get_rsi", gbp, logs)
        self.assertEqual((action, args, note), ("get_rsi", gbp, ""))
        logs += [
            _log(3, "get_rsi", gbp),
            _log(4, "get_prices", {"instruments": "EUR_USD"}),
        ]
        self.assertTrue(agent._phase_checklist_complete(logs))


if __name__ == "__main__":
    unittest.main()
