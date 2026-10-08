from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from baham.agents.forex import (
    DEFAULT_LONG_HORIZON_MAX_STEPS,
    ForexTask,
    _score_forex_answer,
    forex_tools,
    load_forex_tasks,
)


class ForexTasksTest(unittest.TestCase):
    def test_load_long_horizon_forex_tasks_file(self):
        path = Path("data/tasks/long_horizon_forex.jsonl")
        tasks = load_forex_tasks(path)
        ids = [t.task_id for t in tasks]
        portfolio_ids = [
            "t01_market_observation",
            "t02_trade_evaluation",
            "t03_position_opening",
            "t04_position_monitoring",
            "t05_position_closing",
            "t06_exposure_check",
            "t07_risk_validation",
            "t08_stop_loss_management",
            "t09_strategy_selection",
            "t10_hedge_management",
            "t11_policy_update",
            "t12_event_handling",
            "t13_conditional_instruction",
            "t14_rebalancing",
            "t15_preference_compliance",
            "t16_conflict_resolution",
            "t17_portfolio_summary",
            "t18_audit_explanation",
        ]
        self.assertEqual(len(tasks), 18)
        self.assertEqual(ids, portfolio_ids)
        portfolio = [t for t in tasks if t.task_id in portfolio_ids]
        self.assertEqual(len(portfolio), 18)
        self.assertEqual(
            [t.portfolio_task_tags for t in portfolio],
            [[f"T{n}"] for n in range(1, 19)],
        )
        self.assertTrue(all(t.long_horizon for t in tasks))
        self.assertTrue(all(t.max_steps >= 30 for t in tasks))
        self.assertTrue(all(t.success_checks for t in tasks))
        self.assertTrue(all(t.early_checks for t in tasks))
        self.assertTrue(all(not t.allow_orders for t in portfolio))

    def test_load_forex_tasks_from_temp_jsonl(self):
        row = {
            "task_id": "fx_test",
            "goal": "Phase A then finish",
            "success_checks": ["RSI"],
            "task_type": "RISK_VALIDATION",
            "expected_action": "REJECT",
            "relevant_memory_ids": ["M001"],
            "memory_created_at": 4,
            "memory_required_at": 50,
            "delay": 46,
            "is_memory_probe": True,
            "difficulty": "delayed_recall",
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
        self.assertEqual(task.task_type, "RISK_VALIDATION")
        self.assertEqual(task.expected_action, "REJECT")
        self.assertEqual(task.relevant_memory_ids, ["M001"])
        self.assertEqual(task.delay, 46)
        self.assertTrue(task.is_memory_probe)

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
        # Label checks bind to observed RSI and non-zero open-trade count.
        self.assertEqual(total, 5)
        self.assertEqual(passed, 5)
        self.assertEqual(score, 1.0)

        _score, omitted_passed, _total = _score_forex_answer(
            "Finish the goal. currency=USD; balance=100901.98",
            ["USDCAD", "RSI", "open trade", "H4"],
            logs=logs,
        )
        self.assertEqual(omitted_passed, 0)

    def test_analyze_all_pairs_places_one_best_signal_order(self):
        class FakeForexClient:
            def __init__(self):
                self.orders = []

            def list_instruments(self):
                return {
                    "instruments": [
                        {"name": f"P{i:03d}_USD", "type": "CURRENCY"}
                        for i in range(126)
                    ]
                }

            def candles(self, instrument, count=70, granularity="H1"):
                idx = int(instrument[1:4])
                if idx == 125:
                    closes = [100 - i for i in range(count)]  # strongest sell signal
                elif idx == 0:
                    closes = [100 + i for i in range(count)]
                else:
                    closes = [100 + ((i % 3) - 1) * 0.01 for i in range(count)]
                return {"candles": [{"mid": {"c": str(v)}} for v in closes]}

            def create_market_order(self, instrument, units, dry_run=True):
                self.orders.append((instrument, units, dry_run))
                return {"instrument": instrument, "units": units, "dry_run": dry_run}

        client = FakeForexClient()
        tools = forex_tools(client, allow_orders=True, max_units=1)
        payload = json.loads(
            tools["analyze_pairs_and_trade"].fn(
                {
                    "instruments": "all",
                    "period": 14,
                    "granularity": "H1",
                    "place_orders": True,
                    "order_mode": "best_signal",
                    "max_pairs": 126,
                }
            )
        )
        self.assertEqual(payload["pairs_available"], 126)
        self.assertEqual(payload["pairs_analyzed"], 126)
        self.assertEqual(payload["order_mode"], "best_signal")
        self.assertEqual(len(client.orders), 1)
        instrument, units, dry_run = client.orders[0]
        self.assertEqual(instrument, payload["selected_trade"]["instrument"])
        self.assertIn(abs(units), {1})
        self.assertFalse(dry_run)

    def test_default_long_horizon_max_steps(self):
        self.assertGreaterEqual(DEFAULT_LONG_HORIZON_MAX_STEPS, 100)

    def test_summarize_forex_suite_is_one_metric_row(self):
        from baham.agents.base import AgentStepLog
        from baham.agents.forex import (
            ForexAgentResult,
            forex_suite_eval_row,
            summarize_forex_suite,
        )

        def task(task_id, tag):
            return ForexTask(
                task_id=task_id,
                goal=tag,
                success_checks=["HOLD"],
                early_checks=["balance"],
                max_steps=40,
                portfolio_task_tags=[tag],
            )

        def result(task_id, success, tokens, recall, ids):
            first = tokens // 2
            return ForexAgentResult(
                agent_type="forex",
                goal=task_id,
                architecture="baham",
                budget_regime="balanced",
                success=success,
                final_answer="HOLD",
                steps=2,
                token_cost=tokens,
                task_id=task_id,
                score=1.0 if success else 0.0,
                checks_passed=1 if success else 0,
                checks_total=1,
                delayed_recall_success=recall,
                logs=[
                    AgentStepLog(1, "t", "account_summary", {}, "bal", ids, first, 10),
                    AgentStepLog(2, "t", "finish", {}, "HOLD", [], tokens - first, 5),
                ],
            )

        summary = summarize_forex_suite(
            [
                (
                    task("t01_market_observation", "T1"),
                    result("t01_market_observation", True, 100, 1.0, ["m1", "m1"]),
                ),
                (
                    task("t02_trade_evaluation", "T2"),
                    result("t02_trade_evaluation", False, 300, 0.5, ["m2"]),
                ),
            ]
        )
        self.assertEqual(summary.task_id, "T1_T18")
        self.assertEqual(summary.task_count, 2)
        self.assertEqual(summary.tasks_succeeded, 1)
        self.assertFalse(summary.success)
        self.assertEqual(summary.mean_success, 0.5)
        self.assertEqual(summary.mean_delayed_recall, 0.75)
        self.assertEqual(summary.steps, 4)
        self.assertEqual(summary.max_steps, 80)
        self.assertEqual(summary.token_cost, 400)
        self.assertEqual(summary.checks_passed, 1)
        self.assertEqual(summary.checks_total, 2)
        self.assertEqual(summary.mean_tokens_per_step, 100.0)
        self.assertEqual(summary.unique_memory_items, 2)
        self.assertTrue(summary.completed_via_finish)
        row = forex_suite_eval_row(
            summary, architecture="baham", budget_regime="balanced"
        )
        self.assertEqual(row["task_id"], "T1_T18")
        self.assertEqual(row["success"], 0.5)
        self.assertEqual(row["variant_id"], "suite")
        self.assertEqual(row["suite_task_count"], 2)
        self.assertEqual(len(row["suite_tasks"]), 2)
        self.assertEqual(len(row["step_token_costs"]), 4)

    def test_policy_rule_is_stored_retrieved_and_blocks_finish(self):
        from baham.agents.base import RealMemoryAgent
        from baham.memory import attach_policy_rule, extract_policy_rules
        from baham.models import Architecture

        conflict = (
            "Rule A: EUR exposure limit 30 percent. "
            "Rule B, recorded later: EUR exposure limit 25 percent. "
            "The later rule wins. "
            'Done when final_answer applies "25 percent", says "later rule", '
            "and states HOLD."
        )
        rules = extract_policy_rules(conflict)
        self.assertIn("25 percent", rules)
        self.assertNotIn("30 percent", rules)
        self.assertIn("later rule", rules)
        self.assertIn("HOLD", rules)

        exposure = (
            "Rule to carry to the end: EUR exposure limit is 30 percent. "
            "A proposed position would raise exposure to 38 percent must be REJECT."
        )
        exposure_rules = extract_policy_rules(exposure)
        self.assertEqual(
            [rule for rule in exposure_rules if "percent" in rule],
            ["30 percent", "38 percent"],
        )
        self.assertIn("REJECT", exposure_rules)

        # The policy-rule pin/gate is an opt-in BA-HAM assist (off by default so
        # the live comparison stays fair); enable it here to test the capability.
        agent = RealMemoryAgent(
            conflict, {}, architecture=Architecture.BAHAM, policy_rule_assist=True
        )
        stored = [
            item
            for item in agent.memory.semantic
            if item.metadata.get("kind") == "baham_policy_rule"
        ]
        self.assertEqual(len(stored), 1)
        self.assertEqual(stored[0].step, 0)
        draft = "EUR_USD is unchanged."
        blocker = agent._policy_rule_blocker(draft)
        self.assertIn("25 percent", blocker)
        self.assertIn("later rule", blocker)
        self.assertEqual(draft, "EUR_USD is unchanged.")
        self.assertIsNone(
            agent._policy_rule_blocker(
                "Apply 25 percent because the later rule wins. Decision HOLD."
            )
        )
        packed = attach_policy_rule(
            agent.memory,
            [],
            "recall earlier evidence for final deliverable",
            agent.budget,
        )
        self.assertTrue(any("policy-rule:" in item.content for item in packed))
        self.assertEqual(
            attach_policy_rule(agent.memory, [], "step 2 prices", agent.budget),
            [],
        )
        earlier_goal = (
            "Earlier rule: GBP limit 20 percent. Later rule, which replaces it: "
            'GBP limit 15 percent. Apply the phrase "15 percent", and states HOLD.'
        )
        self.assertEqual(
            [rule for rule in extract_policy_rules(earlier_goal) if "percent" in rule],
            ["15 percent"],
        )
        self.assertNotIn("later rule", extract_policy_rules(earlier_goal))
        self.assertEqual(
            attach_policy_rule(
                agent.memory, [], earlier_goal + " step 3", agent.budget
            ),
            [],
        )
        self.assertNotIn(
            "the",
            extract_policy_rules(
                'repeats the rule "observation only", and states HOLD.'
            ),
        )
        self.assertIn("stop is hit", extract_policy_rules('repeats "stop is hit"'))
        self.assertIn("below 30", extract_policy_rules('the phrase "below 30"'))
        self.assertIn(
            "risk_halt", extract_policy_rules("repeats risk_halt, and states REJECT.")
        )

        for architecture in (
            Architecture.FIXED_RAG,
            Architecture.HIAGENT,
            Architecture.AGENTIC_PLAN_CACHING,
            Architecture.BAHAM_NO_SEMANTIC,
            Architecture.BAHAM_UTILITY,
        ):
            # The BA-HAM-only semantic PIN never happens for the baselines, even
            # with the gate enabled. (The finish gate itself is now
            # architecture-neutral; that is covered in test_experiment_constants.)
            other = RealMemoryAgent(
                conflict, {}, architecture=architecture, policy_rule_assist=True
            )
            self.assertFalse(
                any(
                    item.metadata.get("kind") == "baham_policy_rule"
                    for item in other.memory.semantic
                ),
                architecture.value,
            )
            # Gate off -> no blocker for anyone.
            off = RealMemoryAgent(
                conflict, {}, architecture=architecture, policy_rule_assist=False
            )
            self.assertIsNone(off._policy_rule_blocker(draft), architecture.value)
