import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from baham.agents.base import RealMemoryAgent
from baham.agents.coding import (
    CodingTask,
    coding_tools,
    load_coding_tasks,
    _resolve_path,
)
from baham.agents.coding_agent import CodingAgent, _score_answer
from baham.config import PROJECT_ROOT
from baham.integrations.forex_broker import create_forex_client
from baham.integrations.metatrader5 import MT5Client, to_mt5_symbol, to_pair_symbol
from baham.models import Architecture


class CodingToolsTest(unittest.TestCase):
    def test_read_file_with_line_numbers(self):
        tools = coding_tools(PROJECT_ROOT)
        text = tools["read_file"].fn(
            {"path": "README.md", "start_line": 1, "end_line": 3}
        )
        self.assertIn("1|", text)
        self.assertIn("Budget-Aware", text)

    def test_list_files_and_search(self):
        tools = coding_tools(PROJECT_ROOT)
        listing = tools["list_files"].fn({"path": "src/baham/agents"})
        self.assertIn("coding.py", listing)
        matches = tools["search_files"].fn(
            {"pattern": "coding*.py", "path": "src/baham/agents"}
        )
        self.assertIn("coding.py", matches)

    def test_edit_file(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            sample = ws / "sample.txt"
            sample.write_text("hello world\n", encoding="utf-8")
            tools = coding_tools(ws, allow_write=True)
            out = tools["edit_file"].fn(
                {"path": "sample.txt", "old_string": "world", "new_string": "agent"}
            )
            self.assertIn("Edited", out)
            self.assertIn("agent", sample.read_text())

    def test_edit_file_blocked_without_allow_write(self):
        with tempfile.TemporaryDirectory() as d:
            tools = coding_tools(Path(d), allow_write=False)
            self.assertNotIn("edit_file", tools)
            out = (
                tools["write_file"].fn({"path": "x.txt", "content": "nope"})
                if "write_file" in tools
                else "blocked"
            )
            if "write_file" in tools:
                self.assertIn("disabled", out)

    def test_run_command_allowlist(self):
        with tempfile.TemporaryDirectory() as d:
            tools = coding_tools(Path(d))
            bad = tools["run_command"].fn({"command": "rm -rf /"})
            self.assertIn("not allowed", bad.lower())
            ok = tools["run_command"].fn({"command": "python3 --version"})
            self.assertIn("exit_code=", ok)

    def test_path_escape_rejected(self):
        with self.assertRaises(ValueError):
            _resolve_path(PROJECT_ROOT, "../../../etc/passwd")

    def test_view_outline(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            code = (
                "class Foo:\n"
                "    def bar(self):\n"
                "        pass\n"
                "\n"
                "async def baz():\n"
                "    pass\n"
            )
            (ws / "sample.py").write_text(code, encoding="utf-8")
            tools = coding_tools(ws)
            outline = tools["view_outline"].fn({"path": "sample.py"})
            self.assertIn("class Foo", outline)
            self.assertIn("def bar", outline)
            self.assertIn("async def baz", outline)

    def test_grep_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "sample.txt").write_text(
                "secret target string here\n", encoding="utf-8"
            )
            tools = coding_tools(ws)
            # Mock subprocess.run to raise FileNotFoundError to trigger fallback
            with patch("subprocess.run", side_effect=FileNotFoundError):
                out = tools["grep"].fn({"pattern": "target", "ignore_case": True})
                self.assertIn("secret target string here", out)
                self.assertIn("sample.txt", out)

    def test_search_files_ignores_noise(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            # Create a noise dir and a regular file
            (ws / "node_modules").mkdir()
            (ws / "node_modules" / "bad.py").write_text("pass", encoding="utf-8")
            (ws / "good.py").write_text("pass", encoding="utf-8")
            tools = coding_tools(ws)
            matches = tools["search_files"].fn({"pattern": "*.py"})
            self.assertIn("good.py", matches)
            self.assertNotIn("bad.py", matches)


class CodingAgentScoringTest(unittest.TestCase):
    def test_score_answer(self):
        score, passed, total = _score_answer(
            "Uses FastAPI and Ant Design", ["FastAPI", "Ant Design", "missing"]
        )
        self.assertEqual(passed, 2)
        self.assertEqual(total, 3)
        self.assertAlmostEqual(score, 2 / 3)

    def test_load_coding_tasks(self):
        path = PROJECT_ROOT / "data/tasks/long_horizon_apps.jsonl"
        tasks = load_coding_tasks(path)
        self.assertGreaterEqual(len(tasks), 3)
        self.assertTrue(all(isinstance(t, CodingTask) for t in tasks))
        self.assertTrue(all(t.allow_write for t in tasks))
        self.assertTrue(all(t.max_steps >= 80 for t in tasks))


class RealMemoryAgentTest(unittest.TestCase):
    def test_tool_result_is_sent_back_to_model(self):
        tools = coding_tools(PROJECT_ROOT)

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            if not any(
                m.get("content", "").startswith("Tool `read_file` result:")
                for m in messages
                if m["role"] == "user"
            ):
                return {
                    "content": '{"thought":"read","action":"read_file","args":{"path":"README.md","max_chars":100}}',
                    "usage": {"total_tokens": 10},
                    "latency_ms": 1,
                }
            return {
                "content": '{"thought":"done","action":"finish","args":{},"final_answer":"found readme"}',
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        agent = RealMemoryAgent(
            "test goal",
            tools,
            architecture=Architecture.NO_MEMORY,
            max_steps=3,
            workspace=PROJECT_ROOT,
        )
        with patch("baham.agents.base.call_chat", side_effect=fake_chat):
            result = agent.run("coding", orchestrator="legacy")
        self.assertTrue(result.success)

    def test_langgraph_orchestrator_finishes_with_mocked_llm(self):
        tools = coding_tools(PROJECT_ROOT)

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": '{"thought":"done","action":"finish","args":{},"final_answer":"langgraph ok"}',
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        agent = RealMemoryAgent(
            "langgraph smoke goal",
            tools,
            architecture=Architecture.BAHAM,
            max_steps=2,
            workspace=PROJECT_ROOT,
        )
        with patch("baham.agents.base.call_chat", side_effect=fake_chat):
            result = agent.run("coding", orchestrator="langgraph")
        self.assertTrue(result.success)
        self.assertEqual(result.final_answer, "langgraph ok")
        self.assertGreaterEqual(result.steps, 1)

    def test_langgraph_graph_compiles(self):
        from baham.agents.langgraph_runner import build_agent_graph

        agent = RealMemoryAgent(
            "compile smoke",
            coding_tools(PROJECT_ROOT),
            max_steps=2,
            workspace=PROJECT_ROOT,
        )
        app = build_agent_graph(agent)
        self.assertIsNotNone(app)

    def test_langgraph_missing_falls_back_to_legacy(self):
        tools = coding_tools(PROJECT_ROOT)

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": '{"thought":"done","action":"finish","args":{},"final_answer":"fallback ok"}',
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        agent = RealMemoryAgent(
            "fallback goal",
            tools,
            max_steps=2,
            workspace=PROJECT_ROOT,
        )

        with patch("baham.agents.base.call_chat", side_effect=fake_chat):
            with patch.object(
                agent,
                "_import_langgraph_runner",
                side_effect=ImportError("langgraph missing"),
            ):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    result = agent.run("coding", orchestrator="langgraph")
        self.assertTrue(result.success)
        self.assertEqual(result.final_answer, "fallback ok")
        self.assertTrue(any("falling back to legacy" in str(w.message) for w in caught))

    def test_coding_agent_scored_finish(self):
        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": '{"thought":"done","action":"finish","args":{},"final_answer":"Stack uses FastAPI and Ant Design on port 8000 with docker compose"}',
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        agent = CodingAgent(
            "Summarize dashboard stack",
            PROJECT_ROOT,
            success_checks=["FastAPI", "Ant Design"],
            max_steps=2,
        )
        with patch("baham.agents.base.call_chat", side_effect=fake_chat):
            result = agent.run_coding()
        self.assertTrue(result.success)
        self.assertEqual(result.checks_passed, 2)

    def test_real_agent_architectures_use_isolated_memory(self):
        def store_finish(agent: RealMemoryAgent) -> None:
            agent._store_observation(
                1,
                "Tool list_files args={} result=README.md",
                plan="list_files",
            )
            agent._store_observation(2, "FINISH: done", plan="finish")

        baham = RealMemoryAgent(
            "baham goal",
            coding_tools(PROJECT_ROOT),
            architecture=Architecture.BAHAM,
            max_steps=3,
        )
        hiagent = RealMemoryAgent(
            "hiagent goal",
            coding_tools(PROJECT_ROOT),
            architecture=Architecture.HIAGENT,
            max_steps=3,
        )
        apc = RealMemoryAgent(
            "apc goal",
            coding_tools(PROJECT_ROOT),
            architecture=Architecture.AGENTIC_PLAN_CACHING,
            max_steps=3,
        )
        store_finish(baham)
        store_finish(hiagent)
        store_finish(apc)

        self.assertNotEqual(baham.run_id, hiagent.run_id)
        self.assertNotEqual(baham.run_id, apc.run_id)
        self.assertGreater(len(baham.memory.episodic), 0)
        self.assertGreater(len(hiagent.memory.episodic), 0)
        self.assertEqual(len(apc.memory.plan_cache), 1)
        self.assertTrue(
            all(item.metadata.get("run_id") for item in baham.memory.all_items())
        )


class MT5ClientTest(unittest.TestCase):
    def test_symbol_conversion(self):
        self.assertEqual(to_mt5_symbol("EUR_USD"), "EURUSD")
        self.assertEqual(to_pair_symbol("EURUSD"), "EUR_USD")

    def test_mock_client_simulation(self):
        client = MT5Client(mock=True)
        self.assertTrue(client.mock)
        self.assertEqual(client.broker, "mt5")

        summary = client.account_summary()
        self.assertIn("account", summary)
        self.assertEqual(summary["broker"], "mt5")

        prices = client.pricing(["EUR_USD", "USD_JPY"])
        self.assertEqual(len(prices["prices"]), 2)
        self.assertEqual(prices["prices"][0]["instrument"], "EUR_USD")

        candles = client.candles("EUR_USD", count=5, granularity="M5")
        self.assertEqual(len(candles["candles"]), 5)

        dry_order = client.create_market_order("EUR_USD", 500, dry_run=True)
        self.assertTrue(dry_order["dry_run"])

        live_order = client.create_market_order("EUR_USD", 1000, dry_run=False)
        self.assertIn("orderFillTransaction", live_order)

        trades = client.open_trades()
        self.assertEqual(len(trades["trades"]), 1)
        trade_id = trades["trades"][0]["id"]

        close_res = client.close_trade(trade_id)
        self.assertIn("orderFillTransaction", close_res)
        self.assertEqual(len(client.open_trades()["trades"]), 0)
        client.close()


class ForexBrokerFactoryTest(unittest.TestCase):
    def test_create_forex_client_mt5_mock(self):
        # Force offline mock so the factory does not attempt a live bridge
        # connection when MT5_BRIDGE is set in the environment/.env.
        with patch.dict(os.environ, {"MT5_MOCK": "true", "MT5_BRIDGE": ""}):
            client = create_forex_client()
        self.assertEqual(client.broker, "mt5")
        self.assertTrue(client.mock)
        client.close()


class ForexRsiToolTest(unittest.TestCase):
    def test_get_rsi_tool_returns_value_and_signal(self):
        import json

        from baham.agents.forex import forex_tools

        client = MT5Client(mock=True)
        try:
            tools = forex_tools(client)
            self.assertIn("get_rsi", tools)
            payload = json.loads(
                tools["get_rsi"].fn(
                    {"instrument": "EUR_USD", "period": 14, "granularity": "H1"}
                )
            )
            self.assertEqual(payload["period"], 14)
            self.assertIsInstance(payload["rsi"], (int, float))
            self.assertGreaterEqual(payload["rsi"], 0.0)
            self.assertLessEqual(payload["rsi"], 100.0)
            self.assertIn(payload["signal"], {"overbought", "oversold", "neutral"})
        finally:
            client.close()


class ForexOrderToolTest(unittest.TestCase):
    def test_place_market_order_dry_run_when_orders_disabled(self):
        import json

        from baham.agents.forex import forex_tools

        client = MT5Client(mock=True)
        try:
            tools = forex_tools(client, allow_orders=False, max_units=1000)
            payload = json.loads(
                tools["place_market_order"].fn({"instrument": "EUR_USD", "units": 500})
            )
            self.assertTrue(payload.get("dry_run"))
            self.assertEqual(client.open_trades()["trades"], [])
        finally:
            client.close()

    def test_place_market_order_executes_when_orders_enabled(self):
        import json

        from baham.agents.forex import forex_tools

        client = MT5Client(mock=True)
        try:
            tools = forex_tools(client, allow_orders=True, max_units=1000)
            payload = json.loads(
                tools["place_market_order"].fn({"instrument": "EUR_USD", "units": -500})
            )
            self.assertIn("orderFillTransaction", payload)
            trades = client.open_trades()["trades"]
            self.assertEqual(len(trades), 1)
            self.assertEqual(trades[0]["instrument"], "EUR_USD")
        finally:
            client.close()

    def test_place_market_order_clamps_over_limit(self):
        from baham.agents.forex import forex_tools

        client = MT5Client(mock=True)
        try:
            tools = forex_tools(client, allow_orders=True, max_units=1)
            out = tools["place_market_order"].fn(
                {"instrument": "EUR_USD", "units": 1000}
            )
            self.assertIn("units_clamped", out)
            self.assertIn('"executed_units": 1', out)
            trades = client.open_trades()["trades"]
            self.assertEqual(len(trades), 1)
            self.assertEqual(abs(int(float(trades[0]["currentUnits"]))), 1)
        finally:
            client.close()

    def test_forex_system_prompt_describes_trade_workflow(self):
        from baham.agents.forex import FOREX_SYSTEM_PROMPT, forex_system_prompt

        for token in ("get_rsi", "place_market_order", "finish", "hard cap"):
            self.assertIn(token, FOREX_SYSTEM_PROMPT)
        prompt = forex_system_prompt(max_units=1, allow_orders=True)
        self.assertIn("|units| <= 1", prompt)
        self.assertIn("LIVE orders enabled", prompt)
        self.assertIn("Minimize steps", prompt)


class ResolveFinalAnswerTest(unittest.TestCase):
    def _log(self, action, observation):
        from baham.agents.base import AgentStepLog

        return AgentStepLog(1, "", action, {}, observation, [], 0, 0.0)

    def test_uses_raw_when_present(self):
        from baham.agents.base import resolve_final_answer

        self.assertEqual(resolve_final_answer("done trading", "th", []), "done trading")

    def test_falls_back_to_thought(self):
        from baham.agents.base import resolve_final_answer

        self.assertEqual(
            resolve_final_answer("", "placed a buy order", []), "placed a buy order"
        )

    def test_falls_back_to_last_observation(self):
        from baham.agents.base import resolve_final_answer

        logs = [self._log("place_market_order", "orderFillTransaction ok ticket 42")]
        out = resolve_final_answer("", "", logs)
        self.assertIn("place_market_order", out)
        self.assertIn("ticket 42", out)

    def test_generic_when_nothing_available(self):
        from baham.agents.base import resolve_final_answer

        out = resolve_final_answer("  ", "", [])
        self.assertTrue(out)

    def test_prefers_memory_facts_over_fat_json_dump(self):
        from baham.agents.base import resolve_final_answer

        fat = '{"broker":"mt5","trades":[' + ('{"id":"x"},' * 40) + "]}"
        logs = [self._log("open_trades", fat)]
        out = resolve_final_answer(
            "",
            "",
            logs,
            memory_facts=["balance=99999.85", "EUR_USD", "rsi=69.1"],
        )
        self.assertIn("99999.85", out)
        self.assertIn("EUR_USD", out)
        self.assertNotIn('"trades"', out)

    def test_empty_finish_uses_early_log_facts_for_all_archs(self):
        """Finish-after-fill must not zero delayed recall for HiAgent/APC."""
        from baham.agents.base import resolve_final_answer
        from baham.coding_evaluation import measure_agent_delayed_recall

        logs = [
            self._log(
                "account_summary",
                '{"account":{"balance":"100000.54","currency":"USD"},'
                '"prices":[{"instrument":"EUR_USD"}]}',
            ),
            self._log(
                "get_rsi",
                '{"instrument":"EUR_USD","rsi":67.43,"signal":"overbought"}',
            ),
            self._log(
                "place_market_order",
                '{"orderFillTransaction":{"retcode":10009,"deal":1,"order":2}}',
            ),
        ]
        out = resolve_final_answer("", "", logs)
        self.assertIn("100000.54", out)
        self.assertIn("EUR_USD", out)
        self.assertNotIn("retcode=", out)
        score, checks = measure_agent_delayed_recall(
            logs=logs,
            final_answer=out,
            goal="Analyze the EUR_USD pair and place a trade",
        )
        self.assertEqual(score, 1.0)
        self.assertTrue(checks)

    def test_ephemeral_order_facts_not_merged_into_answer(self):
        from baham.agents.base import resolve_final_answer

        out = resolve_final_answer(
            "done EUR_USD",
            "",
            [],
            memory_facts=[
                "balance=100000.54",
                "retcode=10009",
                "deal=99",
                "order=0",
            ],
        )
        self.assertIn("100000.54", out)
        self.assertNotIn("retcode=", out)
        self.assertNotIn("deal=", out)
        self.assertNotIn("order=0", out)


class StepTokenCostsTest(unittest.TestCase):
    def test_step_token_costs_from_logs(self):
        from baham.agents.base import AgentStepLog
        from baham.coding_evaluation import step_token_costs_from_logs

        logs = [
            AgentStepLog(1, "", "a", {}, "x", [], 100, 1.0),
            AgentStepLog(2, "", "b", {}, "y", [], 250, 1.0),
        ]
        self.assertEqual(step_token_costs_from_logs(logs), [100, 250])


class CompactObservationForPromptTest(unittest.TestCase):
    def test_baham_compacts_mt5_json(self):
        from baham.agents.base import compact_observation_for_prompt
        from baham.budgets import get_budget
        from baham.models import BudgetRegime

        raw = (
            '{\n  "broker": "mt5",\n  "account": {\n'
            '    "balance": "99999.85",\n    "currency": "USD"\n  },\n'
            '  "prices": [{"instrument": "EUR_USD", "bid": 1.14}]\n}'
        )
        budget = get_budget(BudgetRegime.BALANCED)
        compact = compact_observation_for_prompt(
            raw,
            architecture=Architecture.BAHAM,
            budget=budget,
            action="account_summary",
        )
        baseline = compact_observation_for_prompt(
            raw + ("\n  " * 80) + '"padding": true}',
            architecture=Architecture.AGENTIC_PLAN_CACHING,
            budget=budget,
            action="account_summary",
        )
        self.assertIn("99999.85", compact)
        self.assertIn("EUR_USD", compact)
        self.assertLess(len(compact), 120)
        self.assertLess(len(compact), len(baseline) // 3)

    def test_baselines_keep_raw_dump(self):
        from baham.agents.base import compact_observation_for_prompt
        from baham.budgets import get_budget
        from baham.models import BudgetRegime

        raw = '{"broker":"mt5","account":{"balance":"1"}}' + ("x" * 500)
        out = compact_observation_for_prompt(
            raw,
            architecture=Architecture.HIAGENT,
            budget=get_budget(BudgetRegime.BALANCED),
            action="account_summary",
        )
        self.assertGreater(len(out), 400)


class CompletedUsefulWorkTest(unittest.TestCase):
    def _log(self, action, observation):
        from baham.agents.base import AgentStepLog

        return AgentStepLog(1, "", action, {}, observation, [], 0, 0.0)

    def test_true_when_a_tool_ran_successfully(self):
        from baham.agents.base import completed_useful_work

        logs = [
            self._log("get_prices", "EUR_USD bid 1.10 ask 1.10"),
            self._log("place_market_order", "order placed, ticket 42"),
        ]
        self.assertTrue(completed_useful_work(logs))

    def test_false_for_only_errors_and_parse_failures(self):
        from baham.agents.base import completed_useful_work

        logs = [
            self._log("parse_error", "Invalid JSON from model."),
            self._log("get_prices", "Tool error (get_prices): boom"),
            self._log("mystery", "Unknown tool 'mystery'. Available: get_prices"),
        ]
        self.assertFalse(completed_useful_work(logs))

    def test_false_for_empty_logs(self):
        from baham.agents.base import completed_useful_work

        self.assertFalse(completed_useful_work([]))


if __name__ == "__main__":
    unittest.main()
