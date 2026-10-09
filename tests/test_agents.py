import json
import os
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

from baham.agents.base import RealMemoryAgent, ToolSpec, compact_observation_for_prompt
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
        self.assertIn("src/baham/agents/coding.py", listing)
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

    def test_run_command_supports_workspace_relative_cwd(self):
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            (ws / "backend").mkdir()
            (ws / "backend" / "marker.txt").write_text("ok", encoding="utf-8")
            tools = coding_tools(ws)
            out = tools["run_command"].fn(
                {
                    "command": "python3 -c \"from pathlib import Path; print(Path('marker.txt').read_text())\"",
                    "cwd": "backend",
                }
            )
        self.assertIn("exit_code=0", out)
        self.assertIn("ok", out)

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

    def test_resolve_final_answer_preserves_pair_trade_summary(self):
        from baham.agents.base import AgentStepLog, resolve_final_answer

        observation = json.dumps(
            {
                "mode": "analysis_only",
                "place_orders": False,
                "pairs_available": 126,
                "pairs_analyzed": 12,
                "results": [
                    {
                        "instrument": "AUD_JPY",
                        "rsi": 29.84,
                        "signal": "oversold",
                        "decision": "buy_oversold",
                        "order_status": "not_requested",
                    }
                ],
            }
        )
        logs = [
            AgentStepLog(
                0, "analyze", "analyze_pairs_and_trade", {}, observation, [], 1, 1
            ),
            AgentStepLog(1, "choosing the next step", "finish", {}, "", [], 1, 1),
        ]
        final = resolve_final_answer("choosing the next step", "", logs)
        self.assertIn("pairs_analyzed=12", final)
        self.assertIn("pairs_available=126", final)
        self.assertIn("rsi=29.84", final)
        self.assertIn("decision=buy_oversold", final)

    def test_analysis_only_all_pairs_goal_does_not_require_risk_tools(self):
        tools = {
            "analyze_pairs_and_trade": ToolSpec(
                "analyze_pairs_and_trade",
                "analyze all pairs",
                {},
                lambda args: (
                    '{"mode":"analysis_only","pairs_analyzed":122,"results":[{"instrument":"EUR_USD","rsi":55,"order_status":"not_requested"}]}'
                ),
            ),
            "open_trades": ToolSpec(
                "open_trades", "open trades", {}, lambda args: "[]"
            ),
            "open_positions": ToolSpec(
                "open_positions", "open positions", {}, lambda args: "[]"
            ),
        }
        responses = iter(
            [
                '{"thought":"premature","action":"finish","args":{},"final_answer":"done"}',
                '{"thought":"analyze once","action":"analyze_pairs_and_trade","args":{"instruments":"all","period":14,"place_orders":false,"detail":"compact"}}',
                '{"thought":"done","action":"finish","args":{},"final_answer":"pairs_analyzed 122; EUR_USD RSI 55; decisions not_requested"}',
            ]
        )

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": next(responses),
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        agent = RealMemoryAgent(
            'Analyze all MT5 currency pairs with real MT5 candles and RSI(14), without placing or simulating orders. Call analyze_pairs_and_trade once with instruments="all", period=14, place_orders=false, detail="compact", then finish with pair count, RSI signals, and decisions.',
            tools,
            architecture=Architecture.AGENTIC_PLAN_CACHING,
            max_steps=5,
        )
        with patch("baham.agents.base.call_chat", side_effect=fake_chat):
            result = agent.run("forex", orchestrator="langgraph")
        self.assertTrue(result.success)
        self.assertEqual(result.logs[0].action, "blocked_finish")
        self.assertEqual(
            [log.action for log in result.logs],
            ["blocked_finish", "analyze_pairs_and_trade", "finish"],
        )

    def test_budgeted_retrieval_multi_pair_order_goal_requires_composite_tool(self):
        calls = []
        tools = {
            "analyze_pairs_and_trade": ToolSpec(
                "analyze_pairs_and_trade",
                "analyze requested pairs",
                {},
                lambda args: (
                    calls.append(args)
                    or '{"pairs_analyzed":3,"results":[{"instrument":"EUR_USD","rsi":50,"order_status":"dry_run"},{"instrument":"GBP_USD","rsi":51,"order_status":"dry_run"},{"instrument":"USD_JPY","rsi":52,"order_status":"dry_run"}]}'
                ),
            )
        }
        responses = iter(
            [
                '{"thought":"premature","action":"finish","args":{},"final_answer":"done"}',
                '{"thought":"run composite","action":"analyze_pairs_and_trade","args":{"instruments":"EUR_USD,GBP_USD,USD_JPY","period":14,"granularity":"H1","place_orders":true,"order_mode":"per_pair"}}',
                '{"thought":"done","action":"finish","args":{},"final_answer":"EUR_USD RSI order result; GBP_USD RSI order result; USD_JPY RSI order result"}',
            ]
        )

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            try:
                content = next(responses)
            except StopIteration:
                content = '{"thought":"done","action":"finish","args":{},"final_answer":"EUR_USD RSI order result; GBP_USD RSI order result; USD_JPY RSI order result"}'
            return {"content": content, "usage": {"total_tokens": 10}, "latency_ms": 1}

        agent = RealMemoryAgent(
            "Analyze EUR_USD, GBP_USD, and USD_JPY with RSI(14), place one capped market order for each pair, then finish with every RSI, decision, and order result.",
            tools,
            architecture=Architecture.FIXED_RAG,
            max_steps=4,
        )
        with patch("baham.agents.base.call_chat", side_effect=fake_chat):
            result = agent.run("forex", orchestrator="langgraph")
        self.assertTrue(result.success)
        self.assertEqual(result.logs[0].action, "blocked_finish")
        self.assertEqual(calls[0]["instruments"], "EUR_USD,GBP_USD,USD_JPY")
        self.assertEqual(calls[0]["order_mode"], "per_pair")

    def test_fixed_rag_gets_compact_full_universe_forex_hints(self):
        import json

        raw = json.dumps(
            {
                "broker": "mt5",
                "instruments": [
                    {"name": f"P{i:03d}_USD", "type": "CURRENCY"} for i in range(126)
                ],
            }
        )
        compact = compact_observation_for_prompt(
            raw,
            architecture=Architecture.FIXED_RAG,
            budget=type("Budget", (), {"max_context_tokens": 1600})(),
            action="list_instruments",
        )
        self.assertIn("pairs_available=126", compact)
        self.assertIn("next_action_hint", compact)
        self.assertIn("analyze_pairs_and_trade", compact)
        self.assertLess(len(compact), 700)

    def test_required_forex_workflow_blocks_premature_finish_legacy(self):
        calls = []
        tools = {
            "analyze_pairs_and_trade": ToolSpec(
                "analyze_pairs_and_trade",
                "analyze all pairs",
                {},
                lambda args: (
                    calls.append("analyze_pairs_and_trade")
                    or '{"pairs_analyzed":126,"selected_trade":{"instrument":"EUR_USD","rsi":25,"order_status":"dry_run"}}'
                ),
            ),
            "open_trades": ToolSpec(
                "open_trades",
                "open trades",
                {},
                lambda args: calls.append("open_trades") or "[]",
            ),
            "open_positions": ToolSpec(
                "open_positions",
                "open positions",
                {},
                lambda args: calls.append("open_positions") or "[]",
            ),
        }
        responses = iter(
            [
                '{"thought":"done too early","action":"finish","args":{},"final_answer":"Completed after list_instruments"}',
                '{"thought":"do required analysis","action":"analyze_pairs_and_trade","args":{"instruments":"all","max_pairs":126,"order_mode":"best_signal","place_orders":true}}',
                '{"thought":"risk","action":"open_trades","args":{}}',
                '{"thought":"positions","action":"open_positions","args":{}}',
                '{"thought":"done","action":"finish","args":{},"final_answer":"pairs_analyzed 126 selected EUR_USD RSI order open trade"}',
            ]
        )

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": next(responses),
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        agent = RealMemoryAgent(
            "Full currency-pair universe: call analyze_pairs_and_trade with instruments='all', max_pairs=126, order_mode='best_signal', place_orders=true. Then call open_trades and open_positions.",
            tools,
            architecture=Architecture.FIXED_RAG,
            max_steps=6,
        )
        with patch("baham.agents.base.call_chat", side_effect=fake_chat):
            result = agent.run("forex", orchestrator="legacy")
        self.assertTrue(result.success)
        self.assertEqual(
            calls, ["analyze_pairs_and_trade", "open_trades", "open_positions"]
        )
        self.assertEqual(result.logs[0].action, "blocked_finish")

    def test_required_forex_workflow_blocks_premature_finish_langgraph(self):
        tools = {
            "analyze_pairs_and_trade": ToolSpec(
                "analyze_pairs_and_trade",
                "analyze all pairs",
                {},
                lambda args: (
                    '{"pairs_analyzed":126,"selected_trade":{"instrument":"EUR_USD","rsi":25,"order_status":"dry_run"}}'
                ),
            ),
            "open_trades": ToolSpec(
                "open_trades", "open trades", {}, lambda args: "[]"
            ),
            "open_positions": ToolSpec(
                "open_positions", "open positions", {}, lambda args: "[]"
            ),
        }
        responses = iter(
            [
                '{"thought":"done too early","action":"finish","args":{},"final_answer":"Completed after list_instruments"}',
                '{"thought":"do required analysis","action":"analyze_pairs_and_trade","args":{"instruments":"all","max_pairs":126,"order_mode":"best_signal","place_orders":true}}',
                '{"thought":"risk","action":"open_trades","args":{}}',
                '{"thought":"positions","action":"open_positions","args":{}}',
                '{"thought":"done","action":"finish","args":{},"final_answer":"pairs_analyzed 126 selected EUR_USD RSI order open trade"}',
            ]
        )

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": next(responses),
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        agent = RealMemoryAgent(
            "Full currency-pair universe: call analyze_pairs_and_trade with instruments='all', max_pairs=126, order_mode='best_signal', place_orders=true. Then call open_trades and open_positions.",
            tools,
            architecture=Architecture.FIXED_RAG,
            max_steps=6,
        )
        with patch("baham.agents.base.call_chat", side_effect=fake_chat):
            result = agent.run("forex", orchestrator="langgraph")
        self.assertTrue(result.success)
        self.assertEqual(result.logs[0].action, "blocked_finish")
        self.assertIn("pairs_analyzed 126", result.final_answer)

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

    def test_coding_agent_requires_explicit_finish_for_success(self):
        def fake_chat(messages, model=None, temperature=0, timeout=120):
            return {
                "content": '{"thought":"write file","action":"write_file","args":{"path":"app/greet.py","content":"def greet(name):\\n    return f\'Hello, {name}!\'"}}',
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        with tempfile.TemporaryDirectory() as d:
            agent = CodingAgent(
                "Create app/greet.py then finish",
                Path(d),
                allow_write=True,
                max_steps=1,
            )
            with patch("baham.agents.base.call_chat", side_effect=fake_chat):
                result = agent.run_coding()
        self.assertFalse(result.success)
        self.assertFalse(any(log.action == "finish" for log in result.logs))

    def test_coding_agent_blocks_finish_before_required_tests(self):
        responses = iter(
            [
                '{"thought":"too soon","action":"finish","args":{},"final_answer":"done"}',
                '{"thought":"write","action":"write_file","args":{"path":"app/notes.py","content":"pass"}}',
            ]
        )

        def fake_chat(messages, model=None, temperature=0, timeout=120):
            try:
                content = next(responses)
            except StopIteration:
                content = '{"thought":"still too soon","action":"finish","args":{},"final_answer":"done"}'
            return {
                "content": content,
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            }

        with tempfile.TemporaryDirectory() as d:
            agent = CodingAgent(
                "Build app/notes.py and run tests",
                Path(d),
                allow_write=True,
                verify_tests=True,
                max_steps=2,
            )
            with patch("baham.agents.base.call_chat", side_effect=fake_chat):
                result = agent.run_coding()
        self.assertFalse(result.success)
        self.assertEqual(result.logs[0].action, "blocked_finish")
        self.assertIn("write or edit", result.logs[0].observation)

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

    def test_analyze_pairs_and_trade_dry_run_keeps_account_flat(self):
        import json

        from baham.agents.forex import forex_tools

        client = MT5Client(mock=True)
        try:
            tools = forex_tools(client, allow_orders=False, max_units=10)
            payload = json.loads(
                tools["analyze_pairs_and_trade"].fn(
                    {"instruments": ["EUR_USD", "GBP_USD"], "period": 14}
                )
            )
            self.assertEqual(payload["mode"], "dry_run")
            self.assertEqual(len(payload["results"]), 2)
            self.assertTrue(all(row["dry_run"] for row in payload["results"]))
            self.assertTrue(all(abs(row["units"]) == 10 for row in payload["results"]))
            self.assertEqual(client.open_trades()["trades"], [])
        finally:
            client.close()

    def test_analyze_pairs_and_trade_executes_one_order_per_pair(self):
        import json

        from baham.agents.forex import forex_tools

        client = MT5Client(mock=True)
        try:
            tools = forex_tools(client, allow_orders=True, max_units=7)
            payload = json.loads(
                tools["analyze_pairs_and_trade"].fn(
                    {"instruments": "EUR_USD,GBP_USD,USD_JPY", "period": 14}
                )
            )
            self.assertEqual(payload["mode"], "live")
            self.assertEqual(len(payload["results"]), 3)
            self.assertTrue(
                all(
                    "orderFillTransaction" in row["order_result"]
                    for row in payload["results"]
                )
            )
            trades = client.open_trades()["trades"]
            self.assertEqual(len(trades), 3)
            self.assertEqual(
                {trade["instrument"] for trade in trades},
                {"EUR_USD", "GBP_USD", "USD_JPY"},
            )
            self.assertTrue(
                all(abs(int(float(trade["currentUnits"]))) == 7 for trade in trades)
            )
        finally:
            client.close()

    def test_analyze_pairs_and_trade_covers_all_major_pairs_by_default(self):
        import json

        from baham.agents.forex import forex_tools

        majors = [
            "EUR_USD",
            "GBP_USD",
            "USD_JPY",
            "USD_CHF",
            "AUD_USD",
            "USD_CAD",
            "NZD_USD",
        ]
        client = MT5Client(mock=True)
        try:
            tools = forex_tools(client, allow_orders=False, max_units=1)
            payload = json.loads(
                tools["analyze_pairs_and_trade"].fn(
                    {"instruments": ",".join(majors), "period": 14}
                )
            )

            self.assertEqual(payload["pairs_requested"], majors)
            self.assertEqual(
                [row["instrument"] for row in payload["results"]],
                majors,
            )
        finally:
            client.close()

    def test_analyze_pairs_and_trade_all_dry_run_covers_large_catalog(self):
        import json

        from baham.agents.forex import forex_tools

        class ManyPairClient:
            mock = True
            broker = "mt5"

            def __init__(self):
                self.pairs = [f"X{i:03d}_Y{i:03d}" for i in range(126)]

            def list_instruments(self, account_id=None):
                return {
                    "broker": self.broker,
                    "instruments": [
                        {
                            "name": pair,
                            "symbol": pair.replace("_", ""),
                            "type": "CURRENCY",
                            "displayName": pair,
                        }
                        for pair in self.pairs
                    ],
                }

            def candles(self, instrument, count=10, granularity="H1"):
                return {
                    "candles": [
                        {"mid": {"c": f"{1.0 + idx * 0.001:.5f}"}}
                        for idx in range(count)
                    ]
                }

            def create_market_order(
                self, instrument, units, *, account_id=None, dry_run=True
            ):
                return {
                    "broker": self.broker,
                    "dry_run": dry_run,
                    "order": {
                        "instrument": instrument,
                        "symbol": instrument.replace("_", ""),
                        "units": str(units),
                        "volume": 0.01,
                    },
                }

        client = ManyPairClient()
        tools = forex_tools(client, allow_orders=False, max_units=1)
        payload = json.loads(
            tools["analyze_pairs_and_trade"].fn({"instruments": "all", "period": 14})
        )

        self.assertEqual(payload["mode"], "dry_run")
        self.assertEqual(payload["pairs_available"], 126)
        self.assertEqual(payload["pairs_analyzed"], 126)
        self.assertFalse(payload["truncated_by_max_pairs"])
        self.assertEqual(payload["result_detail"], "compact")
        self.assertEqual(payload["order_mode"], "best_signal")
        self.assertEqual(len(payload["results"]), 126)
        self.assertIsNotNone(payload["selected_trade"])
        self.assertEqual(payload["selected_trade"]["order_status"], "dry_run")
        self.assertEqual(
            sum(row["order_status"] == "dry_run" for row in payload["results"]), 1
        )

    def test_analyze_pairs_and_trade_all_live_defaults_to_single_best_signal_order(
        self,
    ):
        import json

        from baham.agents.forex import forex_tools

        class ManyPairClient:
            mock = True
            broker = "mt5"

            def __init__(self):
                self.order_calls = []

            def list_instruments(self, account_id=None):
                return {
                    "broker": self.broker,
                    "instruments": [
                        {
                            "name": f"X{i:03d}_Y{i:03d}",
                            "symbol": f"X{i:03d}Y{i:03d}",
                            "type": "CURRENCY",
                            "displayName": f"X{i:03d}/Y{i:03d}",
                        }
                        for i in range(126)
                    ],
                }

            def candles(self, instrument, count=10, granularity="H1"):
                return {
                    "candles": [
                        {"mid": {"c": f"{1.0 + idx * 0.001:.5f}"}}
                        for idx in range(count)
                    ]
                }

            def create_market_order(
                self, instrument, units, *, account_id=None, dry_run=True
            ):
                self.order_calls.append((instrument, units, dry_run))
                return {
                    "broker": self.broker,
                    "orderFillTransaction": {
                        "id": instrument,
                        "volume": 0.01,
                    },
                }

        client = ManyPairClient()
        payload = json.loads(
            forex_tools(client, allow_orders=True, max_units=1)[
                "analyze_pairs_and_trade"
            ].fn({"instruments": "all", "period": 14})
        )

        self.assertEqual(payload["mode"], "live")
        self.assertEqual(payload["order_mode"], "best_signal")
        self.assertEqual(payload["pairs_available"], 126)
        self.assertEqual(payload["pairs_analyzed"], 126)
        self.assertFalse(payload["truncated_by_max_pairs"])
        self.assertEqual(len(client.order_calls), 1)

    def test_analyze_pairs_and_trade_all_analysis_only_skips_orders(self):
        import json

        from baham.agents.forex import forex_tools

        class ManyPairClient:
            mock = True
            broker = "mt5"

            def __init__(self):
                self.order_calls = 0

            def list_instruments(self, account_id=None):
                return {
                    "broker": self.broker,
                    "instruments": [
                        {
                            "name": f"X{i:03d}_Y{i:03d}",
                            "symbol": f"X{i:03d}Y{i:03d}",
                            "type": "CURRENCY",
                            "displayName": f"X{i:03d}/Y{i:03d}",
                        }
                        for i in range(126)
                    ],
                }

            def candles(self, instrument, count=10, granularity="H1"):
                return {
                    "candles": [
                        {"mid": {"c": f"{1.0 + idx * 0.001:.5f}"}}
                        for idx in range(count)
                    ]
                }

            def create_market_order(
                self, instrument, units, *, account_id=None, dry_run=True
            ):
                self.order_calls += 1
                return {}

        client = ManyPairClient()
        payload = json.loads(
            forex_tools(client, allow_orders=True, max_units=1)[
                "analyze_pairs_and_trade"
            ].fn({"instruments": "all", "period": 14, "place_orders": False})
        )

        self.assertEqual(payload["mode"], "analysis_only")
        self.assertFalse(payload["place_orders"])
        self.assertEqual(payload["pairs_analyzed"], 126)
        self.assertEqual(client.order_calls, 0)
        self.assertTrue(
            all(
                row["order_status"] == "not_requested" and row["order_result"] is None
                for row in payload["results"]
            )
        )

    def test_forex_system_prompt_describes_trade_workflow(self):
        from baham.agents.forex import FOREX_SYSTEM_PROMPT, forex_system_prompt

        for token in (
            "Forex Portfolio Manager",
            "BUY, SELL, HOLD, CLOSE, ADJUST, REJECT",
            "get_rsi",
            "analyze_pairs_and_trade",
            "place_market_order",
            "finish",
            "hard cap",
        ):
            self.assertIn(token, FOREX_SYSTEM_PROMPT)
        prompt = forex_system_prompt(max_units=1, allow_orders=True)
        self.assertIn("|units| <= 1", prompt)
        self.assertIn("LIVE orders enabled", prompt)
        self.assertIn("For multiple pairs", prompt)
        self.assertIn("Quick trade workflow", prompt)

    def test_forex_system_prompt_long_horizon_mode(self):
        from baham.agents.forex import forex_system_prompt

        prompt = forex_system_prompt(long_horizon=True)
        self.assertIn("Long-horizon workflow mode", prompt)
        self.assertIn("Do NOT use analyze_pairs_and_trade", prompt)
        self.assertIn("Finish when the goal is done", prompt)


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

    def test_finish_report_gains_omitted_pair_rsi_values(self):
        from baham.agents.base import resolve_final_answer
        from baham.recall_scoring import score_checks

        logs = [
            self._log(
                "get_rsi",
                'note {"instrument": "EUR_USD", "rsi": 44.72, "granularity": "H1"}',
            ),
            self._log(
                "get_rsi",
                '{"instrument": "GBP_USD", "rsi": 51.34}',
            ),
            self._log(
                "get_rsi",
                '{"instrument": "EUR_USD", "rsi": 91.62}',
            ),
        ]
        prose = (
            "EUR_USD and GBP_USD were reviewed on H4. "
            "RSI value computed. Open trade count 11. Portfolio decision: HOLD"
        )
        out = resolve_final_answer(prose, "", logs)
        score, passed, total = score_checks(
            out,
            ["EUR_USD", "GBP_USD", "RSI", "open trade", "H4", "HOLD"],
            logs=logs,
        )
        self.assertIn("44.72", out)
        self.assertIn("51.34", out)
        self.assertNotIn("91.62", out)
        self.assertEqual((passed, total), (7, 7))
        self.assertEqual(score, 1.0)

    def test_finish_report_gains_omitted_account_balance(self):
        from baham.agents.base import resolve_final_answer
        from baham.recall_scoring import early_recall_score

        logs = [
            self._log(
                "account_summary",
                '{"account":{"balance":"99999.82","currency":"USD","openTradeCount":11}}',
            )
        ]
        prose = (
            "Balance: [stored in memory, not shown in index]. "
            "Currency: [stored in memory]. Open trade count: 11. HOLD"
        )
        out = resolve_final_answer(prose, "", logs)
        self.assertIn("99999.82", out)
        self.assertEqual(
            early_recall_score(out, "", ["balance", "currency"], logs=logs),
            1.0,
        )

    def test_finish_report_gains_omitted_h4_timeframe(self):
        from baham.agents.base import AgentStepLog, resolve_final_answer
        from baham.recall_scoring import score_checks

        logs = [
            AgentStepLog(
                1,
                "",
                "get_candles",
                {"instrument": "EUR_USD", "count": 30, "granularity": "H4"},
                '{"instrument":"EUR_USD","count":30,"granularity":"H4"}',
                [],
                0,
                0.0,
            )
        ]
        out = resolve_final_answer(
            "Portfolio decision: ADJUST. EUR_USD candles were retrieved.",
            "",
            logs,
        )
        score, passed, total = score_checks(out, ["H4", "HOLD"], logs=logs)
        self.assertIn("H4", out)
        self.assertEqual((passed, total, score), (2, 2, 1.0))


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

    def test_baham_compacts_pair_trade_as_complete_workflow(self):
        import json

        from baham.agents.base import compact_observation_for_prompt
        from baham.budgets import get_budget
        from baham.models import BudgetRegime

        raw = json.dumps(
            {
                "mode": "live",
                "results": [
                    {
                        "instrument": "EUR_USD",
                        "rsi": 43.42,
                        "signal": "neutral",
                        "decision": "sell_neutral_tilt",
                        "units": -1000,
                        "dry_run": False,
                        "order_result": {"orderFillTransaction": {"deal": 1}},
                    },
                    {
                        "instrument": "GBP_USD",
                        "rsi": 43.89,
                        "signal": "neutral",
                        "decision": "sell_neutral_tilt",
                        "units": -1000,
                        "dry_run": False,
                        "order_result": {"orderFillTransaction": {"deal": 2}},
                    },
                    {
                        "instrument": "USD_JPY",
                        "rsi": 65.72,
                        "signal": "neutral",
                        "decision": "buy_neutral_tilt",
                        "units": 1000,
                        "dry_run": False,
                        "order_result": {"orderFillTransaction": {"deal": 3}},
                    },
                ],
            }
        )

        compact = compact_observation_for_prompt(
            raw,
            architecture=Architecture.BAHAM,
            budget=get_budget(BudgetRegime.BALANCED),
            action="analyze_pairs_and_trade",
        )

        self.assertIn("workflow_complete=true", compact)
        self.assertIn("orders_already_handled=true", compact)
        self.assertIn("next_action=finish", compact)
        self.assertIn("do_not_call_place_market_order_again=true", compact)
        self.assertIn("EUR_USD rsi=43.42", compact)
        self.assertIn("USD_JPY rsi=65.72", compact)
        self.assertIn("order_status=filled", compact)

    def test_baham_compacts_pair_analysis_without_order_claims(self):
        import json

        from baham.agents.base import compact_observation_for_prompt
        from baham.budgets import get_budget
        from baham.models import BudgetRegime

        raw = json.dumps(
            {
                "mode": "analysis_only",
                "place_orders": False,
                "pairs_available": 126,
                "pairs_analyzed": 126,
                "results": [
                    {
                        "instrument": "EUR_USD",
                        "rsi": 43.42,
                        "signal": "neutral",
                        "decision": "sell_neutral_tilt",
                        "units": -1000,
                        "order_status": "not_requested",
                        "order_result": None,
                    }
                ],
            }
        )

        compact = compact_observation_for_prompt(
            raw,
            architecture=Architecture.BAHAM,
            budget=get_budget(BudgetRegime.BALANCED),
            action="analyze_pairs_and_trade",
        )

        self.assertIn("analysis_only=true", compact)
        self.assertIn("orders_already_handled=false", compact)
        self.assertIn("pairs_analyzed=126", compact)
        self.assertIn("pairs_available=126", compact)
        self.assertIn("order_status=not_requested", compact)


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


class BahamTokenEfficiencyPreservesBaselinesTest(unittest.TestCase):
    """BA-HAM may window/nudge; HiAgent / APC / budgeted RAG must not."""

    def _agent(self, architecture: Architecture) -> RealMemoryAgent:
        return RealMemoryAgent(
            "Analyze the EUR/USD pair and place a trade",
            {},
            architecture=architecture,
            max_steps=12,
        )

    def _seed_workflow(self, agent: RealMemoryAgent) -> None:
        task = agent._task
        agent._sim.write(
            task,
            1,
            'Tool account_summary result={"account":{"balance":"99999.85","currency":"USD"}}',
            "account_summary",
        )
        agent._sim.write(
            task,
            2,
            'Tool get_rsi result={"instrument":"EUR_USD","rsi":42.1}',
            "get_rsi",
        )
        agent._sim.write(
            task,
            3,
            'Tool place_market_order result={"orderFillTransaction":{"deal":1,"retcode":10009}}',
            "place_market_order",
        )

    def _long_transcript(self) -> list[dict[str, str]]:
        messages = [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Goal: Analyze EUR_USD and place a trade"},
        ]
        for idx in range(12):
            messages.append(
                {
                    "role": "user",
                    "content": f"Step {idx} bulky dump " + ("RAWJSON " * 80),
                }
            )
            messages.append(
                {"role": "assistant", "content": '{"action":"get_prices","args":{}}'}
            )
        return messages

    def test_baselines_keep_full_transcript(self):
        messages = self._long_transcript()
        for architecture in (
            Architecture.HIAGENT,
            Architecture.AGENTIC_PLAN_CACHING,
            Architecture.FIXED_RAG,
        ):
            agent = self._agent(architecture)
            self.assertEqual(agent._messages_for_llm(messages), messages)
            self.assertFalse(agent._baham_should_nudge_finish())
            turn = agent._step_user_turn(4, "")
            self.assertNotIn("compact evidence index", turn)

    def test_baham_windows_long_transcript_and_keeps_needles(self):
        import json

        agent = self._agent(Architecture.BAHAM)
        self._seed_workflow(agent)
        messages = self._long_transcript()
        windowed = agent._messages_for_llm(messages)
        full = json.dumps(messages)
        compact = json.dumps(windowed)
        self.assertLess(len(windowed), len(messages))
        self.assertLess(len(compact), len(full) // 2)
        self.assertIn("99999.85", compact)
        self.assertIn("EUR_USD", compact)
        self.assertTrue(agent._baham_should_nudge_finish())
        self.assertIn("compact evidence index", agent._step_user_turn(4, ""))

    def test_finish_answer_is_perfect_success_recall_robustness(self):
        from baham.agents.base import resolve_final_answer
        from baham.recall_scoring import early_recall_score

        agent = self._agent(Architecture.BAHAM)
        self._seed_workflow(agent)
        answer = resolve_final_answer(
            "", "done", [], memory_facts=agent._fact_index_facts()
        )
        checks = ["99999.85", "USD", "EUR_USD", "42.1"]
        success = 1.0
        recall = early_recall_score(answer, "", checks)
        robustness = success * recall
        self.assertEqual(recall, 1.0, answer)
        self.assertEqual(robustness, 1.0)

    def test_baham_stops_after_single_pair_evidence_not_on_baselines(self):
        """RAG sufficiency + HiAgent completed-subgoal: do not loop RSI/candles."""
        agent = self._agent(Architecture.BAHAM)
        task = agent._task
        agent._sim.write(
            task,
            1,
            'Tool account_summary result={"account":{"balance":"100901.98","currency":"USD"}}',
            "account_summary",
        )
        agent._sim.write(
            task,
            2,
            'Tool get_rsi result={"instrument":"EUR_USD","rsi":49.39}',
            "get_rsi",
        )
        agent._sim.write(
            task,
            3,
            'Tool get_candles result={"instrument":"EUR_USD","count":20}',
            "get_candles",
        )
        self.assertTrue(agent._baham_should_nudge_finish())
        turn = agent._step_user_turn(4, "")
        self.assertIn("Do not repeat completed tools", turn)
        self.assertIn("action=finish", turn)
        self.assertTrue(agent._baham_finish_nudged)
        agent._sim.write(
            task,
            4,
            'Tool get_rsi result={"instrument":"EUR_USD","rsi":49.39}',
            "get_rsi",
        )
        self.assertTrue(agent._baham_should_hard_stop(step=5))
        # An open horizon floor overrides finish-once: BA-HAM must run the same
        # designed horizon as every baseline.
        saved_max_steps = agent.max_steps
        agent.horizon_floor, agent.max_steps = 40, 50
        self.assertFalse(agent._baham_should_hard_stop(step=5))
        # The floor step itself is the finish turn; BA-HAM must get it too.
        self.assertFalse(agent._baham_should_hard_stop(step=40))
        self.assertTrue(agent._baham_should_hard_stop(step=41))
        agent.horizon_floor, agent.max_steps = 0, saved_max_steps

        for architecture in (
            Architecture.HIAGENT,
            Architecture.AGENTIC_PLAN_CACHING,
            Architecture.FIXED_RAG,
        ):
            other = self._agent(architecture)
            other._sim.write(
                other._task,
                1,
                'Tool account_summary result={"account":{"balance":"100901.98","currency":"USD"}}',
                "account_summary",
            )
            other._sim.write(
                other._task,
                2,
                'Tool get_rsi result={"instrument":"EUR_USD","rsi":49.39}',
                "get_rsi",
            )
            self.assertFalse(other._baham_should_nudge_finish())
            self.assertFalse(other._baham_should_hard_stop(step=5))
            self.assertNotIn("compact evidence index", other._step_user_turn(3, ""))

        multi = RealMemoryAgent(
            "Per-pair RSI sweep for EUR_USD, GBP_USD, USD_JPY, AUD_USD, USD_CAD",
            {},
            architecture=Architecture.BAHAM,
            max_steps=40,
        )
        multi._sim.write(
            multi._task,
            1,
            'Tool account_summary result={"account":{"balance":"1","currency":"USD"}}',
            "account_summary",
        )
        multi._sim.write(
            multi._task,
            2,
            'Tool get_rsi result={"instrument":"EUR_USD","rsi":49.39}',
            "get_rsi",
        )
        self.assertFalse(multi._baham_should_nudge_finish())
        self.assertFalse(multi._baham_repeated_completed_tool())
        multi._sim.write(
            multi._task,
            3,
            'Tool get_rsi result={"instrument":"GBP_USD","rsi":40.1}',
            "get_rsi",
        )
        # Two RSI calls is still within a 5-pair sweep.
        self.assertFalse(multi._baham_should_nudge_finish())
        self.assertFalse(multi._baham_should_hard_stop(step=5))
        for idx, pair in enumerate(("USD_JPY", "AUD_USD", "USD_CAD"), start=4):
            multi._sim.write(
                multi._task,
                idx,
                f'Tool get_rsi result={{"instrument":"{pair}","rsi":40.{idx}}}',
                "get_rsi",
            )
        self.assertGreaterEqual(len(multi._baham_indexed_pairs()), 5)
        self.assertTrue(multi._baham_should_nudge_finish())

        phased = RealMemoryAgent(
            "account_summary then get_prices, get_rsi, get_candles, then open_trades",
            {},
            architecture=Architecture.BAHAM,
            max_steps=50,
        )
        for step, (obs, plan) in enumerate(
            (
                (
                    'Tool account_summary result={"account":{"balance":"1","currency":"USD"}}',
                    "account_summary",
                ),
                (
                    'Tool get_prices result={"instrument":"EUR_USD","bid":1.1}',
                    "get_prices",
                ),
                (
                    'Tool get_rsi result={"instrument":"EUR_USD","rsi":49.39}',
                    "get_rsi",
                ),
                (
                    'Tool get_candles result={"instrument":"EUR_USD","count":20}',
                    "get_candles",
                ),
            ),
            start=1,
        ):
            phased._sim.write(phased._task, step, obs, plan)
        self.assertFalse(phased._baham_should_nudge_finish())
        phased._sim.write(
            phased._task,
            5,
            'Tool open_trades result={"openTradeCount":0}',
            "open_trades",
        )
        self.assertTrue(phased._baham_should_nudge_finish())

    def test_repeated_pair_call_steers_to_the_next_missing_pair(self):
        from baham.agents.base import AgentStepLog

        agent = RealMemoryAgent(
            "Per-pair RSI sweep. one get_rsi call per pair: "
            "EUR_USD, GBP_USD, USD_JPY, AUD_USD, USDCAD. "
            "Per-pair H1 candles: one get_candles call per pair. "
            "Then open_trades and open_positions.",
            {},
            architecture=Architecture.BAHAM_UTILITY,
            max_steps=40,
        )

        def log(action: str, instrument: str) -> AgentStepLog:
            return AgentStepLog(
                1, "", action, {"instrument": instrument}, "ok", [], 0, 0.0
            )

        logs = [log("get_rsi", "EUR_USD")]
        action, args, note = agent._steer_repeated_pair_call(
            "get_rsi",
            {"instrument": "GBP_USD", "period": 14, "granularity": "H1"},
            logs,
        )
        self.assertEqual(action, "get_candles")
        self.assertEqual(args["instrument"], "EUR_USD")
        self.assertIn("EUR_USD", note)
        fresh, fresh_args, fresh_note = agent._steer_repeated_pair_call(
            "get_candles", {"instrument": "EUR_USD", "count": 20}, logs
        )
        self.assertEqual(fresh, "get_candles")
        self.assertEqual(fresh_args["instrument"], "EUR_USD")
        self.assertEqual(fresh_note, "")
        kept, kept_args, kept_note = agent._steer_stalled_phase_call(
            "get_candles", {"instrument": "EUR_USD", "count": 20}, logs
        )
        self.assertEqual(kept, "get_candles")
        self.assertEqual(kept_args["instrument"], "EUR_USD")
        self.assertEqual(kept_args["count"], 20)
        self.assertNotEqual(kept_args.get("granularity"), "H4")
        self.assertEqual(kept_note, "")
        done_eur = logs + [log("get_candles", "EUR_USD")]
        nxt, nxt_args, _note = agent._steer_repeated_pair_call(
            "get_rsi", {"instrument": "EUR_USD"}, done_eur
        )
        self.assertEqual(nxt, "get_rsi")
        self.assertEqual(nxt_args["instrument"], "GBP_USD")
        agent._current_logs = logs
        self.assertIn(
            "Next required call: get_candles instrument=EUR_USD",
            agent._step_user_turn(4, ""),
        )

    def test_repeated_account_summary_advances_to_the_next_phase(self):
        from baham.agents.base import AgentStepLog

        agent = RealMemoryAgent(
            "Phase A — Portfolio baseline: account_summary. "
            "Phase B — Market catalog: list_instruments. "
            "Phase C — Price snapshot: get_prices for EUR_USD, GBP_USD. "
            "Phase D — Per-pair RSI (one tool call per pair; "
            "do NOT use analyze_pairs_and_trade): get_rsi EUR_USD; get_rsi GBP_USD. "
            "Phase E — Per-pair H4 candles (one call per pair): "
            "get_candles for EUR_USD, GBP_USD (count=30, H4). "
            "Phase F — open_trades; open_positions. Finish with HOLD.",
            {},
            architecture=Architecture.FIXED_RAG,
            max_steps=40,
        )
        self.assertNotIn("analyze_pairs_and_trade", agent._baham_goal_required_tools())

        def done(action: str, args: dict | None = None) -> AgentStepLog:
            return AgentStepLog(1, "", action, args or {}, "ok", [], 0, 0.0)

        logs = [done("account_summary")]
        action, args, note = agent._steer_stalled_phase_call(
            "account_summary", {}, logs
        )
        self.assertEqual(action, "list_instruments")
        self.assertIn("list_instruments", note)

        logs.append(done("list_instruments"))
        action, args, note = agent._steer_stalled_phase_call(
            "account_summary", {}, logs
        )
        self.assertEqual(action, "get_prices")
        self.assertIn("EUR_USD", args["instruments"])

        candle, candle_args, candle_note = agent._steer_stalled_phase_call(
            "get_candles",
            {"instrument": "EUR_USD", "granularity": "H1", "count": 10},
            logs,
        )
        self.assertEqual(candle, "get_candles")
        self.assertEqual(candle_args["granularity"], "H4")
        self.assertEqual(candle_args["count"], 30)
        self.assertEqual(candle_note, "")

        for pair in ("EUR_USD", "GBP_USD"):
            logs.append(done("get_rsi", {"instrument": pair}))
            logs.append(
                done(
                    "get_candles",
                    {"instrument": pair, "granularity": "H4", "count": 30},
                )
            )
        logs.append(done("get_prices", {"instruments": "EUR_USD,GBP_USD"}))
        logs.append(done("open_trades"))
        logs.append(done("open_positions"))
        self.assertTrue(agent._phase_checklist_complete(logs))
        same, same_args, same_note = agent._steer_stalled_phase_call(
            "account_summary", {}, logs
        )
        self.assertEqual(same, "account_summary")
        self.assertEqual(same_note, "")
        self.assertIsNone(agent._required_tool_blocker(logs))


if __name__ == "__main__":
    unittest.main()
