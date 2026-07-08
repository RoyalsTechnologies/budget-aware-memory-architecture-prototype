import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from baham.agents.base import RealMemoryAgent
from baham.agents.coding import (
    CodingTask,
    coding_tools,
    load_coding_tasks,
    _resolve_path,
)
from baham.agents.coding_agent import CodingAgent, _score_answer
from baham.config import PROJECT_ROOT, OandaConfig, load_dotenv
from baham.integrations.oanda import OandaClient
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
        path = PROJECT_ROOT / "data/tasks/coding_agent.jsonl"
        tasks = load_coding_tasks(path)
        self.assertGreaterEqual(len(tasks), 3)
        self.assertTrue(all(isinstance(t, CodingTask) for t in tasks))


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
            result = agent.run("coding")
        self.assertTrue(result.success)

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


class OandaClientTest(unittest.TestCase):
    def test_dry_run_order_never_posts(self):
        config = OandaConfig(
            hostname="api-fxpractice.oanda.com",
            streaming_hostname="stream-fxpractice.oanda.com",
            port=443,
            ssl=True,
            token="test-token",
            username="user",
            active_account="101-001-100000-001",
            accounts=["101-001-100000-001"],
        )
        client = OandaClient(config, mock=False)
        client._post = MagicMock(
            side_effect=AssertionError("should not post in dry run")
        )
        result = client.create_market_order("EUR_USD", 100, dry_run=True)
        self.assertTrue(result["dry_run"])
        client.close()

    def test_mock_client_simulation(self):
        client = OandaClient(mock=True)
        self.assertTrue(client.mock)

        # Test list_accounts
        accounts = client.list_accounts()
        self.assertIn("accounts", accounts)
        self.assertGreater(len(accounts["accounts"]), 0)

        # Test account_summary
        summary = client.account_summary()
        self.assertIn("account", summary)
        self.assertEqual(summary["account"]["balance"], "100000.00")

        # Test pricing
        prices = client.pricing(["EUR_USD", "USD_JPY"])
        self.assertIn("prices", prices)
        self.assertEqual(len(prices["prices"]), 2)
        self.assertEqual(prices["prices"][0]["instrument"], "EUR_USD")

        # Test candles
        candles = client.candles("EUR_USD", count=5, granularity="M5")
        self.assertIn("candles", candles)
        self.assertEqual(len(candles["candles"]), 5)
        self.assertEqual(candles["instrument"], "EUR_USD")

        # Test list_instruments
        instruments = client.list_instruments()
        self.assertIn("instruments", instruments)
        self.assertGreater(len(instruments["instruments"]), 0)

        # Test create_market_order (dry_run)
        dry_order = client.create_market_order("EUR_USD", 500, dry_run=True)
        self.assertTrue(dry_order["dry_run"])

        # Test create_market_order (live mock execution)
        live_order = client.create_market_order("EUR_USD", 1000, dry_run=False)
        self.assertNotIn("dry_run", live_order)
        self.assertIn("orderFillTransaction", live_order)

        # Test open_trades
        trades = client.open_trades()
        self.assertIn("trades", trades)
        self.assertEqual(len(trades["trades"]), 1)
        trade_id = trades["trades"][0]["id"]

        # Test open_positions
        positions = client.open_positions()
        self.assertIn("positions", positions)
        self.assertEqual(len(positions["positions"]), 1)

        # Test close_trade
        close_res = client.close_trade(trade_id)
        self.assertIn("orderFillTransaction", close_res)
        self.assertEqual(len(client.open_trades()["trades"]), 0)
        client.close()


class OandaSmokeIntegrationTest(unittest.TestCase):
    @unittest.skipUnless(
        os.getenv("OANDA_LIVE_TEST") == "1", "set OANDA_LIVE_TEST=1 to hit practice API"
    )
    def test_smoke_when_configured(self):
        load_dotenv()
        try:
            config = OandaConfig.from_env()
        except RuntimeError:
            self.skipTest("OANDA_TOKEN not configured")
        if config.token == "your-practice-token-here":
            self.skipTest("OANDA_TOKEN placeholder")
        with OandaClient(config) as client:
            summary = client.account_summary()
        self.assertIn("account", summary)


if __name__ == "__main__":
    unittest.main()
