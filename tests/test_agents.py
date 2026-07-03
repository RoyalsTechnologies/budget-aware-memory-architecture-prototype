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
        client = OandaClient(config)
        client._post = MagicMock(
            side_effect=AssertionError("should not post in dry run")
        )
        result = client.create_market_order("EUR_USD", 100, dry_run=True)
        self.assertTrue(result["dry_run"])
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
