import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from baham.web import app as app_module


class AgentRunsApiTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._orig_dir = app_module.OUTPUTS_DIR
        app_module.OUTPUTS_DIR = Path(self._tmp.name)
        self.client = TestClient(app_module.app)

    def tearDown(self):
        app_module.OUTPUTS_DIR = self._orig_dir
        self._tmp.cleanup()

    def _make_payload(self, agent_type: str, run_id: str, goal: str) -> dict:
        return {
            "agent_type": agent_type,
            "run_id": run_id,
            "goal": goal,
            "architecture": "baham",
            "budget_regime": "balanced",
            "success": True,
            "final_answer": "did the thing",
            "steps": 3,
            "token_cost": 100,
            "logs": [
                {"action": "get_rsi", "observation": "rsi 55"},
                {"action": "place_market_order", "observation": "ok"},
                {"action": "finish", "observation": "done"},
            ],
            "extra": {},
        }

    def test_persist_adds_id_evidence_and_timestamp(self):
        stored = app_module._persist_agent_run(
            self._make_payload("forex", "abc123", "trade EUR_USD")
        )
        self.assertEqual(stored["id"], "forex_abc123")
        self.assertEqual(stored["evidence_type"], "forex_agent")
        self.assertIn("created_at", stored)
        self.assertTrue((app_module._agent_runs_dir() / "forex_abc123.json").exists())

    def test_list_and_filter_by_agent_type(self):
        app_module._persist_agent_run(self._make_payload("forex", "f1", "trade"))
        app_module._persist_agent_run(self._make_payload("coding", "c1", "build app"))

        allruns = self.client.get("/api/agent-runs").json()
        self.assertEqual(len(allruns), 2)

        forex = self.client.get("/api/agent-runs?agent_type=forex").json()
        self.assertEqual(len(forex), 1)
        self.assertEqual(forex[0]["evidence_type"], "forex_agent")
        self.assertEqual(forex[0]["tools"], ["get_rsi", "place_market_order", "finish"])

        coding = self.client.get("/api/agent-runs?agent_type=coding").json()
        self.assertEqual(len(coding), 1)
        self.assertEqual(coding[0]["evidence_type"], "app_build_agent")

    def test_detail_returns_full_payload(self):
        app_module._persist_agent_run(self._make_payload("forex", "f1", "trade"))
        detail = self.client.get("/api/agent-run/forex_f1").json()
        self.assertEqual(detail["goal"], "trade")
        self.assertEqual(len(detail["logs"]), 3)

    def test_detail_404_for_missing(self):
        r = self.client.get("/api/agent-run/forex_missing")
        self.assertEqual(r.status_code, 404)

    def test_delete_run(self):
        app_module._persist_agent_run(self._make_payload("forex", "f1", "trade"))
        r = self.client.delete("/api/agent-run/forex_f1")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(self.client.get("/api/agent-runs").json(), [])


if __name__ == "__main__":
    unittest.main()
