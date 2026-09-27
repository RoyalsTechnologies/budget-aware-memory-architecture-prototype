from __future__ import annotations

import unittest


class ForexDashboardApiTest(unittest.TestCase):
    def test_forex_tasks_endpoint(self):
        from fastapi.testclient import TestClient

        from baham.web.app import app

        client = TestClient(app)
        resp = client.get("/api/forex-tasks")
        self.assertEqual(resp.status_code, 200, resp.text)
        tasks = resp.json()
        self.assertGreaterEqual(len(tasks), 2)
        task = tasks[0]
        self.assertIn("task_id", task)
        self.assertIn("goal", task)
        self.assertIn("max_steps", task)
        self.assertTrue(task.get("long_horizon"))
        self.assertTrue(task.get("success_checks"))

    def test_agent_defaults_expose_forex_long_horizon(self):
        from fastapi.testclient import TestClient

        from baham.web.app import app

        client = TestClient(app)
        resp = client.get("/api/agent/defaults")
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertGreaterEqual(body.get("forex_long_horizon_max_steps", 0), 100)
        self.assertGreaterEqual(body.get("forex_task_count", 0), 2)

    def test_token_step_curves_keep_full_series_and_align_for_compare(self):
        from baham.web.app import _align_token_step_curves, _token_step_curves

        rows = [
            {"architecture": "BA-HAM", "step_token_costs": [100] * 15},
            {"architecture": "Budgeted Retrieval", "step_token_costs": [80] * 9},
            {"architecture": "HiAgent", "step_token_costs": [90] * 8},
        ]
        curves = _token_step_curves(rows)
        by_label = {c["architecture"]: c for c in curves}
        self.assertEqual(len(by_label["BA-HAM"]["points"]), 15)
        self.assertEqual(len(by_label["HiAgent"]["points"]), 8)

        aligned = _align_token_step_curves(curves)
        self.assertTrue(aligned)
        shared = {len(c["points"]) for c in aligned}
        self.assertEqual(shared, {8})
        for curve in aligned:
            self.assertEqual(curve["aligned_steps"], 8)
            self.assertEqual(curve["points"][-1]["step"], 8)

    def test_aggregate_keeps_recorded_actions(self):
        from baham.web.app import _aggregate

        rows = [
            {
                "architecture": "BA-HAM",
                "success": 1.0,
                "delayed_recall_success": 1.0,
                "delayed_recall_measured": 1,
                "token_cost": 10430,
                "robustness": 1.0,
                "cost_normalized_success": 0.0001,
                "horizon_steps": 7,
                "actions": ["account_summary", "get_rsi", "finish"],
            }
        ]
        agg = _aggregate(rows, "architecture")
        self.assertEqual(agg[0]["mean_horizon_steps"], 7)
        self.assertEqual(agg[0]["mean_tokens_per_step"], 1490.0)
        self.assertEqual(agg[0]["actions"], ["account_summary", "get_rsi", "finish"])
