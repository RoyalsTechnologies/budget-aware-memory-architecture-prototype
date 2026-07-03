import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from baham.evaluation import aggregate_by_architecture, run_experiment


class ExperimentSmokeTest(unittest.TestCase):
    def test_experiment_runs_and_writes_outputs(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            results = run_experiment(out)
            self.assertTrue(results)
            self.assertTrue((out / "summary.csv").exists())
            self.assertTrue((out / "summary.json").exists())
            agg = aggregate_by_architecture(results)
            self.assertEqual(set(agg), {"hiagent", "agentic_plan_caching", "baham"})
            self.assertGreaterEqual(agg["hiagent"]["mean_cost_normalized_success"], 0)
            self.assertGreaterEqual(
                agg["agentic_plan_caching"]["mean_cost_normalized_success"], 0
            )
            self.assertGreaterEqual(agg["baham"]["mean_cost_normalized_success"], 0)


if __name__ == "__main__":
    unittest.main()
