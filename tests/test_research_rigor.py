import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from baham.budgets import get_budget
from baham.empirical import EmpiricalTask, build_context
from baham.evaluation import run_experiment
from baham.models import Architecture, BudgetRegime, Task, TaskStep
from baham.agent import SimulatedAgent
from baham.web.app import reproduce_architecture, compare_architectures


class ResearchRigorTest(unittest.TestCase):
    def test_hidden_required_fact_marker_is_not_written_to_memory_or_logs(self):
        task = Task(
            id="oracle_leak_guard",
            task_type="unit",
            horizon="short",
            stress="clean",
            description="Guard against benchmark-label leakage.",
            steps=[TaskStep("observe public evidence", ["visible public fact"])],
            final_required=["visible public fact"],
        )
        agent = SimulatedAgent(
            Architecture.BAHAM, BudgetRegime.BALANCED, get_budget(BudgetRegime.BALANCED)
        )
        result = agent.run(task)
        memory_text = "\n".join(item.content for item in agent.memory.all_items())
        log_text = "\n".join(row.output for row in result.logs)
        self.assertNotIn("Required facts:", memory_text)
        self.assertNotIn("Required facts:", log_text)
        self.assertIn("Evidence observed:", memory_text)

    def test_empirical_baham_context_does_not_use_hidden_expected_facts(self):
        task = EmpiricalTask(
            task_id="empirical_oracle_guard",
            source_files=[],
            question="What does the source say about the system?",
            expected_facts=["SECRET_EXPECTED_FACT_NOT_IN_SOURCE"],
            delayed_fact="SECRET_DELAYED_FACT_NOT_IN_SOURCE",
        )
        docs = [
            {
                "path": "doc.md",
                "text": "The system discusses observable source evidence only.",
            }
        ]
        context = build_context("baham", task, docs, budget_tokens=500)
        self.assertNotIn("SECRET_EXPECTED_FACT_NOT_IN_SOURCE", context)
        self.assertNotIn("SECRET_DELAYED_FACT_NOT_IN_SOURCE", context)
        self.assertIn("observable source evidence", context)

    def test_no_memory_has_zero_final_recall(self):
        task = Task(
            id="no_memory_guard",
            task_type="unit",
            horizon="short",
            stress="clean",
            description="The final answer requires a remembered fact.",
            steps=[TaskStep("observe early fact", ["early remembered fact"])],
            final_required=["early remembered fact"],
        )
        result = SimulatedAgent(
            Architecture.NO_MEMORY, BudgetRegime.STRICT, get_budget(BudgetRegime.STRICT)
        ).run(task)
        self.assertEqual(result.success, 0.0)
        self.assertEqual(result.delayed_recall_success, 0.0)

    def test_publication_outputs_include_reproducibility_and_paired_effects(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            run_experiment(out, seeds=2)
            self.assertTrue((out / "methods_manifest.json").exists())
            paired = out / "paired_effects.csv"
            self.assertTrue(paired.exists())
            self.assertIn("cohens_dz_success", paired.read_text(encoding="utf-8"))

    def test_hiagent_uses_subgoal_working_memory_chunks(self):
        task = Task(
            id="hiagent_alignment_guard",
            task_type="planning",
            horizon="medium",
            stress="clean",
            description="Solve a long-horizon task through subgoals.",
            steps=[
                TaskStep(
                    "collect constraints for evaluation matrix",
                    ["budget metric"],
                    observable_text="collect constraints. Evidence observed: budget metric.",
                ),
                TaskStep(
                    "synthesize final matrix",
                    ["latency metric"],
                    observable_text="synthesize final matrix. Evidence observed: latency metric.",
                ),
            ],
            final_required=["budget metric", "latency metric"],
        )
        agent = SimulatedAgent(
            Architecture.HIAGENT,
            BudgetRegime.BALANCED,
            get_budget(BudgetRegime.BALANCED),
        )
        agent.run(task)
        kinds = [item.metadata.get("kind") for item in agent.memory.all_items()]
        self.assertIn("hiagent_working_chunk", kinds)
        self.assertIn("hiagent_completed_subgoal", kinds)
        self.assertTrue(
            all(
                item.metadata.get("subgoal")
                for item in agent.memory.all_items()
                if str(item.metadata.get("kind", "")).startswith("hiagent_")
            )
        )

    def test_agentic_plan_caching_uses_structured_templates_keywords_and_adaptation(
        self,
    ):
        task = Task(
            id="apc_alignment_guard",
            task_type="workflow",
            horizon="medium",
            stress="clean",
            description="Reuse a workflow plan for repeated agent tasks.",
            steps=[
                TaskStep(
                    "plan the workflow",
                    ["first constraint"],
                    observable_text="plan workflow. Evidence observed: first constraint.",
                ),
                TaskStep(
                    "reuse the workflow",
                    ["second constraint"],
                    observable_text="reuse workflow. Evidence observed: second constraint.",
                ),
            ],
            final_required=["first constraint", "second constraint"],
        )
        agent = SimulatedAgent(
            Architecture.AGENTIC_PLAN_CACHING,
            BudgetRegime.BALANCED,
            get_budget(BudgetRegime.BALANCED),
        )
        agent.run(task)
        templates = [
            item
            for item in agent.memory.plan_cache
            if item.metadata.get("kind") == "apc_plan_template"
        ]
        self.assertTrue(templates)
        self.assertTrue(all(item.metadata.get("keywords") for item in templates))
        retrieved = agent.memory.retrieve_agentic_plan_cache(
            task.query_for_final(), get_budget(BudgetRegime.BALANCED)
        )
        self.assertTrue(retrieved)
        self.assertTrue(
            all(item.metadata.get("kind") == "apc_adapted_plan" for item in retrieved)
        )

    def test_ui_reproduction_api_runs_each_selected_architecture_separately(self):
        for architecture, label in [
            ("hiagent", "HiAgent"),
            ("agentic_plan_caching", "Agentic Plan Caching"),
            ("baham", "BA-HAM"),
        ]:
            result = reproduce_architecture(architecture, seeds=1)
            self.assertEqual(result["architecture"], label)
            self.assertTrue(result["run"].startswith(f"reproduce_{architecture}_seed1"))
            self.assertGreater(result["rows"], 0)

    def test_ui_compare_api_runs_selected_architectures_together(self):
        result = compare_architectures("hiagent,agentic_plan_caching,baham", seeds=1)
        self.assertEqual(
            result["architectures"], ["HiAgent", "Agentic Plan Caching", "BA-HAM"]
        )
        self.assertTrue(
            result["run"].startswith(
                "compare_hiagent_vs_agentic_plan_caching_vs_baham_seed1"
            )
        )
        self.assertGreater(result["rows"], 0)

    def test_invalid_seed_count_is_rejected(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                run_experiment(Path(d), seeds=0)


if __name__ == "__main__":
    unittest.main()
