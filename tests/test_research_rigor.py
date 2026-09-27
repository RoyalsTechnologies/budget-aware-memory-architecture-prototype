import ast
import importlib
import unittest
from pathlib import Path

from baham.budgets import get_budget
from baham.empirical import EmpiricalTask, build_context
from baham.memory_controller import (
    FORBIDDEN_FRAMEWORK_IMPORTS,
    MEMORY_CONTROL_LAYER,
    MemoryController,
)
from baham.models import Architecture, BudgetRegime, Task, TaskStep, Tier
from baham.agent import SimulatedAgent


class MemoryPolicyTest(unittest.TestCase):
    def test_hidden_required_fact_marker_is_not_written_to_memory(self):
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
        step = task.steps[0]
        agent.write(task, 1, step.observation(), step.need)
        memory_text = "\n".join(item.content for item in agent.memory.all_items())
        self.assertNotIn("Required facts:", memory_text)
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

    def test_no_memory_retrieves_nothing(self):
        task = Task(
            id="no_memory_guard",
            task_type="unit",
            horizon="short",
            stress="clean",
            description="The final answer requires a remembered fact.",
            steps=[TaskStep("observe early fact", ["early remembered fact"])],
            final_required=["early remembered fact"],
        )
        agent = SimulatedAgent(
            Architecture.NO_MEMORY, BudgetRegime.STRICT, get_budget(BudgetRegime.STRICT)
        )
        step = task.steps[0]
        agent.write(task, 1, step.observation(), step.need)
        retrieved = agent.retrieve(task.query_for_final())
        self.assertEqual(retrieved, [])

    def test_fixed_rag_budgeted_retrieval_respects_context_cap(self):
        task = Task(
            id="budgeted_retrieval_guard",
            task_type="unit",
            horizon="short",
            stress="clean",
            description="Recover alpha beta evidence under a strict context cap.",
            steps=[],
            final_required=["alpha beta"],
        )
        budget = get_budget(BudgetRegime.STRICT)
        agent = SimulatedAgent(Architecture.FIXED_RAG, BudgetRegime.STRICT, budget)
        oversized = "alpha beta " * (budget.max_context_tokens + 5)
        agent.memory.add(Tier.EPISODIC, oversized, task.id, 1, salience=1.0)
        agent.memory.add(Tier.EPISODIC, "alpha beta compact fact", task.id, 2)

        retrieved = agent.retrieve("alpha beta")

        self.assertEqual(len(retrieved), 1)
        self.assertEqual(retrieved[0].content, "alpha beta compact fact")

    def test_budgeted_retrieval_stops_when_small_pack_is_confident(self):
        task = Task(
            id="budgeted_retrieval_confidence_guard",
            task_type="unit",
            horizon="short",
            stress="clean",
            description="Recover alpha beta evidence under an adaptive budget.",
            steps=[],
            final_required=["alpha beta"],
        )
        budget = get_budget(BudgetRegime.BALANCED)
        agent = SimulatedAgent(Architecture.FIXED_RAG, BudgetRegime.BALANCED, budget)
        agent.memory.add(Tier.EPISODIC, "alpha beta", task.id, 1, salience=1.0)
        agent.memory.add(Tier.EPISODIC, "alpha beta redundant detail", task.id, 2)
        agent.memory.add(Tier.EPISODIC, "alpha beta extra note", task.id, 3)

        retrieved = agent.retrieve("alpha beta")

        self.assertEqual([item.content for item in retrieved], ["alpha beta"])

    def test_budgeted_retrieval_expands_when_initial_pack_is_insufficient(self):
        task = Task(
            id="budgeted_retrieval_expand_guard",
            task_type="unit",
            horizon="short",
            stress="clean",
            description="Recover alpha beta gamma evidence under an adaptive budget.",
            steps=[],
            final_required=["alpha beta gamma"],
        )
        budget = get_budget(BudgetRegime.BALANCED)
        agent = SimulatedAgent(Architecture.FIXED_RAG, BudgetRegime.BALANCED, budget)
        agent.memory.add(Tier.EPISODIC, "beta gamma", task.id, 1, salience=1.0)
        agent.memory.add(Tier.EPISODIC, "alpha", task.id, 2, salience=1.0)

        retrieved = agent.retrieve("alpha beta gamma")

        self.assertEqual([item.content for item in retrieved], ["beta gamma", "alpha"])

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
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        kinds = [item.metadata.get("kind") for item in agent.memory.all_items()]
        self.assertIn("hiagent_working_chunk", kinds)
        self.assertIn("hiagent_completed_subgoal", kinds)
        self.assertIn("hiagent_action_observation_pair", kinds)

    def test_agentic_plan_caching_uses_structured_templates(self):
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
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        templates = [
            item
            for item in agent.memory.plan_cache
            if item.metadata.get("kind") == "apc_plan_template"
        ]
        self.assertEqual(len(templates), 1)
        self.assertIn("cache_key", templates[0].metadata)
        retrieved = agent.memory.retrieve_agentic_plan_cache(
            task.query_for_final(), get_budget(BudgetRegime.BALANCED)
        )
        self.assertTrue(retrieved)

    def test_hiagent_explicit_retrieve_action_returns_requested_trajectory(self):
        task = Task(
            id="hiagent_explicit_retrieve_guard",
            task_type="planning",
            horizon="medium",
            stress="clean",
            description="Solve through retrieve-able subgoals.",
            steps=[
                TaskStep(
                    "collect alpha evidence",
                    ["alpha fact"],
                    observable_text="alpha observation. Evidence observed: alpha fact.",
                ),
                TaskStep(
                    "collect beta evidence",
                    ["beta fact"],
                    observable_text="beta observation. Evidence observed: beta fact.",
                ),
            ],
            final_required=["alpha fact", "beta fact"],
        )
        agent = SimulatedAgent(
            Architecture.HIAGENT,
            BudgetRegime.BALANCED,
            get_budget(BudgetRegime.BALANCED),
        )
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)

        retrieved = agent.retrieve("Action: retrieve(subgoal_id_1)")

        self.assertTrue(retrieved)
        self.assertTrue(all(item.metadata.get("subgoal_id") == 1 for item in retrieved))
        self.assertIn("alpha fact", " ".join(item.content for item in retrieved))
        self.assertNotIn("beta fact", " ".join(item.content for item in retrieved))

    def test_apc_single_keyword_cache_key_replaces_existing_template(self):
        task = Task(
            id="apc_keyword_cache_guard",
            task_type="workflow",
            horizon="medium",
            stress="clean",
            description="Workflow template reuse for repeated agent tasks.",
            steps=[TaskStep("plan repeated workflow", ["done"])],
            final_required=["done"],
        )
        agent = SimulatedAgent(
            Architecture.AGENTIC_PLAN_CACHING,
            BudgetRegime.BALANCED,
            get_budget(BudgetRegime.BALANCED),
        )
        step = task.steps[0]
        agent.write(task, 1, step.observation(), step.need)
        agent.write(task, 1, step.observation(), step.need)

        templates = [
            item
            for item in agent.memory.plan_cache
            if item.metadata.get("kind") == "apc_plan_template"
        ]
        self.assertEqual(len(templates), 1)
        retrieved = agent.retrieve(task.query_for_final())
        self.assertTrue(retrieved)
        self.assertEqual(retrieved[0].metadata.get("kind"), "apc_adapted_plan")

    def test_real_agent_hiagent_uses_thought_as_subgoal(self):
        from unittest.mock import patch

        from baham.agents.base import RealMemoryAgent, ToolSpec

        responses = [
            {
                "content": (
                    '{"thought":"inspect account evidence","action":"probe","args":{}}'
                ),
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            },
            {
                "content": (
                    '{"thought":"finish from observed evidence",'
                    '"action":"finish","args":{},'
                    '"final_answer":"alpha fact"}'
                ),
                "usage": {"total_tokens": 10},
                "latency_ms": 1,
            },
        ]

        agent = RealMemoryAgent(
            "Recover alpha fact",
            {
                "probe": ToolSpec(
                    "probe",
                    "return evidence",
                    {},
                    lambda _args: "Evidence observed: alpha fact.",
                )
            },
            architecture=Architecture.HIAGENT,
            budget_regime=BudgetRegime.BALANCED,
            max_steps=2,
        )
        with patch("baham.agents.base.call_chat", side_effect=responses):
            result = agent.run("coding", orchestrator="legacy")

        self.assertTrue(result.success)
        subgoals = {
            item.metadata.get("subgoal")
            for item in agent.memory.all_items()
            if item.metadata.get("kind") == "hiagent_action_observation_pair"
        }
        self.assertIn("inspect account evidence", subgoals)

    def test_benchmark_architectures_use_isolated_memory_stores(self):
        task = Task(
            id="architecture_isolation_guard",
            task_type="planning",
            horizon="medium",
            stress="clean",
            description="Verify HiAgent, APC, and BA-HAM do not share memory artifacts.",
            steps=[
                TaskStep(
                    "collect first evidence",
                    ["alpha fact"],
                    observable_text="collect first evidence. Evidence observed: alpha fact.",
                ),
                TaskStep(
                    "collect second evidence",
                    ["beta fact"],
                    observable_text="collect second evidence. Evidence observed: beta fact.",
                ),
            ],
            final_required=["alpha fact", "beta fact"],
        )
        budget = get_budget(BudgetRegime.BALANCED)
        hi = SimulatedAgent(Architecture.HIAGENT, BudgetRegime.BALANCED, budget)
        apc = SimulatedAgent(
            Architecture.AGENTIC_PLAN_CACHING, BudgetRegime.BALANCED, budget
        )
        baham = SimulatedAgent(Architecture.BAHAM, BudgetRegime.BALANCED, budget)
        for idx, step in enumerate(task.steps, 1):
            hi.write(task, idx, step.observation(), step.need)
            apc.write(task, idx, step.observation(), step.need)
            baham.write(task, idx, step.observation(), step.need)

        def kinds(agent: SimulatedAgent) -> set[str | None]:
            return {item.metadata.get("kind") for item in agent.memory.all_items()}

        hi_kinds = kinds(hi)
        apc_kinds = kinds(apc)
        baham_kinds = kinds(baham)

        self.assertEqual(hi.memory.architecture, Architecture.HIAGENT)
        self.assertEqual(apc.memory.architecture, Architecture.AGENTIC_PLAN_CACHING)
        self.assertEqual(baham.memory.architecture, Architecture.BAHAM)
        self.assertIn("hiagent_working_chunk", hi_kinds)
        self.assertIn("apc_plan_template", apc_kinds)
        self.assertIn("baham_fact_index", baham_kinds)

    def test_apc_does_not_cache_templates_before_execution_completes(self):
        task = Task(
            id="apc_cache_timing_guard",
            task_type="workflow",
            horizon="medium",
            stress="clean",
            description="Reuse workflow after completion.",
            steps=[
                TaskStep(
                    "plan the workflow",
                    ["first constraint"],
                    observable_text="plan the workflow. Evidence observed: first constraint.",
                ),
                TaskStep(
                    "finish the workflow",
                    ["second constraint"],
                    observable_text="finish the workflow. Evidence observed: second constraint.",
                ),
            ],
            final_required=["first constraint", "second constraint"],
        )
        agent = SimulatedAgent(
            Architecture.AGENTIC_PLAN_CACHING,
            BudgetRegime.BALANCED,
            get_budget(BudgetRegime.BALANCED),
        )
        first_step = task.steps[0]
        agent._retrieve(f"{task.description} {first_step.need}")
        agent._write_apc_memory(task, 1, first_step.observation(), first_step.need)
        self.assertEqual(agent.memory.plan_cache, [])


class MemoryControllerSeamTest(unittest.TestCase):
    """The BA-HAM memory policy must stay framework-agnostic and portable."""

    def test_simulated_agent_satisfies_memory_controller(self):
        agent = SimulatedAgent(
            Architecture.BAHAM, BudgetRegime.BALANCED, get_budget(BudgetRegime.BALANCED)
        )
        self.assertIsInstance(agent, MemoryController)

    def test_public_seam_matches_private_policy(self):
        task = Task(
            id="seam_guard",
            task_type="workflow",
            horizon="short",
            stress="clean",
            description="Recover alpha fact for the final deliverable.",
            steps=[
                TaskStep(
                    "observe alpha",
                    ["alpha fact"],
                    observable_text="observe alpha. Evidence observed: alpha fact.",
                )
            ],
            final_required=["alpha fact"],
        )
        budget = get_budget(BudgetRegime.BALANCED)
        agent = SimulatedAgent(Architecture.BAHAM, BudgetRegime.BALANCED, budget)
        agent.write(task, 1, task.steps[0].observation(), task.steps[0].need)
        via_public = agent.retrieve(task.query_for_final())
        via_private = agent._retrieve(task.query_for_final())
        self.assertEqual([i.id for i in via_public], [i.id for i in via_private])

    def test_real_agent_controller_is_memory_controller(self):
        from baham.agents.base import RealMemoryAgent
        from baham.agents.coding import coding_tools
        from baham.config import PROJECT_ROOT

        agent = RealMemoryAgent(
            "seam check",
            coding_tools(PROJECT_ROOT),
            architecture=Architecture.BAHAM,
            max_steps=2,
            workspace=PROJECT_ROOT,
        )
        self.assertIsInstance(agent._controller, MemoryController)

    def test_coding_agent_is_implemented_pathway_not_a_second_orchestrator(self):
        """RQ4 is answered by forex. Coding reuses the same loop; it is not a custom agent."""
        from baham.agents.base import RealMemoryAgent
        from baham.agents.coding_agent import CodingAgent

        self.assertTrue(issubclass(CodingAgent, RealMemoryAgent))

    def test_memory_control_layer_has_no_framework_imports(self):
        offenders: list[str] = []
        for module_name in MEMORY_CONTROL_LAYER:
            module = importlib.import_module(module_name)
            source_file = getattr(module, "__file__", None)
            self.assertIsNotNone(source_file, f"no source for {module_name}")
            tree = ast.parse(Path(source_file).read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                roots: list[str] = []
                if isinstance(node, ast.Import):
                    roots = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    roots = [node.module.split(".")[0]]
                for root in roots:
                    if root in FORBIDDEN_FRAMEWORK_IMPORTS:
                        offenders.append(f"{module_name} imports {root}")
        self.assertEqual(
            offenders,
            [],
            f"memory-control layer must not depend on orchestration frameworks: {offenders}",
        )


class AgentRunEndpointTest(unittest.TestCase):
    """Long-horizon alignment checks for the /api/agent/run endpoint."""

    def _client(self):
        from fastapi.testclient import TestClient
        from baham.web.app import app

        return TestClient(app)

    def _fake_chat(self, messages, model=None, temperature=0, timeout=120):
        return {
            "content": '{"thought":"done","action":"finish","args":{},"final_answer":"endpoint ok"}',
            "usage": {"total_tokens": 12},
            "latency_ms": 1,
        }

    def test_step_horizon_allows_long_horizon(self):
        from baham.web.app import AgentRunRequest, MAX_AGENT_STEPS

        req = AgentRunRequest(agent_type="coding", goal="g", max_steps=120)
        self.assertEqual(req.max_steps, 120)
        self.assertGreaterEqual(MAX_AGENT_STEPS, 120)

    def test_invalid_orchestrator_rejected(self):
        from baham.web.app import AgentRunRequest

        with self.assertRaises(Exception):
            AgentRunRequest(agent_type="coding", goal="g", orchestrator="magic")

    def test_budgeted_retrieval_architecture_is_reproducible(self):
        from baham.web.app import (
            ARCHITECTURE_LABELS,
            REPRODUCIBLE_ARCHITECTURES,
            AgentRunRequest,
        )

        req = AgentRunRequest(
            agent_type="coding",
            goal="g",
            architecture="Budgeted Retrieval",
        )

        self.assertEqual(req.architecture, "fixed_rag")
        self.assertEqual(
            REPRODUCIBLE_ARCHITECTURES["Budgeted Retrieval"], Architecture.FIXED_RAG
        )
        self.assertEqual(ARCHITECTURE_LABELS["fixed_rag"], "Budgeted Retrieval")

    def test_run_reports_long_horizon_telemetry(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import baham.web.app as webapp

        client = self._client()
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(webapp, "OUTPUTS_DIR", Path(tmp)),
                patch.object(webapp, "PLAYGROUND_BUILDS_DIR", Path(tmp) / "builds"),
                patch("baham.agents.base.call_chat", side_effect=self._fake_chat),
            ):
                resp = client.post(
                    "/api/agent/run",
                    json={
                        "agent_type": "coding",
                        "goal": "build a todo cli app",
                        "architecture": "baham",
                        "budget_regime": "balanced",
                        "max_steps": 80,
                        "allow_write": True,
                        "orchestrator": "legacy",
                    },
                )
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertIn("long_horizon", body)
        self.assertEqual(body["long_horizon"]["max_steps"], 80)

    def test_invalid_build_template_rejected(self):
        from baham.web.app import AgentRunRequest

        with self.assertRaises(Exception):
            AgentRunRequest(
                agent_type="coding", goal="g", build_template="does_not_exist"
            )

    def test_defaults_expose_build_templates(self):
        client = self._client()
        resp = client.get("/api/agent/defaults")
        self.assertEqual(resp.status_code, 200, resp.text)
        body = resp.json()
        self.assertIn("build_templates", body)
        self.assertIn("react_django", body["build_templates"])
        self.assertIn("minimal_python", body["build_templates"])

    def test_playground_run_records_experiment(self):
        import json
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import baham.web.app as webapp

        client = self._client()
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            with (
                patch.object(webapp, "OUTPUTS_DIR", outputs),
                patch("baham.agents.base.call_chat", side_effect=self._fake_chat),
            ):
                resp = client.post(
                    "/api/agent/run",
                    json={
                        "agent_type": "coding",
                        "goal": "build a todo cli",
                        "architecture": "baham",
                        "max_steps": 5,
                        "allow_write": False,
                        "orchestrator": "legacy",
                        "record": True,
                        "experiment": "unit_exp",
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                extra = resp.json()["extra"]
                # Each architecture is recorded into its own experiment run.
                self.assertEqual(
                    extra["experiment"], "playground_coding_unit_exp__baham"
                )
                self.assertEqual(extra["experiment_base"], "playground_coding_unit_exp")
                self.assertEqual(extra["experiment_name"], "unit_exp")
                self.assertEqual(extra["agent_type"], "coding")
                self.assertEqual(extra["agent_label"], "App Build Agent")
                self.assertEqual(extra["architecture"], "baham")
                self.assertEqual(extra["experiment_rows"], 1)
                run_dir = outputs / "playground_coding_unit_exp__baham"
                self.assertTrue((run_dir / "summary.csv").is_file())
                manifest = json.loads((run_dir / "manifest.json").read_text())
                self.assertEqual(manifest["kind"], "playground_experiment")
                self.assertEqual(
                    manifest["experiment_base"], "playground_coding_unit_exp"
                )
                self.assertEqual(manifest["experiment_name"], "unit_exp")
                self.assertEqual(manifest["agent_type"], "coding")
                self.assertEqual(manifest["agent_label"], "App Build Agent")
                self.assertEqual(manifest["architecture"], "baham")
                self.assertEqual(manifest["architecture_label"], "BA-HAM")
                self.assertEqual(
                    webapp._run_evidence_type("playground_coding_unit_exp__baham"),
                    "playground_experiment",
                )

                # A second architecture goes into its OWN separate experiment.
                resp2 = client.post(
                    "/api/agent/run",
                    json={
                        "agent_type": "coding",
                        "goal": "build a todo cli",
                        "architecture": "hiagent",
                        "max_steps": 5,
                        "allow_write": False,
                        "orchestrator": "legacy",
                        "record": True,
                        "experiment": "unit_exp",
                    },
                )
                self.assertEqual(resp2.status_code, 200, resp2.text)
                extra2 = resp2.json()["extra"]
                self.assertEqual(
                    extra2["experiment"], "playground_coding_unit_exp__hiagent"
                )
                self.assertEqual(extra2["experiment_rows"], 1)
                self.assertTrue(
                    (outputs / "playground_coding_unit_exp__hiagent").is_dir()
                )

                # The two per-architecture runs form one comparable group.
                groups = client.get("/api/experiment-groups").json()
                grp = next(
                    g for g in groups if g["base"] == "playground_coding_unit_exp"
                )
                self.assertEqual(grp["agent_type"], "coding")
                self.assertEqual(grp["name"], "unit_exp")
                self.assertEqual(grp["runs"], 2)
                self.assertEqual(grp["rows"], 2)
                self.assertEqual(len(grp["architectures"]), 2)

                merged = client.get(
                    "/api/experiment-group/playground_coding_unit_exp"
                ).json()
                self.assertEqual(merged["evidence_type"], "playground_experiment")
                self.assertEqual(merged["agent_type"], "coding")
                self.assertEqual(merged["name"], "unit_exp")
                self.assertEqual(merged["summary"]["row_count"], 2)
                self.assertEqual(len(merged["by_architecture"]), 2)
                # Per-step token curves power the Results page line chart.
                self.assertIn("token_step_curves", merged)
                self.assertTrue(merged["token_step_curves"])
                for curve in merged["token_step_curves"]:
                    self.assertTrue(curve["points"])
                    self.assertEqual(curve["points"][0]["step"], 1)
                    self.assertIn("cumulative", curve["points"][0])

                # Group reset deletes every per-architecture run in the group.
                reset = client.delete(
                    "/api/experiment-group/playground_coding_unit_exp"
                )
                self.assertEqual(reset.status_code, 200, reset.text)
                self.assertFalse(run_dir.exists())
                self.assertFalse(
                    (outputs / "playground_coding_unit_exp__hiagent").exists()
                )

    def test_playground_experiment_not_recorded_when_disabled(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import baham.web.app as webapp

        client = self._client()
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            with (
                patch.object(webapp, "OUTPUTS_DIR", outputs),
                patch("baham.agents.base.call_chat", side_effect=self._fake_chat),
            ):
                resp = client.post(
                    "/api/agent/run",
                    json={
                        "agent_type": "coding",
                        "goal": "throwaway run",
                        "architecture": "baham",
                        "max_steps": 5,
                        "allow_write": False,
                        "orchestrator": "legacy",
                        "record": False,
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                self.assertNotIn("experiment", resp.json()["extra"])
                self.assertFalse(any(outputs.glob("playground_*")))

    def test_forex_run_records_experiment(self):
        import json
        import os
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import baham.web.app as webapp

        client = self._client()
        with tempfile.TemporaryDirectory() as tmp:
            outputs = Path(tmp)
            with (
                patch.object(webapp, "OUTPUTS_DIR", outputs),
                # Force the MT5 client into deterministic mock mode so the test
                # never depends on a live bridge container.
                patch.dict(os.environ, {"MT5_MOCK": "1"}),
                patch("baham.agents.base.call_chat", side_effect=self._fake_chat),
            ):
                resp = client.post(
                    "/api/agent/run",
                    json={
                        "agent_type": "forex",
                        "goal": "check the account summary",
                        "architecture": "baham",
                        "max_steps": 5,
                        "orchestrator": "legacy",
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                extra = resp.json()["extra"]
                # Forex is a first-class experiment, saved to its own group.
                self.assertTrue(extra["recorded"])
                self.assertEqual(extra["agent_type"], "forex")
                self.assertEqual(extra["agent_label"], "Forex Portfolio Manager")
                self.assertEqual(
                    extra["experiment_base"], "playground_forex_experiment"
                )
                self.assertEqual(extra["experiment_name"], "experiment")
                run_dir = outputs / "playground_forex_experiment__baham"
                self.assertTrue((run_dir / "summary.csv").is_file())
                manifest = json.loads((run_dir / "manifest.json").read_text())
                self.assertEqual(manifest["agent_type"], "forex")
                self.assertEqual(manifest["agent_label"], "Forex Portfolio Manager")
                self.assertEqual(manifest["architecture_label"], "BA-HAM")

                groups = client.get("/api/experiment-groups").json()
                grp = next(
                    g for g in groups if g["base"] == "playground_forex_experiment"
                )
                self.assertEqual(grp["agent_type"], "forex")
                self.assertEqual(grp["name"], "experiment")

    def test_completed_run_survives_recording_failure(self):
        """A completed agent run must never be lost if persistence hiccups."""
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import baham.web.app as webapp

        def boom(*args, **kwargs):
            raise RuntimeError("disk full")

        client = self._client()
        with tempfile.TemporaryDirectory() as tmp:
            with (
                patch.object(webapp, "OUTPUTS_DIR", Path(tmp)),
                patch.object(webapp, "_record_agent_experiment", side_effect=boom),
                patch("baham.agents.base.call_chat", side_effect=self._fake_chat),
            ):
                resp = client.post(
                    "/api/agent/run",
                    json={
                        "agent_type": "coding",
                        "goal": "build a todo cli",
                        "architecture": "baham",
                        "max_steps": 5,
                        "allow_write": False,
                        "orchestrator": "legacy",
                        "record": True,
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                extra = resp.json()["extra"]
                self.assertFalse(extra["recorded"])
                self.assertIn("disk full", extra["recording_error"])
                # The completed run is still persisted to run history.
                history = client.get("/api/agent-runs?agent_type=coding").json()
                self.assertEqual(len(history), 1)

    def test_app_build_uses_isolated_workspace(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        import baham.web.app as webapp

        client = self._client()
        with tempfile.TemporaryDirectory() as tmp:
            builds_dir = Path(tmp) / "playground_builds"
            with (
                patch.object(webapp, "OUTPUTS_DIR", Path(tmp)),
                patch.object(webapp, "PLAYGROUND_BUILDS_DIR", builds_dir),
                patch("baham.agents.base.call_chat", side_effect=self._fake_chat),
            ):
                resp = client.post(
                    "/api/agent/run",
                    json={
                        "agent_type": "coding",
                        "goal": "build mydailywork",
                        "architecture": "baham",
                        "max_steps": 5,
                        "allow_write": True,
                        "orchestrator": "legacy",
                        "build_template": "react_django",
                        "app_name": "mydailywork",
                    },
                )
                self.assertEqual(resp.status_code, 200, resp.text)
                extra = resp.json()["extra"]
                self.assertEqual(extra["build_template"], "react_django")
                self.assertEqual(extra["app_name"], "mydailywork")
                workspace = Path(extra["workspace"])
                # The scaffold must be seeded into the isolated workspace, not repo.
                self.assertTrue(
                    workspace.resolve().is_relative_to(builds_dir.resolve())
                )
                self.assertTrue((workspace / "backend" / "manage.py").is_file())
                self.assertTrue((workspace / "docker-compose.yml").is_file())


class BahamControllerPlanIndexTest(unittest.TestCase):
    """Controller + plan-cache + compact index for high success / low tokens."""

    def test_plan_cache_writes_on_real_agent_finish(self):
        budget = get_budget(BudgetRegime.BALANCED)
        agent = SimulatedAgent(Architecture.BAHAM, BudgetRegime.BALANCED, budget)
        task = Task(
            id="forex_goal",
            task_type="real_agent",
            horizon="long",
            stress="clean",
            description="Analyze EUR_USD with RSI and report account balance",
            steps=[
                TaskStep("account_summary", []),
                TaskStep("get_rsi", []),
                TaskStep("finish", []),
            ],
            final_required=[],
        )
        agent.write(
            task,
            1,
            'Tool account_summary result={"balance":"1000","currency":"USD"}',
            "account_summary",
        )
        agent.write(
            task,
            2,
            "Tool get_rsi result=EUR_USD RSI=42",
            "get_rsi",
        )
        agent.write(task, 3, "Tool get_prices result=EUR_USD bid=1.08", "get_prices")
        agent.write(task, 4, "FINISH: balance 1000; EUR_USD RSI 42", "finish")
        plans = [
            item
            for item in agent.memory.plan_cache
            if item.metadata.get("kind") == "baham_plan_cache"
        ]
        self.assertTrue(plans, "finish should populate BA-HAM plan-cache")
        self.assertIn("account_summary", plans[0].metadata.get("template_steps", []))
        self.assertTrue(plans[0].metadata.get("keywords"))

    def test_plan_cache_hit_returns_minimal_pack(self):
        budget = get_budget(BudgetRegime.BALANCED)
        # Utility twin: asserts the hand-designed minimal plan-cache pack.
        # Architecture.BAHAM may route via a learned policy when a checkpoint exists.
        agent = SimulatedAgent(
            Architecture.BAHAM_UTILITY, BudgetRegime.BALANCED, budget
        )
        task = Task(
            id="reuse_goal",
            task_type="real_agent",
            horizon="long",
            stress="clean",
            description="Analyze EUR_USD with RSI and report account balance",
            steps=[TaskStep("step", []) for _ in range(6)],
            final_required=[],
        )
        # Seed a prior successful workflow into the plan-cache + fact index.
        for idx, (plan, obs) in enumerate(
            [
                ("account_summary", 'Tool account_summary result={"balance":"1000"}'),
                ("get_rsi", "Tool get_rsi result=EUR_USD RSI=42"),
                ("get_prices", "Tool get_prices result=EUR_USD"),
                ("finish", "FINISH: balance 1000 EUR_USD RSI 42"),
            ],
            start=1,
        ):
            agent.write(task, idx, obs, plan)
        # Add noisy episodic pressure after the plan exists.
        for i in range(5, 12):
            agent.write(
                task,
                i,
                f"step {i}. Evidence observed: noise_{i}.",
                f"noise_tool_{i}",
            )
        hit = agent.memory.best_plan_cache_hit(task.description)
        self.assertIsNotNone(hit)
        retrieved = agent.retrieve(task.description + " step 12")
        kinds = {item.metadata.get("kind") for item in retrieved}
        self.assertIn("baham_plan_cache", kinds)
        # Minimal pack: plan (+ optional index), not a large episodic dump.
        self.assertLessEqual(len(retrieved), 3)
        tokens = sum(item.token_cost for item in retrieved)
        self.assertLessEqual(tokens, budget.max_context_tokens)

    def test_mid_run_incomplete_plan_stays_silent(self):
        """Incomplete same-run plan templates must not inflate live-agent tokens."""
        budget = get_budget(BudgetRegime.BALANCED)
        agent = SimulatedAgent(
            Architecture.BAHAM_UTILITY, BudgetRegime.BALANCED, budget
        )
        goal = (
            "Analyze the EUR_USD pair: check the account, get current prices, "
            "check RSI-14, place a small market order, then list open trades."
        )
        task = Task(
            id="live_forex",
            task_type="real_agent",
            horizon="long",
            stress="clean",
            description=goal,
            steps=[TaskStep(f"agent step {i}", []) for i in range(1, 7)],
            final_required=[],
        )
        workflow = [
            (
                "account_summary",
                'Tool account_summary args={} result={"account":{"balance":"99999.85","currency":"USD"},"prices":[{"instrument":"EUR_USD"}]}',
            ),
            (
                "get_prices",
                'Tool get_prices args={} result={"prices":[{"instrument":"EUR_USD","bid":1.14}]}',
            ),
            (
                "get_rsi",
                'Tool get_rsi args={} result={"instrument":"EUR_USD","rsi":69.1}',
            ),
        ]
        pack_tokens = 0
        for idx, (plan, obs) in enumerate(workflow, start=1):
            items = agent.retrieve(f"{goal} step {idx}")
            pack_tokens += sum(item.token_cost for item in items)
            agent.write(task, idx, obs, plan)
        # After three tools the incomplete plan exists, but mid-run retrieve
        # should stay empty (chat already has the tool transcript).
        mid = agent.retrieve(f"{goal} step 4")
        self.assertEqual(mid, [])
        self.assertEqual(pack_tokens, 0)
        index_facts = []
        for item in agent.memory.semantic:
            if item.metadata.get("kind") == "baham_fact_index":
                index_facts = item.metadata.get("facts") or []
        self.assertTrue(any("99999.85" in str(f) for f in index_facts), index_facts)

    def test_compact_index_prefers_early_facts(self):
        budget = get_budget(BudgetRegime.STRICT)
        agent = SimulatedAgent(Architecture.BAHAM, BudgetRegime.STRICT, budget)
        steps = []
        for i in range(14):
            fact = f"early_fact_{i}" if i < 2 else f"noise_{i}"
            steps.append(
                TaskStep(
                    need=f"s{i}",
                    required_facts=[fact],
                    observable_text=f"step {i}. Evidence observed: {fact}.",
                )
            )
        task = Task(
            id="index_order",
            task_type="synthesis",
            horizon="long",
            stress="clean",
            description="Recover early facts for the final deliverable.",
            steps=steps,
            final_required=["early_fact_0", "early_fact_1"],
        )
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)
        index = next(
            item
            for item in agent.memory.semantic
            if item.metadata.get("kind") == "baham_fact_index"
        )
        facts = index.metadata.get("facts") or []
        self.assertIn("early_fact_0", facts)
        self.assertIn("early_fact_1", facts)
        self.assertLessEqual(len(facts), 12)


class BahamArchiveRecallTest(unittest.TestCase):
    """Regression: early facts must survive archival and remain retrievable."""

    def test_extract_observed_evidence_parses_archive_compression(self):
        from baham.memory import extract_observed_evidence

        raw = "step 1. Evidence observed: early_fact_0, alpha evidence."
        facts = extract_observed_evidence(raw)
        self.assertEqual(facts, ["early_fact_0", "alpha evidence"])
        compressed = "Compressed archive facts: " + ", ".join(facts)
        self.assertEqual(extract_observed_evidence(compressed), facts)

    def test_extract_observed_evidence_parses_live_mt5_json(self):
        from baham.memory import extract_observed_evidence

        payload = (
            '{"broker":"mt5","account":{"balance":"99999.85","currency":"USD",'
            '"openTradeCount":2},"prices":[{"instrument":"EUR_USD","bid":1.14}]}'
        )
        wrapped = f"Tool account_summary args={{}} result={payload}"
        facts = extract_observed_evidence(wrapped)
        self.assertTrue(any("99999.85" in f for f in facts), facts)
        self.assertTrue(any("USD" in f for f in facts), facts)
        self.assertIn("EUR_USD", facts)
        # Must stay compact — not pretty-print brace lines or full JSON blobs.
        self.assertTrue(all(len(f) < 80 for f in facts), facts)
        self.assertEqual(extract_observed_evidence(payload), facts)

    def test_fact_index_skips_ephemeral_order_fields(self):
        from baham.memory import MemoryStore, _is_ephemeral_broker_fact
        from baham.models import Architecture

        self.assertTrue(_is_ephemeral_broker_fact("order=0"))
        self.assertTrue(_is_ephemeral_broker_fact("retcode=10009"))
        self.assertFalse(_is_ephemeral_broker_fact("balance=100000.54"))

        store = MemoryStore(architecture=Architecture.BAHAM, run_id="idx")
        store.add(
            Tier.EPISODIC,
            'Tool place_market_order args={} result={"retcode":10009,"deal":1}',
            "t",
            2,
            metadata={
                "facts": [
                    "retcode=10009",
                    "deal=1",
                    "order=0",
                    "balance=100000.54",
                    "EUR_USD",
                ]
            },
        )
        store.update_baham_fact_index("t", 2, "Analyze EUR_USD")
        idx = [
            item
            for item in store.semantic
            if item.metadata.get("kind") == "baham_fact_index"
        ]
        self.assertTrue(idx)
        content = idx[0].content
        self.assertIn("100000.54", content)
        self.assertIn("EUR_USD", content)
        self.assertNotIn("retcode=", content)
        self.assertNotIn("order=0", content)

    def test_low_value_filter_uses_token_boundaries(self):
        from baham.memory import _is_low_value_fact

        self.assertTrue(_is_low_value_fact("archive noise 3"))
        self.assertTrue(_is_low_value_fact("temporary note"))
        # Substring ``note`` inside a larger token must not trigger the filter.
        self.assertFalse(_is_low_value_fact("keynote_feature"))
        self.assertFalse(_is_low_value_fact("budget_metric_alpha"))

    def test_early_facts_survive_strict_archive_pressure(self):
        budget = get_budget(BudgetRegime.STRICT)
        steps = []
        for i in range(12):
            facts_i = [f"early_fact_{i}"] if i < 2 else [f"late_noise_{i}"]
            steps.append(
                TaskStep(
                    need=f"step {i}",
                    required_facts=facts_i,
                    observable_text=(
                        f"step {i}. Evidence observed: {', '.join(facts_i)}."
                    ),
                )
            )
        task = Task(
            id="archive_pressure_regression",
            task_type="synthesis",
            horizon="long",
            stress="clean",
            description="Recover early facts in the final deliverable.",
            steps=steps,
            final_required=["early_fact_0", "early_fact_1"],
            final_query="recover early facts for the final deliverable",
        )
        # Utility twin: isolate hard archive/index guarantees from any local
        # RL checkpoint that may prefer a lean non-expanding pack.
        agent = SimulatedAgent(Architecture.BAHAM_UTILITY, BudgetRegime.STRICT, budget)
        for idx, step in enumerate(task.steps, 1):
            agent.write(task, idx, step.observation(), step.need)

        index_items = [
            item
            for item in agent.memory.all_items()
            if item.metadata.get("kind") == "baham_fact_index"
        ]
        self.assertTrue(index_items, "fact index should exist under BA-HAM")
        index_text = "\n".join(item.content for item in index_items)
        self.assertIn("early_fact_0", index_text)
        self.assertIn("early_fact_1", index_text)

        # Structured facts must persist on archived items.
        archived = agent.memory.archive
        self.assertGreater(len(archived), 0)
        archived_facts = []
        for item in archived:
            archived_facts.extend(item.metadata.get("facts") or [])
        self.assertIn("early_fact_0", archived_facts)

        retrieved = agent.retrieve(task.query_for_final())
        ret_text = "\n".join(item.content for item in retrieved)
        self.assertIn("early_fact_0", ret_text)
        self.assertIn("early_fact_1", ret_text)
        # Strict and balanced recall packs are the fact index alone.
        self.assertEqual(len(retrieved), 1)
        balanced = SimulatedAgent(
            Architecture.BAHAM_UTILITY,
            BudgetRegime.BALANCED,
            get_budget(BudgetRegime.BALANCED),
        )
        for idx, step in enumerate(task.steps, 1):
            balanced.write(task, idx, step.observation(), step.need)
        bal_ret = balanced.retrieve(task.query_for_final())
        self.assertEqual(len(bal_ret), 1)
        self.assertEqual(bal_ret[0].metadata.get("kind"), "baham_fact_index")
        bal_text = "\n".join(item.content for item in bal_ret)
        self.assertIn("early_fact_0", bal_text)
        generous = SimulatedAgent(
            Architecture.BAHAM_UTILITY,
            BudgetRegime.GENEROUS,
            get_budget(BudgetRegime.GENEROUS),
        )
        for idx, step in enumerate(task.steps, 1):
            generous.write(task, idx, step.observation(), step.need)
        gen_ret = generous.retrieve(task.query_for_final())
        self.assertLessEqual(len(gen_ret), 2)
        self.assertEqual(gen_ret[0].metadata.get("kind"), "baham_fact_index")


if __name__ == "__main__":
    unittest.main()
