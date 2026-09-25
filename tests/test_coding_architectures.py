"""Paper-alignment guards for the application-building agent, per architecture.

Each benchmark comparator must exhibit the mechanism recorded in
``docs/BENCHMARK_BASELINE_ALIGNMENT.md`` while it drives a real app-building run
(build workspace, write tools, LangGraph orchestrator):

* Budgeted Retrieval (``fixed_rag``): lexical top-k under the shared retrieval
  and context-token budget, with no hierarchy, plan cache, or archive.
* HiAgent (Hu et al., 2025): working memory chunked around subgoals, completed
  subgoals replaced by summarized observations (§3.3), and detailed
  action-observation pairs recalled only via trajectory retrieval (§3.4).
* Agentic Plan Caching (Zhang et al., 2025/2026): one generalized template
  extracted only after a completed execution, matched by keywords, adapted on
  reuse, and holding procedural plan memory only.
* BA-HAM: tiered maintenance with a compact fact index, plan cache, and
  archive compaction under the same budget.

The LLM is replaced by a scripted stand-in so every assertion is deterministic.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from baham.agents.build_workspace import prepare_build_workspace
from baham.agents.coding import CodingTask
from baham.agents.coding_agent import CodingAgent
from baham.budgets import get_budget
from baham.coding_evaluation import BENCHMARK_ARCHITECTURES
from baham.comparators import (
    APC_ADAPTED_KIND,
    APC_TEMPLATE_KIND,
    HIAGENT_ACTIVE_KIND,
    HIAGENT_PAIR_KIND,
    HIAGENT_SUMMARIZED_KIND,
    HIAGENT_WORKING_KIND,
)
from baham.models import Architecture, BudgetRegime, Tier

BUILD_GOAL = (
    "Build a Python CLI todo app under app/ with argparse subcommands add and "
    "list. Persist todos to todos.json and add tests/test_todo.py."
)

FINAL_ANSWER = (
    "Built app/todo.py with argparse subcommands add and list persisting to "
    "todos.json, plus tests/test_todo.py covering both subcommands."
)

SUCCESS_CHECKS = ["app/todo.py", "tests/test_todo.py"]

TODO_MODULE = '''"""Minimal CLI todo app."""

import argparse
import json
from pathlib import Path

STORE = Path("todos.json")


def load():
    return json.loads(STORE.read_text()) if STORE.is_file() else []


def add(text):
    todos = load()
    todos.append({"text": text, "done": False})
    STORE.write_text(json.dumps(todos))
    return todos


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    add_cmd = sub.add_parser("add")
    add_cmd.add_argument("text")
    sub.add_parser("list")
    args = parser.parse_args()
    if args.command == "add":
        add(args.text)
    else:
        for todo in load():
            print(todo["text"])
'''

TODO_TESTS = '''import unittest

from app.todo import add, load


class TodoTest(unittest.TestCase):
    def test_add_appends_todo(self):
        add("write thesis")
        self.assertTrue(any(t["text"] == "write thesis" for t in load()))
'''

# One scripted subgoal per step: survey, implement, test, review, then finish.
BUILD_SCRIPT: list[tuple[str, str, dict]] = [
    ("survey the build workspace", "list_files", {"path": "."}),
    (
        "implement the todo module",
        "write_file",
        {"path": "app/todo.py", "content": TODO_MODULE},
    ),
    (
        "add unit tests for the todo module",
        "write_file",
        {"path": "tests/test_todo.py", "content": TODO_TESTS},
    ),
    ("review the generated todo module", "read_file", {"path": "app/todo.py"}),
]

# Trajectory retrieval (§3.4) is token-bound: expanding an action-observation
# pair that embeds a whole source file never fits a research budget. This
# variant keeps every tool result small so the mechanism itself is observable.
COMPACT_SCRIPT: list[tuple[str, str, dict]] = [
    ("survey the build workspace", "list_files", {"path": "."}),
    (
        "add the todo entry point",
        "write_file",
        {"path": "app/stub.py", "content": "VERSION = 1\n"},
    ),
    ("confirm the entry point", "read_file", {"path": "app/stub.py"}),
    ("list the app package", "list_files", {"path": "app"}),
]


class BuildRun:
    """One completed application-building run plus its observed memory traffic."""

    def __init__(self, agent: CodingAgent, result, packs, plan_cache_sizes):
        self.agent = agent
        self.result = result
        # Memory packs handed to the model, one entry per agent step.
        self.packs = packs
        # plan_cache size observed before each step's write, for cache timing.
        self.plan_cache_sizes = plan_cache_sizes

    @property
    def memory(self):
        return self.agent.memory

    def kinds(self) -> set[str]:
        return {
            str(item.metadata.get("kind"))
            for item in self.memory.all_items()
            if item.metadata.get("kind")
        }

    def items_of_kind(self, kind: str) -> list:
        return [
            item for item in self.memory.all_items() if item.metadata.get("kind") == kind
        ]


def _scripted_chat(script: list[tuple[str, str, dict]]):
    """Deterministic LLM stand-in: one scripted action per call, then finish."""
    calls = {"n": 0}

    def fake_chat(messages, model=None, temperature=0, timeout=120):
        index = calls["n"]
        calls["n"] += 1
        if index < len(script):
            thought, action, args = script[index]
            payload = {"thought": thought, "action": action, "args": args}
        else:
            payload = {
                "thought": "report the completed build",
                "action": "finish",
                "args": {},
                "final_answer": FINAL_ANSWER,
            }
        return {
            "content": json.dumps(payload),
            "usage": {"total_tokens": 24},
            "latency_ms": 1,
        }

    return fake_chat


class ApplicationBuildingPaperAlignmentTest(unittest.TestCase):
    """The app-building agent must honour each comparator's published mechanism."""

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs_dir = Path(tmp.name)

    def build(
        self,
        architecture: Architecture,
        *,
        budget_regime: BudgetRegime = BudgetRegime.BALANCED,
        script: list[tuple[str, str, dict]] | None = None,
        max_steps: int = 6,
    ) -> BuildRun:
        from unittest.mock import patch

        script = script or BUILD_SCRIPT
        architecture = Architecture(architecture)
        task = CodingTask(
            task_id=f"paper_alignment_{architecture.value}_{budget_regime.value}",
            goal=BUILD_GOAL,
            success_checks=SUCCESS_CHECKS,
            allow_write=True,
            max_steps=max_steps,
        )
        workspace = prepare_build_workspace(task, self.runs_dir)
        agent = CodingAgent(
            task.goal,
            workspace,
            task_id=task.task_id,
            success_checks=task.success_checks,
            allow_write=True,
            architecture=architecture,
            budget_regime=budget_regime,
            max_steps=max_steps,
            orchestrator="langgraph",
        )

        packs: list[list] = []
        plan_cache_sizes: list[int] = []
        controller_retrieve = agent._controller.retrieve

        def recording_retrieve(query: str):
            plan_cache_sizes.append(len(agent.memory.plan_cache))
            items = controller_retrieve(query)
            packs.append(list(items))
            return items

        agent._controller.retrieve = recording_retrieve
        with patch("baham.agents.base.call_chat", side_effect=_scripted_chat(script)):
            result = agent.run_coding()
        return BuildRun(agent, result, packs, plan_cache_sizes)

    # --- shared contract across every benchmarked architecture ----------------

    def test_benchmark_set_matches_evaluation_driver(self):
        """These guards must cover exactly the architectures the eval driver runs."""
        self.assertEqual(
            set(BENCHMARK_ARCHITECTURES),
            {
                Architecture.FIXED_RAG,
                Architecture.HIAGENT,
                Architecture.AGENTIC_PLAN_CACHING,
                Architecture.BAHAM,
            },
        )

    def test_every_architecture_completes_the_build(self):
        for architecture in BENCHMARK_ARCHITECTURES:
            with self.subTest(architecture=architecture.value):
                run = self.build(architecture)
                result = run.result
                self.assertTrue(result.success)
                self.assertEqual(result.architecture, architecture.value)
                self.assertEqual(result.checks_passed, result.checks_total)
                # The agent really wrote the application into its workspace.
                workspace = run.agent._workspace
                self.assertTrue((workspace / "app" / "todo.py").is_file())
                self.assertTrue((workspace / "tests" / "test_todo.py").is_file())
                # Every step consumed one scripted action, ending in finish.
                self.assertEqual(result.steps, len(BUILD_SCRIPT) + 1)

    def test_every_architecture_respects_shared_retrieval_budget(self):
        """Comparability requires one shared retrieval cap per step."""
        for architecture in BENCHMARK_ARCHITECTURES:
            for regime in (BudgetRegime.STRICT, BudgetRegime.BALANCED):
                with self.subTest(architecture=architecture.value, regime=regime.value):
                    budget = get_budget(regime)
                    run = self.build(architecture, budget_regime=regime)
                    self.assertTrue(run.packs)
                    for pack in run.packs:
                        self.assertLessEqual(
                            len(pack), budget.max_retrievals_per_step
                        )

    def test_architectures_do_not_leak_each_others_memory_kinds(self):
        """Each store is owned by one architecture; mechanisms must not bleed."""
        hiagent_kinds = {
            HIAGENT_PAIR_KIND,
            HIAGENT_WORKING_KIND,
            HIAGENT_ACTIVE_KIND,
            HIAGENT_SUMMARIZED_KIND,
        }
        runs = {
            architecture: self.build(architecture)
            for architecture in BENCHMARK_ARCHITECTURES
        }
        for architecture, run in runs.items():
            with self.subTest(architecture=architecture.value):
                self.assertEqual(run.memory.architecture, architecture)

        fixed_kinds = runs[Architecture.FIXED_RAG].kinds()
        hi_kinds = runs[Architecture.HIAGENT].kinds()
        apc_kinds = runs[Architecture.AGENTIC_PLAN_CACHING].kinds()
        baham_kinds = runs[Architecture.BAHAM].kinds()

        self.assertFalse(fixed_kinds & (hiagent_kinds | {APC_TEMPLATE_KIND}))
        self.assertNotIn("baham_fact_index", fixed_kinds)
        self.assertTrue(hiagent_kinds <= hi_kinds)
        self.assertNotIn(APC_TEMPLATE_KIND, hi_kinds)
        self.assertNotIn("baham_fact_index", hi_kinds)
        self.assertIn(APC_TEMPLATE_KIND, apc_kinds)
        self.assertFalse(apc_kinds & hiagent_kinds)
        self.assertNotIn("baham_fact_index", apc_kinds)
        self.assertIn("baham_fact_index", baham_kinds)
        self.assertFalse(baham_kinds & (hiagent_kinds | {APC_TEMPLATE_KIND}))

    # --- Budgeted Retrieval (fixed_rag) --------------------------------------

    def test_budgeted_retrieval_stays_within_context_token_budget(self):
        regime = BudgetRegime.STRICT
        budget = get_budget(regime)
        run = self.build(Architecture.FIXED_RAG, budget_regime=regime)
        for pack in run.packs:
            self.assertLessEqual(
                sum(item.token_cost for item in pack), budget.max_context_tokens
            )

    def test_budgeted_retrieval_has_no_hierarchy_or_plan_cache(self):
        """Paper boundary: budget enforcement only, no BA-HAM machinery."""
        run = self.build(Architecture.FIXED_RAG)
        self.assertTrue(run.memory.episodic)
        self.assertEqual(run.memory.semantic, [])
        self.assertEqual(run.memory.plan_cache, [])
        self.assertEqual(run.memory.archive, [])

    # --- HiAgent (Hu et al., 2025) -------------------------------------------

    def test_hiagent_chunks_working_memory_around_subgoals(self):
        run = self.build(Architecture.HIAGENT)
        pairs = run.items_of_kind(HIAGENT_PAIR_KIND)
        subgoals = {str(item.metadata.get("subgoal")) for item in pairs}
        for thought, _action, _args in BUILD_SCRIPT:
            self.assertIn(thought, subgoals)
        # In-trial working memory holds the active subgoal chunk, not a flat
        # transcript of every action-observation pair.
        working = run.memory.owned_tier(Tier.WORKING)
        self.assertEqual(len(working), 1)
        self.assertEqual(working[0].metadata.get("kind"), HIAGENT_WORKING_KIND)
        self.assertLess(len(working), len(pairs))

    def test_hiagent_replaces_completed_subgoals_with_summaries(self):
        """§3.3: completed subgoals are summarized and their pairs obscured."""
        run = self.build(Architecture.HIAGENT)
        summaries = run.items_of_kind(HIAGENT_SUMMARIZED_KIND)
        self.assertTrue(summaries)
        summarized_ids = {item.metadata.get("subgoal_id") for item in summaries}
        for pair in run.items_of_kind(HIAGENT_PAIR_KIND):
            if pair.metadata.get("subgoal_id") in summarized_ids:
                self.assertTrue(pair.metadata.get("obscured"))

    def test_hiagent_trajectory_retrieval_expands_summarized_subgoal(self):
        """§3.4: summarized subgoals expand back into detailed pairs on demand."""
        regime = BudgetRegime.GENEROUS
        run = self.build(
            Architecture.HIAGENT, budget_regime=regime, script=COMPACT_SCRIPT
        )
        retrieved = run.memory.retrieve_hiagent(
            "recover earlier evidence: confirm the entry point",
            get_budget(regime),
        )
        kinds = [item.metadata.get("kind") for item in retrieved]
        self.assertIn(HIAGENT_SUMMARIZED_KIND, kinds)
        self.assertIn(HIAGENT_PAIR_KIND, kinds)

    def test_hiagent_trajectory_expansion_stays_within_shared_budget(self):
        """Trajectory expansion must not buy HiAgent extra context per step.

        Regression guard: expansion once ignored the retrieval-count cap, so
        HiAgent received up to 1.8x the items every other comparator was
        allowed, which invalidates the controlled token comparison.
        """
        expanded_regimes = 0
        for regime in BudgetRegime:
            with self.subTest(regime=regime.value):
                budget = get_budget(regime)
                run = self.build(
                    Architecture.HIAGENT,
                    budget_regime=regime,
                    script=COMPACT_SCRIPT,
                )
                retrieved = run.memory.retrieve_hiagent(
                    "recover earlier evidence: confirm the entry point", budget
                )
                self.assertLessEqual(
                    len(retrieved), budget.max_retrievals_per_step
                )
                self.assertLessEqual(
                    sum(item.token_cost for item in retrieved),
                    budget.max_context_tokens,
                )
                kinds = [item.metadata.get("kind") for item in retrieved]
                if HIAGENT_PAIR_KIND in kinds:
                    expanded_regimes += 1
        # The cap must bound expansion without disabling the §3.4 mechanism.
        self.assertEqual(expanded_regimes, len(list(BudgetRegime)))

    # --- Agentic Plan Caching (Zhang et al., 2025/2026) ----------------------

    def test_apc_caches_template_only_after_completed_execution(self):
        run = self.build(Architecture.AGENTIC_PLAN_CACHING)
        # Cache stays empty for every step before the run completes.
        self.assertEqual(run.plan_cache_sizes[: len(BUILD_SCRIPT)], [0] * len(BUILD_SCRIPT))
        templates = run.items_of_kind(APC_TEMPLATE_KIND)
        self.assertEqual(len(templates), 1)
        self.assertEqual(
            templates[0].metadata.get("extracted_from"),
            "completed_test_time_execution_log",
        )

    def test_apc_template_is_generalized_and_keyword_matched(self):
        run = self.build(Architecture.AGENTIC_PLAN_CACHING)
        template = run.items_of_kind(APC_TEMPLATE_KIND)[0]
        self.assertTrue(template.metadata.get("keywords"))
        self.assertTrue(template.metadata.get("template_steps"))
        # Rule-based filter strips literals from the cached procedure.
        self.assertNotIn(TODO_MODULE, template.content)
        self.assertNotIn("todos.json", template.content)
        # A similar later request matches the template and is adapted for reuse.
        adapted = run.memory.retrieve_agentic_plan_cache(
            BUILD_GOAL, get_budget(BudgetRegime.BALANCED)
        )
        self.assertTrue(adapted)
        self.assertEqual(adapted[0].metadata.get("kind"), APC_ADAPTED_KIND)

    def test_apc_stores_procedural_memory_only(self):
        """Paper boundary: plan-cache memory, not factual episodic recall."""
        run = self.build(Architecture.AGENTIC_PLAN_CACHING)
        self.assertTrue(run.memory.plan_cache)
        self.assertEqual(run.memory.episodic, [])
        self.assertEqual(run.memory.archive, [])

    # --- BA-HAM ---------------------------------------------------------------

    def test_baham_maintains_fact_index_and_plan_cache(self):
        run = self.build(Architecture.BAHAM)
        index = run.items_of_kind("baham_fact_index")
        self.assertEqual(len(index), 1)
        self.assertTrue(index[0].metadata.get("facts"))
        self.assertTrue(run.items_of_kind("baham_plan_cache"))

    def test_baham_archive_compaction_respects_strict_budget(self):
        """Long build under a strict regime must not exceed the archive cap."""
        regime = BudgetRegime.STRICT
        budget = get_budget(regime)
        long_script = BUILD_SCRIPT + [
            (f"inspect workspace file batch {i}", "list_files", {"path": "."})
            for i in range(1, 7)
        ]
        run = self.build(
            Architecture.BAHAM,
            budget_regime=regime,
            script=long_script,
            max_steps=len(long_script) + 2,
        )
        self.assertGreater(len(long_script), budget.max_archive_items)
        self.assertLessEqual(len(run.memory.episodic), budget.max_archive_items)
        self.assertTrue(run.memory.archive)

    def test_baham_compacts_tool_observations_more_than_baselines(self):
        """BA-HAM feeds compacted facts back to the model; baselines do not."""
        observation = "Tool write_file args={} result=" + json.dumps(
            {"path": "app/todo.py", "written": True, "chars": 812}
        )
        baham = self.build(Architecture.BAHAM)
        baseline = self.build(Architecture.HIAGENT)
        compacted = baham.agent._prompt_observation("write_file", observation)
        raw = baseline.agent._prompt_observation("write_file", observation)
        self.assertLessEqual(len(compacted), len(raw))


if __name__ == "__main__":
    unittest.main()
