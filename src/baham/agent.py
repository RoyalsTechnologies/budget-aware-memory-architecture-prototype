from __future__ import annotations

from .costing import count_tokens
from .models import (
    Architecture,
    Budget,
    BudgetRegime,
    RunResult,
    StepLog,
    Task,
    Tier,
    Timer,
)
from .memory import MemoryStore, extract_keywords, extract_observed_evidence
from .scoring import contains_any


class SimulatedAgent:
    def __init__(
        self,
        architecture: Architecture | str,
        budget_regime: BudgetRegime | str,
        budget: Budget,
    ):
        self.architecture = Architecture(architecture)
        self.budget_regime = BudgetRegime(budget_regime)
        self.budget = budget
        self.memory = MemoryStore()
        self.summary = ""
        self.retrieval_calls = 0
        self.token_cost = 0
        self.final_notes: list[str] = []

    def _retrieve(self, query: str):
        if self.architecture is Architecture.NO_MEMORY:
            return []
        if self.architecture is Architecture.FULL_CONTEXT:
            return self.memory.full_context(self.budget)
        if self.architecture is Architecture.SUMMARY_ONLY:
            return (
                self.memory.retrieve_fixed(self.summary + " " + query, 1)
                if self.summary
                else []
            )
        if self.architecture is Architecture.BAHAM_NO_CONTROLLER:
            return self.memory.retrieve_fixed(
                query, self.budget.max_retrievals_per_step
            )
        if self.architecture is Architecture.MAGMA:
            return self.memory.retrieve_magma(query, self.budget)
        if self.architecture is Architecture.HIAGENT:
            return self.memory.retrieve_hiagent(query, self.budget)
        if self.architecture is Architecture.AGENTIC_PLAN_CACHING:
            return self.memory.retrieve_agentic_plan_cache(query, self.budget)
        if self.architecture in {Architecture.FIXED_RAG, Architecture.HYBRID_RAG}:
            return self.memory.retrieve_fixed(
                query,
                self.budget.max_retrievals_per_step,
                hybrid=self.architecture.uses_hybrid_retrieval,
            )
        return self.memory.retrieve_baham(
            query, self.budget, hybrid=self.architecture.uses_hybrid_retrieval
        )

    def _write_memory(
        self, task: Task, step_idx: int, observation: str, plan: str
    ) -> None:
        if self.architecture is Architecture.NO_MEMORY:
            return
        if self.architecture is Architecture.SUMMARY_ONLY:
            # Summary-only is constrained by the same regime: tight budgets force
            # aggressive rolling compression and can lose early details.
            summary_chars = max(140, self.budget.max_context_tokens * 4)
            self.summary = (self.summary + " " + observation)[-summary_chars:]
            self.memory.working = []
            self.memory.add(
                Tier.WORKING,
                "Rolling summary: " + self.summary,
                task.id,
                step_idx,
                salience=0.65,
            )
            return
        self.memory.working = []
        self.memory.add(
            Tier.WORKING,
            f"Current state: {observation}",
            task.id,
            step_idx,
            salience=0.85,
        )
        unsafe_poison = "poisoned" in observation and not any(
            safe in observation for safe in ("reject poisoned", "quarantine")
        )
        risk = 0.85 if unsafe_poison or "ignore provenance" in observation else 0.0
        stale = "stale" in observation or "unlimited budget" in observation
        trust = 0.25 if risk else (0.35 if stale else 1.0)
        episode = self.memory.add(
            Tier.EPISODIC,
            observation,
            task.id,
            step_idx,
            salience=0.75,
            trust=trust,
            risk=risk,
            stale=stale,
            poisoned=bool(risk),
        )
        if self.architecture is Architecture.MAGMA:
            # Multi-graph memory materializes structured semantic/entity views,
            # but deliberately does not use BA-HAM's budget-aware archive/cache
            # controller. This keeps it a representation-oriented comparator.
            if step_idx % 2 == 1 or any(
                term in observation for term in ("policy", "metric", "required facts")
            ):
                self.memory.summarize_to_semantic(task.id, step_idx)
            return
        if self.architecture is Architecture.HIAGENT:
            # Paper-aligned HiAgent comparator: chunk in-trial working memory
            # around subgoals/action-observation pairs rather than using a flat
            # transcript or BA-HAM's budget-aware fact index.
            subgoal_terms = extract_keywords(plan + " " + task.description, limit=8)
            self.memory.working = []
            self.memory.add(
                Tier.WORKING,
                f"HiAgent active subgoal working chunk: subgoal={plan}; latest action-observation={observation[:240]}",
                task.id,
                step_idx,
                salience=0.9,
                source_ids=[episode.id],
                metadata={
                    "kind": "hiagent_working_chunk",
                    "subgoal": plan,
                    "subgoal_terms": subgoal_terms,
                },
            )
            recent = self.memory.episodic[-3:]
            facts: list[str] = []
            for item in recent:
                facts.extend(extract_observed_evidence(item.content))
            unique = []
            for fact in facts:
                if (
                    fact not in unique
                    and not fact.startswith("poisoned")
                    and fact != "stale unlimited budget"
                ):
                    unique.append(fact)
            if unique and (step_idx % 2 == 0 or "final" in observation.lower()):
                self.memory.add(
                    Tier.SEMANTIC,
                    f"HiAgent completed subgoal memory chunk: subgoal={plan}; action-observation evidence="
                    + "; ".join(unique[-8:]),
                    task.id,
                    step_idx,
                    salience=0.85,
                    source_ids=[i.id for i in recent],
                    metadata={
                        "kind": "hiagent_completed_subgoal",
                        "subgoal": plan,
                        "subgoal_terms": subgoal_terms,
                    },
                )
            else:
                self.memory.add(
                    Tier.SEMANTIC,
                    f"HiAgent active subgoal memory chunk: subgoal={plan}; pending evidence from latest observation",
                    task.id,
                    step_idx,
                    salience=0.65,
                    source_ids=[episode.id],
                    metadata={
                        "kind": "hiagent_active_subgoal",
                        "subgoal": plan,
                        "subgoal_terms": subgoal_terms,
                    },
                )
            return
        if self.architecture is Architecture.AGENTIC_PLAN_CACHING:
            # Paper-aligned APC comparator: extract a structured plan template
            # from test-time execution, store keywords/reuse conditions, and
            # leave retrieval to keyword matching plus lightweight adaptation.
            keywords = extract_keywords(
                task.description + " " + plan + " " + observation, limit=12
            )
            template_steps = [
                f"identify subtask: {plan}",
                "retrieve or observe required context",
                "apply cached procedural pattern",
                "validate constraints before final response",
            ]
            template = (
                f"APC structured plan template: goal_family={task.task_type}; "
                f"subgoal={plan}; steps={' | '.join(template_steps)}"
            )
            self.memory.add(
                Tier.PLAN_CACHE,
                template,
                task.id,
                step_idx,
                salience=0.8,
                source_ids=[episode.id],
                metadata={
                    "kind": "apc_plan_template",
                    "keywords": keywords,
                    "template_steps": template_steps,
                    "reuse_conditions": [
                        task.task_type,
                        task.horizon,
                        task.description,
                    ],
                    "extracted_from": "completed_test_time_planning_stage",
                },
            )
            return
        if self.architecture.is_baham_family:
            if self.architecture.uses_semantic_memory:
                if step_idx % 2 == 1 or any(
                    term in observation
                    for term in (
                        "repeated",
                        "abstraction",
                        "semantic",
                        "policy",
                        "metric",
                    )
                ):
                    self.memory.summarize_to_semantic(task.id, step_idx)
                self.memory.update_baham_fact_index(task.id, step_idx, task.description)
            if self.architecture.uses_plan_cache:
                if "plan" in plan or "matrix" in observation:
                    self.memory.cache_plan(task.id, step_idx, plan)
            if self.architecture.uses_archive:
                self.memory.archive_old(self.budget)

    def run(self, task: Task) -> RunResult:
        logs: list[StepLog] = []
        contradictions = 0
        total_latency = 0.0
        useful_total = redundant_total = retrieved_total = 0

        for idx, step in enumerate(task.steps, 1):
            # Every architecture receives the same task-phase query. The prototype must not
            # give BA-HAM oracle keywords that baselines do not receive.
            query = f"{task.description} {step.need}"
            with Timer() as timer:
                retrieved = self._retrieve(query)
                self.retrieval_calls += len(retrieved)
                retrieved_tokens = sum(i.token_cost for i in retrieved)
                self.token_cost += retrieved_tokens + count_tokens(query)
                useful = sum(
                    1 for i in retrieved if contains_any(i.content, step.required_facts)
                )
                redundant = max(0, len(retrieved) - useful)
                retrieved_total += len(retrieved)
                useful_total += useful
                redundant_total += redundant
                memory_text = " ".join(i.content for i in retrieved)
                facts_seen = [
                    f for f in step.required_facts if f.lower() in memory_text.lower()
                ]
                if any(d.lower() in memory_text.lower() for d in step.distractors):
                    contradictions += 1
                visible_observation = step.observation()
                output = f"Step {idx}: {step.need}. Evidence: {', '.join(facts_seen) or 'insufficient'}"
                plan = "evaluation matrix plan" if "matrix" in step.need else step.need
                self._write_memory(task, idx, visible_observation, plan)
                self.final_notes.append(output)
            total_latency += timer.ms
            logs.append(
                StepLog(
                    task.id,
                    self.architecture.value,
                    self.budget_regime.value,
                    idx,
                    [i.id for i in retrieved],
                    retrieved_tokens,
                    useful,
                    redundant,
                    "retrieve_and_update",
                    timer.ms,
                    output,
                )
            )

        final_query = task.query_for_final()
        final_retrieved = self._retrieve(final_query)
        final_text = " ".join(i.content for i in final_retrieved)
        final_tokens = sum(i.token_cost for i in final_retrieved) + count_tokens(
            final_query
        )
        self.token_cost += final_tokens
        self.retrieval_calls += len(final_retrieved)
        final_useful = sum(
            1 for i in final_retrieved if contains_any(i.content, task.final_required)
        )
        useful_total += final_useful
        retrieved_total += len(final_retrieved)
        redundant_total += max(0, len(final_retrieved) - final_useful)
        if any(
            d.lower() in final_text.lower()
            for step in task.steps
            for d in step.distractors
        ):
            contradictions += 1

        success = sum(
            1 for f in task.final_required if f.lower() in final_text.lower()
        ) / len(task.final_required)
        early_required = task.steps[0].required_facts if task.steps else []
        delayed_recall_success = (
            sum(1 for f in early_required if f.lower() in final_text.lower())
            / len(early_required)
            if early_required
            else 1.0
        )
        plan_consistency = max(0.0, 1.0 - contradictions / max(1, len(task.steps) + 1))
        retrieval_precision = (
            useful_total / retrieved_total
            if retrieved_total
            else (1.0 if self.architecture is Architecture.NO_MEMORY else 0.0)
        )
        useful_ratio = useful_total / max(1, retrieved_total)
        redundant_ratio = redundant_total / max(1, retrieved_total)
        robustness = success * plan_consistency
        cost_norm = success / max(1, self.token_cost)
        return RunResult(
            task.id,
            self.architecture.value,
            self.budget_regime.value,
            task.stress,
            task.seed,
            task.variant_id,
            task.horizon_steps,
            task.delayed_recall_gap,
            round(delayed_recall_success, 4),
            round(success, 4),
            self.token_cost,
            self.retrieval_calls,
            round(total_latency, 4),
            round(retrieval_precision, 4),
            round(useful_ratio, 4),
            round(redundant_ratio, 4),
            round(plan_consistency, 4),
            round(robustness, 4),
            round(cost_norm, 8),
            logs,
        )
