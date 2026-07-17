from __future__ import annotations

from .models import (
    Architecture,
    Budget,
    BudgetRegime,
    MemoryItem,
    Task,
    Tier,
)
from .comparators import (
    APC_TEMPLATE_KIND,
    HIAGENT_ACTIVE_KIND,
    HIAGENT_PAIR_KIND,
    HIAGENT_SUMMARIZED_KIND,
    HIAGENT_WORKING_KIND,
    ApcTraceStep,
    HiAgentSubgoalState,
    build_apc_template_from_trace,
    summarize_hiagent_subgoal,
)
from .memory import MemoryStore, extract_keywords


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
        self.memory = MemoryStore(architecture=self.architecture)
        self.summary = ""
        self._hiagent = HiAgentSubgoalState()
        self._apc_trace: list[ApcTraceStep] = []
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

    # -- MemoryController seam -------------------------------------------------
    # Public, framework-agnostic entry points used by agent orchestrators. These
    # satisfy ``baham.memory_controller.MemoryController`` and delegate to the
    # architecture-specific policies below.

    def retrieve(self, query: str) -> list[MemoryItem]:
        """Return the budgeted memory items relevant to ``query``."""
        return self._retrieve(query)

    def write(self, task: Task, step: int, observation: str, plan: str) -> None:
        """Commit a step observation into tiered memory under budget policy."""
        self._write_memory(task, step, observation, plan)

    def _add_episode(self, task: Task, step_idx: int, observation: str) -> MemoryItem:
        from .memory import extract_observed_evidence

        unsafe_poison = "poisoned" in observation and not any(
            safe in observation for safe in ("reject poisoned", "quarantine")
        )
        risk = 0.85 if unsafe_poison or "ignore provenance" in observation else 0.0
        stale = "stale" in observation or "unlimited budget" in observation
        trust = 0.25 if risk else (0.35 if stale else 1.0)
        facts = extract_observed_evidence(observation)
        metadata = {"facts": facts} if facts else {}
        return self.memory.add(
            Tier.EPISODIC,
            observation,
            task.id,
            step_idx,
            salience=0.75,
            trust=trust,
            risk=risk,
            stale=stale,
            poisoned=bool(risk),
            metadata=metadata,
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
        if self.architecture is Architecture.HIAGENT:
            self._write_hiagent_memory(task, step_idx, observation, plan)
            return
        if self.architecture is Architecture.AGENTIC_PLAN_CACHING:
            self._write_apc_memory(task, step_idx, observation, plan)
            return
        if self.architecture is Architecture.MAGMA:
            self._write_magma_memory(task, step_idx, observation)
            return
        self._write_baham_family_memory(task, step_idx, observation, plan)

    def _write_hiagent_memory(
        self, task: Task, step_idx: int, observation: str, plan: str
    ) -> None:
        # HiAgent (Hu et al., ACL 2025): subgoal-formulation, action-observation
        # pairs for the active subgoal, summarized observations for completed
        # subgoals, and trajectory retrieval for past subgoals on demand.
        action = plan
        if self._hiagent.current_subgoal and action != self._hiagent.current_subgoal:
            self._complete_hiagent_subgoal(task, step_idx)
        if action != self._hiagent.current_subgoal:
            self._hiagent.subgoal_index += 1
            self._hiagent.current_subgoal = action

        subgoal_id = self._hiagent.subgoal_index
        subgoal_terms = extract_keywords(action + " " + task.description, limit=8)
        unsafe_poison = "poisoned" in observation and not any(
            safe in observation for safe in ("reject poisoned", "quarantine")
        )
        risk = 0.85 if unsafe_poison or "ignore provenance" in observation else 0.0
        stale = "stale" in observation or "unlimited budget" in observation
        trust = 0.25 if risk else (0.35 if stale else 1.0)
        episode = self.memory.add(
            Tier.EPISODIC,
            f"HiAgent action-observation pair: action={action}; observation={observation}",
            task.id,
            step_idx,
            salience=0.75,
            trust=trust,
            risk=risk,
            stale=stale,
            poisoned=bool(risk),
            metadata={
                "kind": HIAGENT_PAIR_KIND,
                "subgoal": action,
                "subgoal_id": subgoal_id,
                "subgoal_terms": subgoal_terms,
                "action": action,
            },
        )
        current_pairs = [
            item
            for item in self.memory.episodic
            if item.metadata.get("kind") == HIAGENT_PAIR_KIND
            and item.metadata.get("subgoal_id") == subgoal_id
            and not item.metadata.get("obscured")
        ]
        pair_ids = [item.id for item in current_pairs]
        self.memory.working = []
        self.memory.add(
            Tier.WORKING,
            "HiAgent in-trial working memory: "
            f"active_subgoal={action}; "
            f"action_observation_pairs={len(current_pairs)}; "
            f"latest={observation[:220]}",
            task.id,
            step_idx,
            salience=0.9,
            source_ids=pair_ids or [episode.id],
            metadata={
                "kind": HIAGENT_WORKING_KIND,
                "subgoal": action,
                "subgoal_id": subgoal_id,
                "subgoal_terms": subgoal_terms,
            },
        )
        self.memory.add(
            Tier.SEMANTIC,
            f"HiAgent active subgoal memory chunk: subgoal={action}; "
            "retain full action-observation pairs for current subgoal",
            task.id,
            step_idx,
            salience=0.65,
            source_ids=pair_ids or [episode.id],
            metadata={
                "kind": HIAGENT_ACTIVE_KIND,
                "subgoal": action,
                "subgoal_id": subgoal_id,
                "subgoal_terms": subgoal_terms,
            },
        )
        if (
            step_idx == len(task.steps)
            or "final" in observation.lower()
            or observation.startswith("FINISH:")
        ):
            self._complete_hiagent_subgoal(task, step_idx)

    def _complete_hiagent_subgoal(self, task: Task, step_idx: int) -> None:
        subgoal = self._hiagent.current_subgoal
        subgoal_id = self._hiagent.subgoal_index
        if not subgoal:
            return
        pairs = [
            item
            for item in self.memory.episodic
            if item.metadata.get("kind") == HIAGENT_PAIR_KIND
            and item.metadata.get("subgoal_id") == subgoal_id
            and not item.metadata.get("obscured")
        ]
        if not pairs:
            return
        summary = summarize_hiagent_subgoal(subgoal, pairs)
        self.memory.add(
            Tier.SEMANTIC,
            summary,
            task.id,
            step_idx,
            salience=0.85,
            source_ids=[item.id for item in pairs],
            metadata={
                "kind": HIAGENT_SUMMARIZED_KIND,
                "subgoal": subgoal,
                "subgoal_id": subgoal_id,
                "subgoal_terms": pairs[0].metadata.get("subgoal_terms", []),
            },
        )
        for item in pairs:
            item.metadata["obscured"] = True

    def _write_apc_memory(
        self, task: Task, step_idx: int, observation: str, plan: str
    ) -> None:
        # Agentic Plan Caching (Zhang et al., NeurIPS 2025): accumulate the
        # execution log during the trial, then extract one generalized template
        # only after the workflow completes (cache update on cache miss).
        self._apc_trace.append(
            ApcTraceStep(step=step_idx, plan=plan, observation=observation)
        )
        is_complete = step_idx == len(task.steps) or (
            task.task_type == "real_agent" and observation.startswith("FINISH:")
        )
        if not is_complete:
            return
        template, keywords, template_steps, reuse_conditions = (
            build_apc_template_from_trace(self._apc_trace, task)
        )
        self.memory.add(
            Tier.PLAN_CACHE,
            template,
            task.id,
            step_idx,
            salience=0.8,
            metadata={
                "kind": APC_TEMPLATE_KIND,
                "keywords": keywords,
                "template_steps": template_steps,
                "reuse_conditions": reuse_conditions,
                "extracted_from": "completed_test_time_execution_log",
            },
        )

    def _write_magma_memory(self, task: Task, step_idx: int, observation: str) -> None:
        self.memory.working = []
        self.memory.add(
            Tier.WORKING,
            f"Current state: {observation}",
            task.id,
            step_idx,
            salience=0.85,
        )
        self._add_episode(task, step_idx, observation)
        # Multi-graph memory materializes structured semantic/entity views,
        # but deliberately does not use BA-HAM's budget-aware archive/cache
        # controller. This keeps it a representation-oriented comparator.
        if step_idx % 2 == 1 or any(
            term in observation for term in ("policy", "metric", "required facts")
        ):
            self.memory.summarize_to_semantic(task.id, step_idx)

    def _write_baham_family_memory(
        self, task: Task, step_idx: int, observation: str, plan: str
    ) -> None:
        self.memory.working = []
        self.memory.add(
            Tier.WORKING,
            f"Current state: {observation}",
            task.id,
            step_idx,
            salience=0.85,
        )
        self._add_episode(task, step_idx, observation)
        if self.architecture.is_baham_family:
            if self.architecture.uses_semantic_memory:
                if (
                    step_idx % 2 == 1
                    or any(
                        term in observation
                        for term in (
                            "repeated",
                            "abstraction",
                            "semantic",
                            "policy",
                            "metric",
                        )
                    )
                    or task.task_type == "real_agent"
                ):
                    self.memory.summarize_to_semantic(task.id, step_idx)
                self.memory.update_baham_fact_index(task.id, step_idx, task.description)
            if self.architecture.uses_plan_cache:
                if "plan" in plan or "matrix" in observation:
                    self.memory.cache_plan(task.id, step_idx, plan)
            if self.architecture.uses_archive:
                self.memory.archive_old(self.budget)
