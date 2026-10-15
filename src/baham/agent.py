from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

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
from .memory import MemoryStore, extract_keywords, fact_index_cap

if TYPE_CHECKING:
    from .rl.controller import BahamRlController
    from .rl.trajectories import TrajectoryBuffer


class SimulatedAgent:
    def __init__(
        self,
        architecture: Architecture | str,
        budget_regime: BudgetRegime | str,
        budget: Budget,
        *,
        rl_controller: BahamRlController | None = None,
        rl_checkpoint: Path | None = None,
        prefer_rl: bool | None = None,
        rl_horizon: int | None = None,
    ):
        self.architecture = Architecture(architecture)
        self.budget_regime = BudgetRegime(budget_regime)
        self.budget = budget
        self.memory = MemoryStore(architecture=self.architecture)
        self.summary = ""
        self._hiagent = HiAgentSubgoalState()
        self._apc_trace: list[ApcTraceStep] = []
        # BA-HAM plan-cache trace: tool/plan steps for reusable low-token templates.
        self._baham_plan_trace: list[str] = []
        # Raw successful tool names, including revisits, for BA-HAM stop rules.
        self._baham_tool_calls: list[str] = []
        self.retrieval_calls = 0
        self.token_cost = 0
        self.final_notes: list[str] = []
        self._step_counter = 0
        self._rl_horizon = rl_horizon or 32
        self._trajectory: TrajectoryBuffer | None = None
        # Default BA-HAM uses RL with utility fallback; baham_utility forces heuristic.
        if prefer_rl is None:
            prefer_rl = self.architecture.uses_rl_controller
        self.prefer_rl = prefer_rl
        self._rl: BahamRlController | None
        if rl_controller is not None:
            self._rl = rl_controller
        elif self.prefer_rl:
            from .rl.controller import BahamRlController

            self._rl = BahamRlController.maybe_load(rl_checkpoint)
        else:
            self._rl = None

    def begin_trajectory(
        self,
        *,
        run_id: str,
        agent_type: str = "",
        goal: str = "",
    ) -> None:
        """Start logging retrieve decisions for offline imitation / REINFORCE."""
        from .rl.trajectories import TrajectoryBuffer, rl_logging_enabled

        if not rl_logging_enabled():
            self._trajectory = None
            return
        if not self.architecture.is_baham_family:
            self._trajectory = None
            return
        self._trajectory = TrajectoryBuffer(
            run_id=run_id,
            architecture=self.architecture.value,
            budget_regime=self.budget_regime.value,
            agent_type=agent_type,
            goal=goal,
        )

    def finalize_trajectory(
        self, *, success: bool | float, token_cost: int
    ) -> Path | None:
        """Persist buffered retrieve logs with an episode return."""
        if self._trajectory is None:
            return None
        path = self._trajectory.finalize(success=success, token_cost=token_cost)
        self._trajectory = None
        return path

    def _pre_retrieve_labels(
        self, query: str, *, step: int
    ) -> tuple[list[float], list[bool], int] | None:
        """State / mask / expert index before retrieve (for trajectory logging)."""
        if self._trajectory is None:
            return None
        from .rl.actions import decode_action
        from .rl.controller import BahamRlController, infer_expert_action
        from .rl.state import encode_state

        state = encode_state(
            self.memory,
            self.budget,
            query,
            step=step,
            horizon=self._rl_horizon,
            budget_regime=self.budget_regime,
        )
        ctrl = self._rl or BahamRlController(policy=None)
        mask = ctrl._mask(self.memory, query, self.budget)
        expert = infer_expert_action(
            self.memory,
            query,
            self.budget,
            step=step,
            horizon=self._rl_horizon,
        )
        expert_idx = expert.index
        if not mask[expert_idx]:
            expert_idx = next(
                (
                    i
                    for i, ok in enumerate(mask)
                    if ok and decode_action(i).route == "mixed"
                ),
                next(i for i, ok in enumerate(mask) if ok),
            )
        return state, mask, expert_idx

    def _log_retrieve_decision(
        self,
        query: str,
        *,
        step: int,
        labels: tuple[list[float], list[bool], int],
    ) -> None:
        """Record pre-retrieve labels plus the action the controller applied."""
        if self._trajectory is None:
            return
        from .rl.actions import decode_action

        state, mask, expert_idx = labels
        used_fallback = bool(getattr(self._rl, "used_fallback", False))
        last = getattr(self._rl, "last_action", None) if self._rl else None
        if last is not None:
            policy_idx = last.index
            route, k, maintenance = last.route, last.k, last.maintenance
        else:
            policy_idx = expert_idx
            expert_action = decode_action(expert_idx)
            route, k, maintenance = (
                expert_action.route,
                expert_action.k,
                expert_action.maintenance,
            )
            used_fallback = True
        self._trajectory.record(
            step=step,
            query=query,
            state=state,
            mask=mask,
            expert_index=expert_idx,
            policy_index=policy_idx,
            used_fallback=used_fallback,
            route=route,
            k=k,
            maintenance=maintenance,
        )

    def _retrieve(self, query: str, *, final: bool = False):
        if self.architecture.is_label_free:
            return self._retrieve_label_free(query, final=final)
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
                query,
                self.budget.max_retrievals_per_step,
                max_tokens=self.budget.max_context_tokens,
            )
        if self.architecture is Architecture.HIAGENT:
            return self.memory.retrieve_hiagent(query, self.budget)
        if self.architecture is Architecture.AGENTIC_PLAN_CACHING:
            return self.memory.retrieve_agentic_plan_cache(query, self.budget)
        if self.architecture in {Architecture.FIXED_RAG, Architecture.HYBRID_RAG}:
            return self.memory.retrieve_fixed(
                query,
                self.budget.max_retrievals_per_step,
                hybrid=self.architecture.uses_hybrid_retrieval,
                max_tokens=self.budget.max_context_tokens,
            )
        # BA-HAM family: RL controller when enabled, else utility heuristic.
        step = max(1, self._step_counter)
        labels = self._pre_retrieve_labels(query, step=step)
        if (
            self.prefer_rl
            and self._rl is not None
            and self.architecture.uses_rl_controller
        ):
            items = self._rl.retrieve(
                self.memory,
                self.budget,
                query,
                hybrid=self.architecture.uses_hybrid_retrieval,
                step=step,
                horizon=self._rl_horizon,
                budget_regime=self.budget_regime,
            )
        else:
            items = self.memory.retrieve_baham(
                query, self.budget, hybrid=self.architecture.uses_hybrid_retrieval
            )
        if labels is not None:
            self._log_retrieve_decision(query, step=step, labels=labels)
        if self.architecture is Architecture.BAHAM:
            from .memory import attach_policy_rule

            items = attach_policy_rule(self.memory, items, query, self.budget)
        return items

    # -- Label-free configurations (docs/PREREG_LABEL_FREE_FIX.md) -----------
    def _write_label_free(self, task: Task, step: int, observation: str) -> None:
        from .label_free import SALIENCE, segment

        if self.architecture is Architecture.BAHAM_LF:
            # Uniform trust: no keyword-derived trust or risk (F4). The episodic
            # trace keeps BA-HAM's maintenance unchanged; segments are the
            # candidate facts, stored uncapped (F2).
            self.memory.add(
                Tier.EPISODIC, observation, task.id, step, salience=SALIENCE
            )
            for part in segment(observation):
                self.memory.add(Tier.SEMANTIC, part, task.id, step, salience=SALIENCE)
            self.memory.archive_old(self.budget)
            return
        for part in segment(observation):
            self.memory.add(Tier.EPISODIC, part, task.id, step, salience=SALIENCE)

    def _retrieve_label_free(self, query: str, *, final: bool) -> list[MemoryItem]:
        from .label_free import pack_cap, pack_label_free

        if self.architecture is Architecture.BAHAM_LF:
            if not final:
                return []  # C3: non-final step, empty pack
            return pack_label_free(
                self.memory.owned_tier(Tier.SEMANTIC), query, self.budget
            )
        # BR-atomic: Budgeted Retrieval over segments, same item cap (C4).
        return self.memory.retrieve_fixed(
            query, pack_cap(self.budget), max_tokens=self.budget.max_context_tokens
        )

    # -- MemoryController seam -------------------------------------------------
    # Public, framework-agnostic entry points used by agent orchestrators. These
    # satisfy ``baham.memory_controller.MemoryController`` and delegate to the
    # architecture-specific policies below.

    def retrieve(self, query: str, *, final: bool = False) -> list[MemoryItem]:
        """Return the budgeted memory items relevant to ``query``.

        ``final`` marks the step at which a final report is due. Only the
        label-free configurations route on it; every other architecture
        ignores it, so their behaviour is unchanged.
        """
        return self._retrieve(query, final=final)

    def write(self, task: Task, step: int, observation: str, plan: str) -> None:
        """Commit a step observation into tiered memory under budget policy."""
        self._step_counter = step
        if self.architecture.is_label_free:
            self._write_label_free(task, step, observation)
            return
        if task.horizon_steps:
            self._rl_horizon = max(self._rl_horizon, task.horizon_steps)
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
        # The third-party APC reimplementation (no author code exists) keys the cache by one normalized intent phrase and
        # applies LRU eviction.  Preserve that behavior inside the benchmark
        # store instead of letting APC become a semantic-memory baseline.
        cache_key = (keywords[0] if keywords else task.task_type).strip().lower()
        self.memory.plan_cache = [
            item
            for item in self.memory.plan_cache
            if not (
                item.metadata.get("kind") == APC_TEMPLATE_KIND
                and item.metadata.get("cache_key") == cache_key
            )
        ]
        self.memory.add(
            Tier.PLAN_CACHE,
            template,
            task.id,
            step_idx,
            salience=0.8,
            metadata={
                "kind": APC_TEMPLATE_KIND,
                "cache_key": cache_key,
                "keywords": keywords,
                "template_steps": template_steps,
                "reuse_conditions": reuse_conditions,
                "extracted_from": "completed_test_time_execution_log",
            },
        )
        max_cache_size = 128
        apc_items = [
            item
            for item in self.memory.plan_cache
            if item.metadata.get("kind") == APC_TEMPLATE_KIND
        ]
        if len(apc_items) > max_cache_size:
            evict_ids = {
                item.id for item in apc_items[: len(apc_items) - max_cache_size]
            }
            self.memory.plan_cache = [
                item for item in self.memory.plan_cache if item.id not in evict_ids
            ]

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
        if not self.architecture.is_baham_family:
            return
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
        if self.architecture.uses_plan_cache:
            self._update_baham_plan_cache(task, step_idx, observation, plan)
        # Maintenance: RL soft choice + hard index/archive guarantees for BA-HAM;
        # baham_utility / ablations keep the pure utility write path.
        if (
            self.prefer_rl
            and self._rl is not None
            and self.architecture.uses_rl_controller
        ):
            self._rl.maintain(
                self.memory,
                task,
                step_idx,
                self.budget,
                query=task.query_for_final(),
                horizon=self._rl_horizon,
                budget_regime=self.budget_regime,
                heuristic_fallback=True,
            )
            return
        if self.architecture.uses_semantic_memory:
            self.memory.update_baham_fact_index(
                task.id,
                step_idx,
                task.description,
                max_facts=fact_index_cap(self.budget.max_context_tokens),
            )
        if self.architecture.uses_archive:
            self.memory.archive_old(self.budget)

    def _update_baham_plan_cache(
        self, task: Task, step_idx: int, observation: str, plan: str
    ) -> None:
        """Accumulate workflow steps and cache a reusable plan on success.

        Real agents rarely emit the literal word ``plan``; we treat tool names
        and FINISH as workflow steps so the plan-cache actually fills and later
        runs can hit a low-token template.
        """
        obs = observation or ""
        tool_from_obs = ""
        if obs.startswith("Tool "):
            tool_from_obs = obs.split()[1].strip().rstrip(":").lower()
        plan_name = tool_from_obs or (plan or "").strip()
        is_finish = plan_name == "finish" or obs.startswith("FINISH:")
        is_error = obs.startswith(("Tool error", "Unknown tool", "Invalid JSON"))
        skip_names = {"", "finish", "parse_error"}

        if tool_from_obs and tool_from_obs not in skip_names and not is_error:
            self._baham_tool_calls.append(tool_from_obs)

        if plan_name not in skip_names and not is_error:
            if not self._baham_plan_trace or self._baham_plan_trace[-1] != plan_name:
                self._baham_plan_trace.append(plan_name)

        # Cache on finish, classic synthetic "plan/matrix" cues, or once a
        # short successful tool workflow is available (mid-run reuse).
        mid_run_ready = len(self._baham_plan_trace) >= 3
        should_cache = (
            is_finish
            or mid_run_ready
            or (
                ("plan" in plan_name.lower() or "matrix" in obs.lower())
                and not is_error
            )
        )
        if not should_cache:
            return

        steps = list(self._baham_plan_trace)
        if is_finish and "finish" not in steps:
            steps.append("finish")
        if not steps:
            steps = [plan_name or "finish"]

        self.memory.cache_plan(
            task.id,
            step_idx,
            plan_name or "finish",
            keywords=extract_keywords(task.description, limit=10),
            template_steps=steps,
            goal=task.description,
        )
        # Reset only after a completed trajectory so mid-run templates can
        # keep growing toward a finish-time plan.
        if is_finish:
            self._baham_plan_trace = []
            self._baham_tool_calls = []
