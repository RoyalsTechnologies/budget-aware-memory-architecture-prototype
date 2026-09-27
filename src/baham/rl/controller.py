"""BA-HAM RL controller with utility-heuristic fallback."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from ..config import PROJECT_ROOT
from ..memory import fact_index_cap
from ..models import Budget, BudgetRegime, MemoryItem, Task
from .actions import BahamAction, action_mask, decode_action, encode_action
from .apply import (
    apply_maintenance_action,
    apply_retrieve_action,
    pin_fact_index_on_recall,
)
from .policy import LinearSoftmaxPolicy
from .state import encode_state

if TYPE_CHECKING:
    from ..memory import MemoryStore


def default_checkpoint_path() -> Path:
    env = os.getenv("BAHAM_RL_CHECKPOINT", "").strip()
    if env:
        return Path(env)
    return PROJECT_ROOT / "outputs" / "rl" / "baham_policy.json"


def rl_disabled() -> bool:
    return os.getenv("BAHAM_RL_DISABLE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


class BahamRlController:
    """Learned discrete controller; falls back to ``retrieve_baham`` utility.

    Retrieve path:
      1. Encode state, sample/greedy action under a legality mask.
      2. Apply route+k selection.
      3. If empty / error / no policy → heuristic ``store.retrieve_baham``.

    Write-side maintenance uses the last retrieve action when present; otherwise
    a fresh greedy action. With no policy, heuristic index+archive runs.
    """

    def __init__(
        self,
        policy: LinearSoftmaxPolicy | None = None,
        checkpoint: Path | None = None,
        *,
        greedy: bool = True,
        fallback: bool = True,
    ):
        self.policy = policy
        self.checkpoint = checkpoint
        self.greedy = greedy
        self.fallback = fallback
        self.last_action: BahamAction | None = None
        self.used_fallback = False
        if rl_disabled():
            self.mode = "disabled"
            self.policy = None
        elif policy is not None:
            self.mode = "rl"
        else:
            self.mode = "heuristic"

    @classmethod
    def maybe_load(
        cls,
        checkpoint: Path | None = None,
        *,
        greedy: bool = True,
    ) -> BahamRlController:
        if rl_disabled():
            ctrl = cls(policy=None, greedy=greedy)
            ctrl.mode = "disabled"
            return ctrl
        path = checkpoint or default_checkpoint_path()
        if path.is_file():
            try:
                policy = LinearSoftmaxPolicy.load(path)
                return cls(policy=policy, checkpoint=path, greedy=greedy)
            except Exception:
                pass
        return cls(policy=None, checkpoint=path, greedy=greedy)

    def _mask(self, store: MemoryStore, query: str, budget: Budget) -> list[bool]:
        return action_mask(
            has_plan=store.best_plan_cache_hit(query) is not None,
            has_fact_index=any(
                i.metadata.get("kind") == "baham_fact_index" for i in store.semantic
            ),
            has_episodic=bool(store.episodic),
            has_semantic=bool(store.semantic),
            has_archive=bool(store.archive),
            max_retrievals=budget.max_retrievals_per_step,
            cheap_mode=budget.max_context_tokens <= 75,
        )

    def choose_action(
        self,
        store: MemoryStore,
        budget: Budget,
        query: str,
        *,
        step: int,
        horizon: int,
        budget_regime: BudgetRegime | str,
        explore: bool = False,
    ) -> BahamAction | None:
        if self.policy is None:
            return None
        state = encode_state(
            store,
            budget,
            query,
            step=step,
            horizon=horizon,
            budget_regime=budget_regime,
        )
        mask = self._mask(store, query, budget)
        if explore:
            idx = self.policy.sample(state, mask)
        else:
            idx = self.policy.greedy(state, mask)
        return decode_action(idx)

    def retrieve(
        self,
        store: MemoryStore,
        budget: Budget,
        query: str,
        *,
        hybrid: bool = False,
        step: int = 1,
        horizon: int = 1,
        budget_regime: BudgetRegime | str = BudgetRegime.BALANCED,
        explore: bool = False,
    ) -> list[MemoryItem]:
        self.used_fallback = False
        self.last_action = None
        if self.policy is None:
            self.used_fallback = True
            if self.mode != "disabled":
                self.mode = "heuristic"
            return store.retrieve_baham(query, budget, hybrid=hybrid)

        try:
            action = self.choose_action(
                store,
                budget,
                query,
                step=step,
                horizon=horizon,
                budget_regime=budget_regime,
                explore=explore,
            )
            if action is None:
                raise RuntimeError("no action")
            self.last_action = action
            selected = apply_retrieve_action(
                store, action, query, budget, hybrid=hybrid
            )
            selected = pin_fact_index_on_recall(
                store, selected, query, budget, k=action.k
            )
            if selected:
                self.mode = "rl"
                return selected
            if not self.fallback:
                return []
            self.used_fallback = True
            return store.retrieve_baham(query, budget, hybrid=hybrid)
        except Exception:
            if not self.fallback:
                raise
            self.used_fallback = True
            return store.retrieve_baham(query, budget, hybrid=hybrid)

    def maintain(
        self,
        store: MemoryStore,
        task: Task,
        step: int,
        budget: Budget,
        *,
        query: str = "",
        horizon: int = 1,
        budget_regime: BudgetRegime | str = BudgetRegime.BALANCED,
        heuristic_fallback: bool = True,
    ) -> BahamAction | None:
        """Apply RL soft maintenance, then enforce hard BA-HAM budget rules.

        Soft (learned): noop / update_fact_index / eager archive_old.
        Hard (always when ``heuristic_fallback``):
          - refresh the compact fact index when semantic memory is enabled
          - archive when episodic length exceeds ``max_archive_items``
        """
        action = self.last_action
        if action is None and self.policy is not None:
            action = self.choose_action(
                store,
                budget,
                query or task.query_for_final(),
                step=step,
                horizon=horizon,
                budget_regime=budget_regime,
            )

        if action is not None and self.policy is not None:
            apply_maintenance_action(store, action, task, step, budget)
        elif heuristic_fallback:
            action = encode_action("mixed", 1, "update_fact_index")

        if heuristic_fallback:
            arch = store.architecture
            # Hard guarantee: keep the compact fact index fresh for delayed recall.
            if arch is None or arch.uses_semantic_memory:
                store.update_baham_fact_index(
                    task.id,
                    step,
                    task.description,
                    max_facts=fact_index_cap(budget.max_context_tokens),
                )
            # Hard budget: never leave episodic above the archive cap.
            if arch is None or arch.uses_archive:
                if len(store.episodic) > budget.max_archive_items:
                    store.archive_old(budget)

        return action


def infer_expert_action(
    store: MemoryStore,
    query: str,
    budget: Budget,
    *,
    step: int,
    horizon: int,
) -> BahamAction:
    """Map heuristic retrieve_baham intent to a discrete expert action.

    Prefer thrifty packs: mid-horizon and recall both use k=1. A generous
    budget may use k=2 so one provenance source can follow the index.
    Index text alone carries delayed-recall facts.
    """
    q = query.lower()
    has_recall_cue = any(
        cue in q
        for cue in (
            "final deliverable",
            "recover",
            "recall",
            "early_fact",
            "synthesize",
        )
    )
    # Only spend on recall packs near the end or on explicit final queries.
    near_end = step >= max(1, horizon - 1)
    recall = has_recall_cue and (
        near_end or "final deliverable" in q or q.strip().startswith("recover")
    )
    has_index = any(
        i.metadata.get("kind") == "baham_fact_index" for i in store.semantic
    )
    plan_hit = store.best_plan_cache_hit(query)
    finished_plan = False
    if plan_hit is not None:
        template_steps = plan_hit[1].metadata.get("template_steps") or []
        finished_plan = "finish" in {str(step).lower() for step in template_steps}
    if recall and has_index:
        route = "fact_index"
        # Strict and balanced: index only. Generous may attach one source.
        k = (
            min(2, budget.max_retrievals_per_step)
            if budget.max_context_tokens >= 210
            else 1
        )
    elif finished_plan and not recall:
        # Only recommend finished templates (cross-episode reuse). Incomplete
        # same-run plans are chat-redundant and inflate live-agent tokens.
        route = "plan_cache"
        k = 1
    else:
        route = "mixed"
        k = 1
    if len(store.episodic) > budget.max_archive_items:
        maint = "archive_old"
    elif step % 2 == 1 or recall or step >= max(1, horizon - 1):
        maint = "update_fact_index"
    else:
        maint = "noop"
    return encode_action(route, k, maint)
