"""Apply discrete BA-HAM RL actions onto ``MemoryStore``."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..memory import fact_index_cap, recall_source_limit
from ..models import Budget, MemoryItem, Tier, Task
from ..retrieval import hybrid_relevance
from ..scoring import relevance
from .actions import BahamAction

if TYPE_CHECKING:
    from ..memory import MemoryStore


def _score(query: str, content: str, hybrid: bool) -> float:
    return hybrid_relevance(query, content) if hybrid else relevance(query, content)


def _top_k(
    items: list[MemoryItem],
    query: str,
    k: int,
    budget: Budget,
    hybrid: bool,
) -> list[MemoryItem]:
    scored = [(_score(query, item.content, hybrid), item) for item in items]
    scored.sort(key=lambda x: x[0], reverse=True)
    selected: list[MemoryItem] = []
    tokens = 0
    for _, item in scored:
        if len(selected) >= k:
            break
        if tokens + item.token_cost > budget.max_context_tokens:
            continue
        selected.append(item)
        tokens += item.token_cost
    return selected


def _fact_index_item(store: MemoryStore) -> MemoryItem | None:
    for item in store.owned_tier(Tier.SEMANTIC):
        if item.metadata.get("kind") == "baham_fact_index":
            return item
    return None


def _is_recall_query(query: str) -> bool:
    q = query.lower()
    return any(
        cue in q
        for cue in (
            "final deliverable",
            "recover",
            "produce",
            "synthesize",
            "recall",
            "earlier",
            "previous",
            "early fact",
            "early_fact",
        )
    )


def pin_fact_index_on_recall(
    store: MemoryStore,
    selected: list[MemoryItem],
    query: str,
    budget: Budget,
    *,
    k: int,
) -> list[MemoryItem]:
    """Hard delayed-recall pin: recall packs must include the compact index.

    Keeps token thrift (index-first, truncate to ``k``) while preventing a
    learned ``mixed`` action from returning a single partial archive item.
    """
    if not _is_recall_query(query):
        return selected
    index = _fact_index_item(store)
    if index is None:
        return selected
    if any(item.metadata.get("kind") == "baham_fact_index" for item in selected):
        return selected[: max(1, min(k, budget.max_retrievals_per_step))]
    limit = max(1, min(k, budget.max_retrievals_per_step))
    rest = [item for item in selected if item.id != index.id]
    pinned = [index]
    tokens = index.token_cost
    for item in rest:
        if len(pinned) >= limit:
            break
        if tokens + item.token_cost > budget.max_context_tokens:
            continue
        pinned.append(item)
        tokens += item.token_cost
    return pinned


def apply_retrieve_action(
    store: MemoryStore,
    action: BahamAction,
    query: str,
    budget: Budget,
    *,
    hybrid: bool = False,
) -> list[MemoryItem]:
    """Select memory items for the given RL retrieve action."""
    k = min(action.k, budget.max_retrievals_per_step)
    by_id = {item.id: item for item in store.owned_items()}
    recall = _is_recall_query(query)

    if action.route == "plan_cache":
        hit = store.best_plan_cache_hit(query)
        if hit is None:
            return []
        template_steps = hit[1].metadata.get("template_steps") or []
        finished_plan = "finish" in {str(step).lower() for step in template_steps}
        # Incomplete same-run templates are redundant with the agent chat.
        if not finished_plan and not recall:
            return []
        selected = [hit[1]]
        # Mid-horizon: plan alone. Recall: optional compact index, no sources.
        index = _fact_index_item(store)
        if recall and index is not None and k > 1:
            selected.append(index)
        return selected[:k]

    if action.route == "fact_index":
        index = _fact_index_item(store)
        if index is None:
            return []
        selected = [index]
        # Index-only except a generous budget, which may attach one source.
        if not recall or recall_source_limit(budget.max_context_tokens) < 1:
            return selected
        tokens = index.token_cost
        for source_id in index.source_ids:
            if len(selected) >= min(k, 2):
                break
            source = by_id.get(source_id)
            if source is None:
                continue
            if tokens + source.token_cost > budget.max_context_tokens:
                continue
            selected.append(source)
            tokens += source.token_cost
            break
        return selected

    if action.route == "episodic":
        return _top_k(store.owned_tier(Tier.EPISODIC), query, k, budget, hybrid)
    if action.route == "semantic":
        return _top_k(store.owned_tier(Tier.SEMANTIC), query, k, budget, hybrid)
    if action.route == "archive":
        return _top_k(store.owned_tier(Tier.ARCHIVE), query, k, budget, hybrid)

    # mixed: reuse the proven utility packer, then truncate to k
    packed = store.retrieve_baham(query, budget, hybrid=hybrid)
    return packed[:k]


def apply_maintenance_action(
    store: MemoryStore,
    action: BahamAction,
    task: Task,
    step: int,
    budget: Budget,
) -> None:
    """Apply post-write maintenance chosen by the RL controller."""
    if action.maintenance == "noop":
        return
    arch = store.architecture
    if action.maintenance == "update_fact_index":
        if arch is None or arch.uses_semantic_memory:
            store.update_baham_fact_index(
                task.id,
                step,
                task.description,
                max_facts=fact_index_cap(budget.max_context_tokens),
            )
        return
    if action.maintenance == "archive_old":
        if arch is None or arch.uses_archive:
            store.archive_old(budget)
