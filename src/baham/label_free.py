"""Label-free memory configurations (docs/PREREG_LABEL_FREE_FIX.md).

``BA-HAM-LF`` and ``BR-atomic`` read no benchmark labels and no keyword lists.
Both use the same segmenter, so a difference between them is attributable to
the controller rather than to segment granularity.
"""

from __future__ import annotations

import re

from .memory import fact_index_cap
from .models import Budget, MemoryItem
from .scoring import relevance, terms

# F1: split on these characters and on line breaks only. Never on "and": one
# required fact in the store suite contains it.
_SPLIT = re.compile(r"[,;.:\n]+")

SALIENCE = 0.75
RELEVANCE_WEIGHT = 1.8
COST_SCALE = 40.0
NOVELTY_MIN = 0.20


def segment(text: str) -> list[str]:
    """Split an observation into atomic candidate facts, without word lists."""
    return [part.strip() for part in _SPLIT.split(text) if part.strip()]


def pack_cap(budget: Budget) -> int:
    """Item cap for a final pack: the regime's fact-index cap (F2, C4)."""
    return fact_index_cap(budget.max_context_tokens)


def pack_label_free(
    candidates: list[MemoryItem], query: str, budget: Budget
) -> list[MemoryItem]:
    """F4: rank by salience, relevance and token cost; no keyword-derived terms.

    Admission keeps the regime's relevance gate. Trust, risk, tier bonuses and
    kind bonuses are not used. A novelty filter drops near-duplicates, and the
    pack stops at the item cap and the context-token cap.
    """
    scored: list[tuple[float, MemoryItem]] = []
    for item in candidates:
        rel = relevance(query, item.content)
        if rel < budget.relevance_threshold:
            continue
        utility = (
            item.salience
            + RELEVANCE_WEIGHT * rel
            - budget.cost_weight * item.token_cost / COST_SCALE
        )
        if utility > 0:
            scored.append((utility, item))
    scored.sort(key=lambda pair: (-pair[0], pair[1].step, pair[1].id))

    cap = pack_cap(budget)
    selected: list[MemoryItem] = []
    seen: set[str] = set()
    tokens = 0
    for _utility, item in scored:
        if len(selected) >= cap:
            break
        item_terms = terms(item.content)
        if selected and len(item_terms - seen) / max(1, len(item_terms)) < NOVELTY_MIN:
            continue
        if tokens + item.token_cost > budget.max_context_tokens:
            continue
        selected.append(item)
        seen |= item_terms
        tokens += item.token_cost
    return selected
