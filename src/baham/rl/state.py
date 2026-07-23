"""State encoder for the BA-HAM RL memory controller."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..models import Budget, BudgetRegime, Tier
from ..scoring import terms

if TYPE_CHECKING:
    from ..memory import MemoryStore

# Fixed feature layout (keep stable for checkpoints).
STATE_DIM = 20

_RECALL_CUES = (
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


def encode_state(
    store: MemoryStore,
    budget: Budget,
    query: str,
    *,
    step: int,
    horizon: int,
    budget_regime: BudgetRegime | str,
) -> list[float]:
    """Encode a fixed-length state vector in ``[0, 1]``-ish range."""
    regime = BudgetRegime(budget_regime)
    items = store.owned_items()
    working_tokens = sum(i.token_cost for i in store.owned_tier(Tier.WORKING))
    fill = working_tokens / max(1, budget.max_context_tokens)

    n_ep = len(store.owned_tier(Tier.EPISODIC))
    n_sem = len(store.owned_tier(Tier.SEMANTIC))
    n_plan = len(store.owned_tier(Tier.PLAN_CACHE))
    n_arch = len(store.owned_tier(Tier.ARCHIVE))
    n_work = len(store.owned_tier(Tier.WORKING))
    total = max(1, n_ep + n_sem + n_plan + n_arch + n_work)

    trusts = [i.trust for i in items] or [1.0]
    risks = [i.risk for i in items] or [0.0]
    mean_trust = sum(trusts) / len(trusts)
    mean_risk = sum(risks) / len(risks)

    q_low = query.lower()
    is_recall = 1.0 if any(cue in q_low for cue in _RECALL_CUES) else 0.0
    q_terms = terms(query)
    overlap = 0.0
    if q_terms and items:
        hits = sum(1 for i in items if terms(i.content) & q_terms)
        overlap = hits / max(1, len(items))

    has_index = any(
        i.metadata.get("kind") == "baham_fact_index"
        for i in store.owned_tier(Tier.SEMANTIC)
    )
    has_plan = store.best_plan_cache_hit(query) is not None

    regime_oh = [
        1.0 if regime is BudgetRegime.STRICT else 0.0,
        1.0 if regime is BudgetRegime.BALANCED else 0.0,
        1.0 if regime is BudgetRegime.GENEROUS else 0.0,
    ]
    step_frac = min(1.0, step / max(1, horizon))
    horizon_left = max(0.0, 1.0 - step_frac)

    feats = [
        min(1.5, fill),
        n_ep / total,
        n_sem / total,
        n_plan / total,
        n_arch / total,
        n_work / total,
        mean_trust,
        mean_risk,
        is_recall,
        overlap,
        1.0 if has_index else 0.0,
        1.0 if has_plan else 0.0,
        step_frac,
        horizon_left,
        min(1.0, budget.max_retrievals_per_step / 5.0),
        min(1.0, budget.cost_weight / 2.0),
        *regime_oh,
        min(1.0, len(items) / 40.0),
    ]
    if len(feats) < STATE_DIM:
        feats.extend([0.0] * (STATE_DIM - len(feats)))
    return feats[:STATE_DIM]
