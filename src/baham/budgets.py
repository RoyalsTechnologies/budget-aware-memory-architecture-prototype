from __future__ import annotations

from .models import Budget, BudgetRegime


def get_budget(regime: BudgetRegime | str) -> Budget:
    regime = BudgetRegime(regime)
    if regime is BudgetRegime.STRICT:
        return Budget(75, 2, 6, 0.09, 0.30, 1.30, 1.20, 1.80)
    if regime is BudgetRegime.BALANCED:
        return Budget(130, 3, 12, 0.06, 0.35, 0.95, 1.00, 1.30)
    return Budget(210, 5, 24, 0.035, 0.30, 0.65, 0.75, 0.95)
