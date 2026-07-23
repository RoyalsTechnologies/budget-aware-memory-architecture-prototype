"""Discrete action space for the BA-HAM RL memory controller."""

from __future__ import annotations

from dataclasses import dataclass

ROUTES: tuple[str, ...] = (
    "plan_cache",
    "fact_index",
    "episodic",
    "semantic",
    "archive",
    "mixed",
)
K_VALUES: tuple[int, ...] = (1, 2, 3)
MAINTENANCE: tuple[str, ...] = (
    "noop",
    "update_fact_index",
    "archive_old",
)

N_ROUTES = len(ROUTES)
N_K = len(K_VALUES)
N_MAINT = len(MAINTENANCE)
N_ACTIONS = N_ROUTES * N_K * N_MAINT


@dataclass(frozen=True)
class BahamAction:
    """One multi-discrete memory-control action."""

    route: str
    k: int
    maintenance: str
    index: int

    def as_dict(self) -> dict[str, object]:
        return {
            "route": self.route,
            "k": self.k,
            "maintenance": self.maintenance,
            "index": self.index,
        }


def encode_action(route: str, k: int, maintenance: str) -> BahamAction:
    if route not in ROUTES:
        raise ValueError(f"Unknown route: {route}")
    if k not in K_VALUES:
        raise ValueError(f"Unsupported k: {k}")
    if maintenance not in MAINTENANCE:
        raise ValueError(f"Unknown maintenance: {maintenance}")
    r = ROUTES.index(route)
    ki = K_VALUES.index(k)
    m = MAINTENANCE.index(maintenance)
    index = (r * N_K + ki) * N_MAINT + m
    return BahamAction(route=route, k=k, maintenance=maintenance, index=index)


def decode_action(index: int) -> BahamAction:
    if index < 0 or index >= N_ACTIONS:
        raise ValueError(f"Action index out of range: {index}")
    m = index % N_MAINT
    rest = index // N_MAINT
    ki = rest % N_K
    r = rest // N_K
    return BahamAction(
        route=ROUTES[r],
        k=K_VALUES[ki],
        maintenance=MAINTENANCE[m],
        index=index,
    )


def action_mask(
    *,
    has_plan: bool,
    has_fact_index: bool,
    has_episodic: bool,
    has_semantic: bool,
    has_archive: bool,
    max_retrievals: int,
    cheap_mode: bool = False,
) -> list[bool]:
    """Return a length-``N_ACTIONS`` mask of legal actions.

    ``cheap_mode`` (strict budgets): disallow fat packs so the learned
    controller cannot legally over-retrieve under pressure.
    """
    route_ok = {
        "plan_cache": has_plan,
        "fact_index": has_fact_index,
        "episodic": has_episodic,
        "semantic": has_semantic,
        "archive": has_archive,
        # mixed always allowed: heuristic packer can return [] safely
        "mixed": True,
    }
    mask = [False] * N_ACTIONS
    for idx in range(N_ACTIONS):
        action = decode_action(idx)
        if not route_ok[action.route]:
            continue
        if action.k > max(1, max_retrievals):
            continue
        if cheap_mode:
            # Under strict: index may use k=2 once; everything else k=1.
            max_k = 2 if action.route == "fact_index" else 1
            if action.k > max_k:
                continue
        mask[idx] = True
    # Guarantee at least mixed/k=1/noop is legal.
    if not any(mask):
        fallback = encode_action("mixed", 1, "noop").index
        mask[fallback] = True
    return mask
