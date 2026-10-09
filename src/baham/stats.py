"""Paired cluster-bootstrap utilities for architecture comparisons.

Every architecture is evaluated on the same set of task instances, so rows are
grouped into clusters (an instance and all of its regime/repeat rows) and each
bootstrap replicate resamples the *same* cluster indices for every
architecture. That keeps the comparison paired, and resampling whole clusters
respects the correlation between rows of one instance (a row-level bootstrap
would understate the intervals).

Pure Python and seeded, so results are deterministic and dependency-free.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

Row = Mapping[str, Any]


@dataclass(frozen=True)
class Interval:
    mean: float
    low: float
    high: float

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high


def cluster_means(
    rows: Iterable[Row],
    *,
    group_key: Callable[[Row], Hashable],
    cluster_key: Callable[[Row], Hashable],
    metric: Callable[[Row], float],
) -> tuple[list[Hashable], dict[Hashable, list[float]]]:
    """Return the shared cluster order and, per group, the cluster-mean metric.

    Only clusters present for *every* group are kept, so the bootstrap stays
    paired even when one group is missing an instance.
    """
    sums: dict[Hashable, dict[Hashable, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        sums[group_key(row)][cluster_key(row)].append(float(metric(row)))
    groups = list(sums)
    if not groups:
        return [], {}
    shared = set.intersection(*(set(sums[g]) for g in groups))
    order = sorted(shared, key=repr)
    per_group = {g: [sum(sums[g][c]) / len(sums[g][c]) for c in order] for g in groups}
    return order, per_group


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] * (1 - frac) + sorted_values[hi] * frac


def paired_bootstrap(
    per_group: Mapping[Hashable, Sequence[float]],
    *,
    replicates: int = 2000,
    seed: int = 0,
) -> tuple[list[list[int]], dict[Hashable, list[float]]]:
    """Resample shared cluster indices; return the index draws and per-group means."""
    if not per_group:
        return [], {}
    n = len(next(iter(per_group.values())))
    rng = random.Random(seed)
    draws: list[list[int]] = []
    means: dict[Hashable, list[float]] = {g: [] for g in per_group}
    idx_range = range(n)
    for _ in range(replicates):
        draw = rng.choices(idx_range, k=n)
        draws.append(draw)
        for g, values in per_group.items():
            means[g].append(sum(values[i] for i in draw) / n)
    return draws, means


def interval(
    point: float, replicate_means: Sequence[float], level: float = 0.95
) -> Interval:
    s = sorted(replicate_means)
    alpha = (1 - level) / 2
    return Interval(
        mean=point, low=_percentile(s, alpha), high=_percentile(s, 1 - alpha)
    )


def paired_difference(
    a: Sequence[float],
    b: Sequence[float],
    draws: Sequence[Sequence[int]],
    level: float = 0.95,
) -> Interval:
    """Bootstrap CI for mean(a) - mean(b) over the same cluster draws."""
    n = len(a)
    point = (sum(a) - sum(b)) / n
    diffs = [sum(a[i] - b[i] for i in d) / n for d in draws]
    return interval(point, diffs, level)


def pareto_front(points: Mapping[Hashable, tuple[float, float]]) -> set[Hashable]:
    """Non-dominated set when minimizing cost (x) and maximizing quality (y)."""
    front: set[Hashable] = set()
    for name, (cost, quality) in points.items():
        dominated = any(
            other != name
            and oc <= cost
            and oq >= quality
            and (oc < cost or oq > quality)
            for other, (oc, oq) in points.items()
        )
        if not dominated:
            front.add(name)
    return front
