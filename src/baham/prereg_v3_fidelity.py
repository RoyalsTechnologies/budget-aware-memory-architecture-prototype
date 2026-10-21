"""Registered analysis for the T1–T18 v3 fidelity run.

Fixed before data collection (docs/PREREGISTRATION_T1_T18_V3_FIDELITY.md). One
execution runs BA-HAM (A0), BA-HAM window-only (A1), the paper-faithful
baselines (F1–F3) and the legacy reimplementations (L1–L3) under identical
conditions, so each contrast changes one factor.

Confirmatory family (8 tests, Bonferroni-adjusted level 1 - 0.05/8):

* D1(k): relative token saving of A0 against Lk minus that against Fk; the
  interval excludes 0 -> fidelity changes the cost conclusion for baseline k.
* D2(k): Δsuccess(A0 - Lk) minus Δsuccess(A0 - Fk); the interval excludes 0 ->
  fidelity changes the success conclusion for baseline k.
* W1: Δ delayed recall(A0 - A1) lies entirely above 0.
* W2: Δ success(A0 - A1) has a lower bound above -0.10.

Secondary: the v2 hypotheses H1/H2 against Lk and against Fk, Δ tokens(A0 -
A1), and a drift check of A0, F1–F3 against the registered v2 run.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .stats import Interval, interval, paired_bootstrap, paired_difference

REFERENCE = "baham"
WINDOW_ONLY = "baham_window_only"
PAIRS = (
    ("budgeted_retrieval", "fixed_rag"),
    ("hiagent_paper", "hiagent"),
    ("apc_paper", "agentic_plan_caching"),
)
LABELS = {
    "baham": "BA-HAM",
    WINDOW_ONLY: "BA-HAM window-only",
    "budgeted_retrieval": "Budgeted Retrieval (faithful)",
    "hiagent_paper": "HiAgent (faithful)",
    "apc_paper": "APC (faithful)",
    "fixed_rag": "Budgeted Retrieval (legacy)",
    "hiagent": "HiAgent (legacy)",
    "agentic_plan_caching": "APC (legacy)",
}
MARGIN = 0.10
FAMILY = 8
STAGES = {
    "window": [REFERENCE, WINDOW_ONLY],
    "fidelity": [REFERENCE] + [a for pair in PAIRS for a in pair],
    "all": [REFERENCE, WINDOW_ONLY] + [a for pair in PAIRS for a in pair],
}
METRICS = {
    "success": lambda r: float(r["success"]),
    "delayed_recall": lambda r: float(r["delayed_recall_success"]),
    "tokens": lambda r: float(r["token_cost"]),
}


@dataclass
class FidelityContrast:
    baseline: str
    saving_vs_legacy: Interval
    saving_vs_faithful: Interval
    d1_saving_difference: Interval
    d1_holds: bool
    d_success_vs_legacy: Interval
    d_success_vs_faithful: Interval
    d2_difference: Interval
    d2_holds: bool
    h1_vs_legacy: bool
    h2_vs_legacy: bool
    h1_vs_faithful: bool
    h2_vs_faithful: bool


@dataclass
class V3Report:
    instances_total: int
    instances_used: int
    replicates: int
    seed: int
    level: float
    means: dict[str, dict[str, Interval]] = field(default_factory=dict)
    fidelity: list[FidelityContrast] = field(default_factory=list)
    w1_d_recall: Interval | None = None
    w1_holds: bool = False
    w2_d_success: Interval | None = None
    w2_holds: bool = False
    d_tokens_window: Interval | None = None
    drift: dict[str, dict[str, Interval]] = field(default_factory=dict)


def _inst(r: dict[str, Any]) -> tuple[str, int]:
    return (r["task_id"], int(r["seed"]))


def _ratio(ref: list[float], other: list[float], idx: list[int]) -> float:
    denom = sum(other[i] for i in idx)
    return 1.0 - sum(ref[i] for i in idx) / denom if denom else 0.0


def analyze(
    rows: list[dict[str, Any]],
    *,
    v2_rows: list[dict[str, Any]] | None = None,
    stage: str = "all",
    replicates: int = 2000,
    seed: int = 0,
) -> V3Report:
    """Analyse one registered stage: ``window`` (W1, W2), ``fidelity`` (D1, D2)
    or ``all``. Intervals use the 8-test family level in every stage."""
    if stage not in STAGES:
        raise ValueError(f"stage must be one of {sorted(STAGES)}, not {stage!r}")
    arms = STAGES[stage]
    present = {r["architecture"] for r in rows}
    missing = [a for a in arms if a not in present]
    if missing:
        raise ValueError(f"v3 {stage} analysis needs arms {missing}")
    rows = [r for r in rows if r["architecture"] in arms]
    all_inst = {_inst(r) for r in rows}
    bad = {_inst(r) for r in rows if r.get("error")}
    complete = set.intersection(
        *({_inst(r) for r in rows if r["architecture"] == a} for a in arms)
    )
    order = sorted(complete - bad, key=repr)
    by = {a: {_inst(r): r for r in rows if r["architecture"] == a} for a in arms}
    series = {
        a: {m: [fn(by[a][i]) for i in order] for m, fn in METRICS.items()} for a in arms
    }
    draws, _ = paired_bootstrap(
        {a: series[a]["success"] for a in arms}, replicates=replicates, seed=seed
    )
    level = 1 - 0.05 / FAMILY
    rep = V3Report(
        instances_total=len(all_inst),
        instances_used=len(order),
        replicates=replicates,
        seed=seed,
        level=round(level, 6),
    )
    n = len(order)
    full = list(range(n))
    for a in arms:
        rep.means[a] = {
            m: interval(
                sum(v) / n if n else 0.0,
                [sum(v[i] for i in d) / n for d in draws],
                0.95,
            )
            for m, v in series[a].items()
        }
    ref = series[REFERENCE]
    for faithful, legacy in PAIRS if stage in ("fidelity", "all") else ():
        tok_l, tok_f = series[legacy]["tokens"], series[faithful]["tokens"]
        s_l = interval(
            _ratio(ref["tokens"], tok_l, full),
            [_ratio(ref["tokens"], tok_l, d) for d in draws],
            level,
        )
        s_f = interval(
            _ratio(ref["tokens"], tok_f, full),
            [_ratio(ref["tokens"], tok_f, d) for d in draws],
            level,
        )
        d1 = interval(
            s_l.mean - s_f.mean,
            [
                _ratio(ref["tokens"], tok_l, d) - _ratio(ref["tokens"], tok_f, d)
                for d in draws
            ],
            level,
        )
        ds_l = paired_difference(
            ref["success"], series[legacy]["success"], draws, level
        )
        ds_f = paired_difference(
            ref["success"], series[faithful]["success"], draws, level
        )
        # Δ(A0 - L) - Δ(A0 - F) = S(F) - S(L): A0 cancels exactly.
        d2 = paired_difference(
            series[faithful]["success"], series[legacy]["success"], draws, level
        )
        dt_l = paired_difference(ref["tokens"], tok_l, draws, level)
        dt_f = paired_difference(ref["tokens"], tok_f, draws, level)
        rep.fidelity.append(
            FidelityContrast(
                baseline=faithful,
                saving_vs_legacy=s_l,
                saving_vs_faithful=s_f,
                d1_saving_difference=d1,
                d1_holds=not d1.contains(0.0),
                d_success_vs_legacy=ds_l,
                d_success_vs_faithful=ds_f,
                d2_difference=d2,
                d2_holds=not d2.contains(0.0),
                h1_vs_legacy=dt_l.high < 0,
                h2_vs_legacy=ds_l.low > -MARGIN,
                h1_vs_faithful=dt_f.high < 0,
                h2_vs_faithful=ds_f.low > -MARGIN,
            )
        )
    if stage in ("window", "all"):
        win = series[WINDOW_ONLY]
        rep.w1_d_recall = paired_difference(
            ref["delayed_recall"], win["delayed_recall"], draws, level
        )
        rep.w1_holds = rep.w1_d_recall.low > 0
        rep.w2_d_success = paired_difference(
            ref["success"], win["success"], draws, level
        )
        rep.w2_holds = rep.w2_d_success.low > -MARGIN
        rep.d_tokens_window = paired_difference(
            ref["tokens"], win["tokens"], draws, 0.95
        )
    if v2_rows:
        rep.drift = _drift(series, order, v2_rows, draws)
    return rep


def _drift(series, order, v2_rows, draws) -> dict[str, dict[str, Interval]]:
    """v3 minus v2 per arm present in both runs, on the shared instances."""
    out: dict[str, dict[str, Interval]] = {}
    v2 = {(r["architecture"], _inst(r)): r for r in v2_rows if not r.get("error")}
    for arch in (REFERENCE, "budgeted_retrieval", "hiagent_paper", "apc_paper"):
        if arch not in series or not all((arch, i) in v2 for i in order):
            continue
        out[arch] = {
            m: paired_difference(
                series[arch][m], [fn(v2[(arch, i)]) for i in order], draws, 0.95
            )
            for m, fn in METRICS.items()
        }
    return out


def _f(i: Interval | None, d: int = 3, pct: bool = False) -> str:
    if i is None:
        return "n/a"
    if pct:
        return f"{i.mean:.1%} [{i.low:.1%}, {i.high:.1%}]"
    return f"{i.mean:+.{d}f} [{i.low:+.{d}f}, {i.high:+.{d}f}]"


def render_markdown(r: V3Report) -> str:
    yn = {True: "yes", False: "no"}
    lines = [
        "# T1–T18 v3: baseline fidelity and window-only control",
        "",
        f"Instances: {r.instances_total} total, {r.instances_used} used. Paired cluster "
        f"bootstrap, {r.replicates} replicates, seed {r.seed}; confirmatory intervals "
        f"at {r.level:.3%} (8 tests).",
        "",
        "## Means (95% intervals)",
        "",
        "| Arm | Success | Delayed recall | Tokens |",
        "|---|---|---|---|",
    ]
    for a, m in r.means.items():
        lines.append(
            f"| {LABELS.get(a, a)} | {_f(m['success'])} | {_f(m['delayed_recall'])} "
            f"| {_f(m['tokens'], 0)} |"
        )
    if r.fidelity:
        lines += _fidelity_lines(r, yn)
    if r.w1_d_recall is not None:
        lines += _window_lines(r)
    if r.drift:
        lines += ["", "## Drift check (v3 − v2, 95%)", ""]
        for a, m in r.drift.items():
            lines.append(
                f"- {LABELS.get(a, a)}: success {_f(m['success'])}, "
                f"tokens {_f(m['tokens'], 0)}"
            )
    return "\n".join(lines) + "\n"


def _fidelity_lines(r: V3Report, yn: dict[bool, str]) -> list[str]:
    lines = [
        "",
        "## Fidelity contrasts (D1 cost, D2 success)",
        "",
        "| Baseline | Saving vs legacy | Saving vs faithful | D1 difference | D1 | "
        "Δ success vs legacy | Δ success vs faithful | D2 difference | D2 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in r.fidelity:
        lines.append(
            f"| {LABELS[c.baseline].split(' (')[0]} | {_f(c.saving_vs_legacy, pct=True)} "
            f"| {_f(c.saving_vs_faithful, pct=True)} | {_f(c.d1_saving_difference, pct=True)} "
            f"| {yn[c.d1_holds]} | {_f(c.d_success_vs_legacy)} | {_f(c.d_success_vs_faithful)} "
            f"| {_f(c.d2_difference)} | {yn[c.d2_holds]} |"
        )
    lines += [
        "",
        "Secondary: v2 verdicts recomputed (H1 cheaper / H2 non-inferior):",
        "",
        "| Baseline | vs legacy | vs faithful |",
        "|---|---|---|",
    ]
    for c in r.fidelity:
        lines.append(
            f"| {LABELS[c.baseline].split(' (')[0]} | H1 {yn[c.h1_vs_legacy]}, "
            f"H2 {yn[c.h2_vs_legacy]} | H1 {yn[c.h1_vs_faithful]}, H2 {yn[c.h2_vs_faithful]} |"
        )
    return lines


def _window_lines(r: V3Report) -> list[str]:
    return [
        "",
        "## Window-only control (W1, W2)",
        "",
        f"- W1 Δ delayed recall (BA-HAM − window-only): {_f(r.w1_d_recall)} → "
        f"{'holds' if r.w1_holds else 'does not hold'}",
        f"- W2 Δ success (BA-HAM − window-only): {_f(r.w2_d_success)} → "
        f"{'holds' if r.w2_holds else 'does not hold'}",
        f"- Δ tokens (BA-HAM − window-only, 95%): {_f(r.d_tokens_window, 0)}",
    ]


def write_report(r: V3Report, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "v3_fidelity.json").write_text(
        json.dumps(asdict(r), indent=2), encoding="utf-8"
    )
    (out / "v3_fidelity.md").write_text(render_markdown(r), encoding="utf-8")
