"""Registered secondary analyses for the T1–T18 v2 run.

Fixed before data collection (docs/PREREGISTRATION_T1_T18_V2.md §3). Reported
alongside the confirmatory H1/H2 analysis in ``prereg_analysis``; none of these
is confirmatory.

* Relative token saving of BA-HAM against each baseline,
  ``1 - mean(tokens_BA-HAM) / mean(tokens_b)``, with a paired cluster-bootstrap
  interval. "Substantial" means the interval's lower bound exceeds 30%.
* Delta delayed recall (BA-HAM minus b), judged against the 0.10
  non-inferiority margin.
* Window ablation: BA-HAM with ``BAHAM_CONTEXT_WINDOW=false`` against BA-HAM on
  tokens, success and delayed recall, and the ablation's own relative saving
  against each baseline.

Intervals use the same resampling unit (task, seed), replicates, seed and
Bonferroni-adjusted level as the confirmatory family. Listwise exclusion: the
primary comparisons use the instances the confirmatory analysis uses; the
ablation comparisons further drop instances on which the ablation errored.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .prereg_analysis import LABELS, NONINFERIORITY_MARGIN, PAPER_BASELINES, REFERENCE
from .stats import Interval, interval, paired_bootstrap, paired_difference

SUBSTANTIAL_SAVING = 0.30
ABLATION = "baham_no_window"
METRICS = {
    "success": lambda r: float(r["success"]),
    "delayed_recall": lambda r: float(r["delayed_recall_success"]),
    "tokens": lambda r: float(r["token_cost"]),
}


@dataclass
class SavingResult:
    reference: str
    baseline: str
    relative_saving: Interval
    substantial: bool


@dataclass
class RecallResult:
    baseline: str
    d_recall: Interval
    noninferior: bool


@dataclass
class AblationResult:
    instances_used: int
    d_tokens: Interval
    d_success: Interval
    d_recall: Interval


@dataclass
class SecondaryReport:
    instances_used: int
    instances_used_ablation: int
    replicates: int
    seed: int
    level: float
    savings: list[SavingResult] = field(default_factory=list)
    recall: list[RecallResult] = field(default_factory=list)
    ablation: AblationResult | None = None
    ablation_savings: list[SavingResult] = field(default_factory=list)


def _load(path: Path) -> list[dict[str, Any]]:
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def _inst(r: dict[str, Any]) -> tuple[str, int]:
    return (r["task_id"], int(r["seed"]))


def _series(
    rows: list[dict[str, Any]], arch: str, order: list[tuple[str, int]]
) -> dict[str, list[float]]:
    by = {_inst(r): r for r in rows if r["architecture"] == arch}
    return {m: [fn(by[i]) for i in order] for m, fn in METRICS.items()}


def _ratio_saving(
    ref: list[float], other: list[float], draws: list[list[int]], level: float
) -> Interval:
    def saving(idx: list[int]) -> float:
        denom = sum(other[i] for i in idx)
        return 1.0 - sum(ref[i] for i in idx) / denom if denom else 0.0

    point = saving(list(range(len(ref))))
    return interval(point, [saving(d) for d in draws], level)


def analyze_secondary(
    primary: Path,
    ablation: Path | None = None,
    *,
    replicates: int = 2000,
    seed: int = 0,
) -> SecondaryReport:
    rows = _load(primary)
    present = {r["architecture"] for r in rows}
    baselines = [b for b in PAPER_BASELINES if b in present]
    compared = [REFERENCE, *baselines]
    bad = {_inst(r) for r in rows if r.get("error")}
    used = (
        set.intersection(
            *({_inst(r) for r in rows if r["architecture"] == a} for a in compared)
        )
        - bad
    )
    order = sorted(used, key=repr)
    level = 1 - 0.05 / max(1, 2 * len(baselines))
    series = {a: _series(rows, a, order) for a in compared}
    draws, _ = paired_bootstrap(
        {a: series[a]["success"] for a in compared}, replicates=replicates, seed=seed
    )

    report = SecondaryReport(
        instances_used=len(order),
        instances_used_ablation=0,
        replicates=replicates,
        seed=seed,
        level=round(level, 6),
    )
    ref = series[REFERENCE]
    for b in baselines:
        s = _ratio_saving(ref["tokens"], series[b]["tokens"], draws, level)
        report.savings.append(
            SavingResult(REFERENCE, b, s, substantial=s.low > SUBSTANTIAL_SAVING)
        )
        d = paired_difference(
            ref["delayed_recall"], series[b]["delayed_recall"], draws, level
        )
        report.recall.append(
            RecallResult(b, d, noninferior=d.low > -NONINFERIORITY_MARGIN)
        )

    if ablation is not None and (ablation / "summary.json").is_file():
        abl_rows = [
            {**r, "architecture": ABLATION}
            for r in _load(ablation)
            if r["architecture"] == REFERENCE
        ]
        abl_bad = {_inst(r) for r in abl_rows if r.get("error")}
        abl_used = sorted(used & {_inst(r) for r in abl_rows} - abl_bad, key=repr)
        report.instances_used_ablation = len(abl_used)
        if abl_used:
            arch_series = {a: _series(rows, a, abl_used) for a in compared} | {
                ABLATION: _series(abl_rows, ABLATION, abl_used)
            }
            abl_draws, _ = paired_bootstrap(
                {a: s["success"] for a, s in arch_series.items()},
                replicates=replicates,
                seed=seed,
            )
            a_s, r_s = arch_series[ABLATION], arch_series[REFERENCE]
            report.ablation = AblationResult(
                instances_used=len(abl_used),
                d_tokens=paired_difference(
                    a_s["tokens"], r_s["tokens"], abl_draws, level
                ),
                d_success=paired_difference(
                    a_s["success"], r_s["success"], abl_draws, level
                ),
                d_recall=paired_difference(
                    a_s["delayed_recall"], r_s["delayed_recall"], abl_draws, level
                ),
            )
            for b in baselines:
                s = _ratio_saving(
                    a_s["tokens"], arch_series[b]["tokens"], abl_draws, level
                )
                report.ablation_savings.append(
                    SavingResult(ABLATION, b, s, substantial=s.low > SUBSTANTIAL_SAVING)
                )
    return report


def _f(i: Interval, d: int = 3, pct: bool = False) -> str:
    if pct:
        return f"{i.mean:.1%} [{i.low:.1%}, {i.high:.1%}]"
    return f"{i.mean:+.{d}f} [{i.low:+.{d}f}, {i.high:+.{d}f}]"


def render_markdown(r: SecondaryReport) -> str:
    lvl = f"{r.level:.2%}"
    lines = [
        "# T1–T18 v2 secondary analyses (registered, not confirmatory)",
        "",
        f"Instances used: {r.instances_used} (ablation comparisons: "
        f"{r.instances_used_ablation}). Paired cluster bootstrap, {r.replicates} "
        f"replicates, seed {r.seed}, {lvl} intervals.",
        "",
        "## Relative token saving and delayed recall (BA-HAM vs baseline)",
        "",
        "| Baseline | Relative saving | Substantial (>30%) | Δ delayed recall | "
        "Recall non-inferior (−0.10) |",
        "|---|---|---|---|---|",
    ]
    for s, rc in zip(r.savings, r.recall, strict=True):
        lines.append(
            f"| {LABELS.get(s.baseline, s.baseline)} | {_f(s.relative_saving, pct=True)} "
            f"| {'yes' if s.substantial else 'no'} | {_f(rc.d_recall)} | "
            f"{'yes' if rc.noninferior else 'no'} |"
        )
    if r.ablation is not None:
        a = r.ablation
        lines += [
            "",
            "## Window ablation (BA-HAM full transcript minus BA-HAM)",
            "",
            f"Δ tokens {_f(a.d_tokens, 0)}; Δ success {_f(a.d_success)}; "
            f"Δ delayed recall {_f(a.d_recall)}.",
            "",
            "| Baseline | Relative saving of the ablation | Substantial (>30%) |",
            "|---|---|---|",
        ]
        for s in r.ablation_savings:
            lines.append(
                f"| {LABELS.get(s.baseline, s.baseline)} | "
                f"{_f(s.relative_saving, pct=True)} | {'yes' if s.substantial else 'no'} |"
            )
    return "\n".join(lines) + "\n"


def write_report(r: SecondaryReport, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "secondary.json").write_text(
        json.dumps(asdict(r), indent=2), encoding="utf-8"
    )
    (out / "secondary.md").write_text(render_markdown(r), encoding="utf-8")
