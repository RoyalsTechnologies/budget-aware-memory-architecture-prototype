"""Pre-registered analysis for the live T1_T18 comparison.

This module fixes the analysis *before* data is collected (see
docs/PREREGISTRATION_T1_T18.md). It consumes one or more ``forex-eval`` output
directories ("arms", e.g. harness steering on and off) and reports:

* per-architecture means with 95% paired cluster-bootstrap intervals;
* confirmatory contrasts of BA-HAM against each baseline:
  - H1 cost: BA-HAM uses fewer tokens (Delta-tokens interval entirely < 0);
  - H2 quality non-inferiority: BA-HAM success is not worse than the baseline
    by more than the pre-specified margin (Delta-success lower bound > -margin);
  both judged on Bonferroni-adjusted intervals across the confirmatory family
  (baselines x {tokens, success});
* H3 steering robustness: difference-in-differences of each contrast between
  arms; the claim survives if no Delta-tokens or Delta-success contrast changes
  sign across arms with an interval excluding 0.

Resampling unit: the task instance (task_id, seed), resampled identically for
every architecture and arm. Exclusion: an instance is dropped from *all*
comparisons if any architecture in any arm errored on it (listwise), so an
infrastructure failure cannot favour whichever architecture hit a healthy
endpoint. Dropped instances are counted and reported.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .stats import (
    Interval,
    cluster_means,
    interval,
    paired_bootstrap,
    paired_difference,
)

REFERENCE = "baham"
BASELINES = ("fixed_rag", "hiagent", "agentic_plan_caching")
# Paper-faithful baselines (docs/BASELINES_PAPER_FAITHFUL_SPEC.md); used when
# present in the run, otherwise the legacy set above.
PAPER_BASELINES = ("budgeted_retrieval", "hiagent_paper", "apc_paper")
NONINFERIORITY_MARGIN = 0.10
LABELS = {
    "baham": "BA-HAM",
    "fixed_rag": "Budgeted Retrieval",
    "hiagent": "HiAgent",
    "agentic_plan_caching": "APC",
    "budgeted_retrieval": "Budgeted Retrieval",
    "hiagent_paper": "HiAgent",
    "apc_paper": "APC",
}
METRICS = {
    "success": lambda r: float(r["success"]),
    "delayed_recall": lambda r: float(r["delayed_recall_success"]),
    "tokens": lambda r: float(r["token_cost"]),
    "tokens_per_step": lambda r: float(r.get("mean_tokens_per_step") or 0.0),
}


@dataclass
class ArmArch:
    arm: str
    architecture: str
    success: Interval
    delayed_recall: Interval
    tokens: Interval
    tokens_per_step: Interval
    errors: int


@dataclass
class ContrastResult:
    arm: str
    baseline: str
    d_tokens: Interval
    d_tokens_adj: Interval
    d_success: Interval
    d_success_adj: Interval
    h1_cost_supported: bool
    h2_noninferior: bool


@dataclass
class SteeringDiD:
    baseline: str
    did_tokens: Interval
    did_success: Interval
    sign_flip_tokens: bool
    sign_flip_success: bool


@dataclass
class PreregReport:
    arms: list[str]
    instances_total: int
    instances_used: int
    instances_excluded: int
    replicates: int
    seed: int
    margin: float
    adjusted_level: float
    per_arch: list[ArmArch] = field(default_factory=list)
    contrasts: list[ContrastResult] = field(default_factory=list)
    steering: list[SteeringDiD] = field(default_factory=list)


def _load(arm_dir: Path) -> list[dict[str, Any]]:
    return json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))


def analyze(
    arms: Mapping[str, Path],
    *,
    replicates: int = 2000,
    seed: int = 0,
    margin: float = NONINFERIORITY_MARGIN,
) -> PreregReport:
    arm_rows = {name: _load(path) for name, path in arms.items()}
    archs_present = {r["architecture"] for rows in arm_rows.values() for r in rows}
    candidates = (
        PAPER_BASELINES
        if any(b in archs_present for b in PAPER_BASELINES)
        else BASELINES
    )
    compared = [a for a in (REFERENCE, *candidates) if a in archs_present]
    baselines = [b for b in candidates if b in compared]

    def inst(r):
        return (r["task_id"], int(r["seed"]))

    all_instances = {inst(r) for rows in arm_rows.values() for r in rows}
    bad = {inst(r) for rows in arm_rows.values() for r in rows if r.get("error")}
    # an instance must also be present for every compared architecture in every arm
    complete = set(all_instances)
    for rows in arm_rows.values():
        for a in compared:
            complete &= {inst(r) for r in rows if r["architecture"] == a}
    used = complete - bad

    tagged: list[dict[str, Any]] = []
    for arm, rows in arm_rows.items():
        for r in rows:
            if inst(r) in used and r["architecture"] in compared:
                tagged.append({**r, "_arm": arm})

    def group(r):
        return (r["_arm"], r["architecture"])

    per_metric = {
        m: cluster_means(tagged, group_key=group, cluster_key=inst, metric=fn)[1]
        for m, fn in METRICS.items()
    }
    draws, _ = paired_bootstrap(per_metric["success"], replicates=replicates, seed=seed)
    boot = {
        m: paired_bootstrap(values, replicates=replicates, seed=seed)[1]
        for m, values in per_metric.items()
    }

    family = max(1, 2 * len(baselines))
    adj_level = 1 - 0.05 / family
    report = PreregReport(
        arms=list(arms),
        instances_total=len(all_instances),
        instances_used=len(used),
        instances_excluded=len(all_instances - used),
        replicates=replicates,
        seed=seed,
        margin=margin,
        adjusted_level=round(adj_level, 6),
    )

    def mean(v):
        return sum(v) / len(v) if v else 0.0

    for arm, rows in arm_rows.items():
        for a in compared:
            key = (arm, a)
            if key not in per_metric["success"]:
                continue
            report.per_arch.append(
                ArmArch(
                    arm=arm,
                    architecture=a,
                    success=interval(
                        mean(per_metric["success"][key]), boot["success"][key]
                    ),
                    delayed_recall=interval(
                        mean(per_metric["delayed_recall"][key]),
                        boot["delayed_recall"][key],
                    ),
                    tokens=interval(
                        mean(per_metric["tokens"][key]), boot["tokens"][key]
                    ),
                    tokens_per_step=interval(
                        mean(per_metric["tokens_per_step"][key]),
                        boot["tokens_per_step"][key],
                    ),
                    errors=sum(
                        1 for r in rows if r["architecture"] == a and r.get("error")
                    ),
                )
            )

    for arm in arms:
        ref = (arm, REFERENCE)
        if ref not in per_metric["success"]:
            continue
        for b in baselines:
            other = (arm, b)
            if other not in per_metric["success"]:
                continue
            dt = paired_difference(
                per_metric["tokens"][ref], per_metric["tokens"][other], draws
            )
            dt_adj = paired_difference(
                per_metric["tokens"][ref], per_metric["tokens"][other], draws, adj_level
            )
            ds = paired_difference(
                per_metric["success"][ref], per_metric["success"][other], draws
            )
            ds_adj = paired_difference(
                per_metric["success"][ref],
                per_metric["success"][other],
                draws,
                adj_level,
            )
            report.contrasts.append(
                ContrastResult(
                    arm=arm,
                    baseline=b,
                    d_tokens=dt,
                    d_tokens_adj=dt_adj,
                    d_success=ds,
                    d_success_adj=ds_adj,
                    h1_cost_supported=dt_adj.high < 0,
                    h2_noninferior=ds_adj.low > -margin,
                )
            )

    if len(arms) == 2:
        on, off = list(arms)
        for b in baselines:
            keys = [(on, REFERENCE), (on, b), (off, REFERENCE), (off, b)]
            if not all(k in per_metric["success"] for k in keys):
                continue
            did = {}
            for m in ("tokens", "success"):
                series = [
                    (x1 - y1) - (x2 - y2)
                    for x1, y1, x2, y2 in zip(
                        *(per_metric[m][k] for k in keys), strict=True
                    )
                ]
                zeros = [0.0] * len(series)
                did[m] = paired_difference(series, zeros, draws)
            on_t = next(c for c in report.contrasts if c.arm == on and c.baseline == b)
            off_t = next(
                c for c in report.contrasts if c.arm == off and c.baseline == b
            )

            def flipped(x: Interval, y: Interval) -> bool:
                # signs disagree and both intervals exclude 0
                return (x.high < 0 < y.low) or (y.high < 0 < x.low)

            report.steering.append(
                SteeringDiD(
                    baseline=b,
                    did_tokens=did["tokens"],
                    did_success=did["success"],
                    sign_flip_tokens=flipped(on_t.d_tokens, off_t.d_tokens),
                    sign_flip_success=flipped(on_t.d_success, off_t.d_success),
                )
            )
    return report


def _f(i: Interval, d: int = 3) -> str:
    return f"{i.mean:+.{d}f} [{i.low:+.{d}f}, {i.high:+.{d}f}]"


def render_markdown(r: PreregReport) -> str:
    lines = [
        "# Pre-registered T1_T18 analysis",
        "",
        f"Arms: {', '.join(r.arms)}. Instances (task, seed): {r.instances_total} total, "
        f"{r.instances_used} used, {r.instances_excluded} excluded (listwise: any error or "
        f"missing cell). Paired cluster bootstrap, {r.replicates} replicates, seed {r.seed}. "
        f"Non-inferiority margin {r.margin:.2f}; confirmatory intervals Bonferroni-adjusted "
        f"to {100 * r.adjusted_level:.2f}%.",
        "",
        "## Per-architecture means (95% intervals)",
        "",
        "| Arm | Architecture | Success | Delayed recall | Tokens | Tokens/step | Errors |",
        "|---|---|---|---|---|---|---:|",
    ]
    for p in r.per_arch:
        lines.append(
            f"| {p.arm} | {LABELS.get(p.architecture, p.architecture)} | {_f(p.success)} | "
            f"{_f(p.delayed_recall)} | {_f(p.tokens, 0)} | {_f(p.tokens_per_step, 0)} | {p.errors} |"
        )
    lines += [
        "",
        "## Confirmatory contrasts: BA-HAM minus baseline",
        "",
        "| Arm | Baseline | Δ tokens (adj) | Δ success (adj) | H1 cheaper | H2 non-inferior |",
        "|---|---|---|---|:-:|:-:|",
    ]
    for c in r.contrasts:
        lines.append(
            f"| {c.arm} | {LABELS.get(c.baseline, c.baseline)} | {_f(c.d_tokens_adj, 0)} | "
            f"{_f(c.d_success_adj)} | {'yes' if c.h1_cost_supported else 'no'} | "
            f"{'yes' if c.h2_noninferior else 'no'} |"
        )
    if r.steering:
        lines += [
            "",
            "## H3 steering robustness (difference-in-differences, arm1 − arm2)",
            "",
            "| Baseline | DiD Δ tokens | DiD Δ success | Sign flip (tokens) | Sign flip (success) |",
            "|---|---|---|:-:|:-:|",
        ]
        for s in r.steering:
            lines.append(
                f"| {LABELS.get(s.baseline, s.baseline)} | {_f(s.did_tokens, 0)} | "
                f"{_f(s.did_success)} | {'YES' if s.sign_flip_tokens else 'no'} | "
                f"{'YES' if s.sign_flip_success else 'no'} |"
            )
    lines += [
        "",
        "## Verdict rules (fixed in advance)",
        "",
        "- H1 holds for a baseline when the adjusted Δ-tokens interval lies entirely below 0.",
        f"- H2 holds when the adjusted Δ-success lower bound exceeds −{r.margin:.2f}.",
        "- The headline claim (cheaper at non-inferior quality) is supported only for "
        "baselines where both H1 and H2 hold in every arm.",
        "- H3 fails (rankings depend on harness steering) if any contrast flips sign "
        "across arms with both intervals excluding 0.",
        "",
    ]
    return "\n".join(lines)


def write_report(report: PreregReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js, md = out_dir / "prereg_analysis.json", out_dir / "report.md"
    js.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    md.write_text(render_markdown(report), encoding="utf-8")
    return js, md
