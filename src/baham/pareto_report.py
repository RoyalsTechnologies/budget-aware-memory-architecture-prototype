"""Quality--cost Pareto analysis of the store matrix with paired bootstrap CIs.

A single scalar such as cost-normalized success hides the trade-off the thesis
claims. This report instead shows each architecture as a point (mean tokens,
mean quality) with 95% paired cluster-bootstrap intervals on both axes, the
point-estimate Pareto front, and P(frontier): the fraction of bootstrap
replicates in which the architecture is non-dominated. Pairwise contrasts for
the headline architecture give inferential deltas with intervals.

Input: ``rows.csv`` written by ``baham store-matrix``.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .stats import (
    Interval,
    cluster_means,
    interval,
    paired_bootstrap,
    paired_difference,
    pareto_front,
)

DEFAULT_MATRIX_DIR = Path("outputs/publication_hybrid_external_ablations_seed10")
HEADLINE = "baham_hybrid"
CONTRASTS = (
    "full_context",
    "summary_only",
    "fixed_rag",
    "hybrid_rag",
    "baham_no_controller",
    "baham_no_semantic",
)
LABELS = {
    "baham_hybrid": "BA-HAM (hybrid)",
    "baham": "BA-HAM",
    "baham_no_plan_cache": "BA-HAM -plan cache",
    "baham_no_archive": "BA-HAM -archive",
    "baham_no_semantic": "BA-HAM -semantic",
    "baham_no_controller": "BA-HAM -controller",
    "summary_only": "Summary-only",
    "fixed_rag": "Budgeted Retrieval",
    "hybrid_rag": "Hybrid RAG",
    "full_context": "Full context",
    "no_memory": "No memory",
}


@dataclass
class ArchPoint:
    architecture: str
    clusters: int
    tokens: Interval
    success: Interval
    delayed_recall: Interval
    p_frontier_success: float
    p_frontier_recall: float
    on_front_success: bool
    on_front_recall: bool


@dataclass
class Contrast:
    headline: str
    comparator: str
    d_tokens: Interval
    d_success: Interval
    d_delayed_recall: Interval


@dataclass
class ParetoReport:
    source: str
    replicates: int
    seed: int
    clusters: int
    points: list[ArchPoint] = field(default_factory=list)
    contrasts: list[Contrast] = field(default_factory=list)


def _load_rows(matrix_dir: Path) -> list[dict[str, str]]:
    with (matrix_dir / "rows.csv").open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def build_pareto(
    matrix_dir: Path = DEFAULT_MATRIX_DIR,
    *,
    replicates: int = 2000,
    seed: int = 0,
) -> ParetoReport:
    rows = _load_rows(matrix_dir)

    def by_arch(r):
        return r["architecture"]

    def by_inst(r):
        return (r["task_id"], r["seed"])

    order, tok = cluster_means(
        rows,
        group_key=by_arch,
        cluster_key=by_inst,
        metric=lambda r: float(r["token_cost"]),
    )
    _, suc = cluster_means(
        rows,
        group_key=by_arch,
        cluster_key=by_inst,
        metric=lambda r: float(r["success"]),
    )
    _, rec = cluster_means(
        rows,
        group_key=by_arch,
        cluster_key=by_inst,
        metric=lambda r: float(r["delayed_recall"]),
    )

    # Same seed and same cluster count -> identical index draws across metrics.
    draws, tok_b = paired_bootstrap(tok, replicates=replicates, seed=seed)
    _, suc_b = paired_bootstrap(suc, replicates=replicates, seed=seed)
    _, rec_b = paired_bootstrap(rec, replicates=replicates, seed=seed)

    n = len(order)
    archs = sorted(tok, key=lambda a: sum(tok[a]) / n)

    def mean(v):
        return sum(v) / n

    front_s = pareto_front({a: (mean(tok[a]), mean(suc[a])) for a in archs})
    front_r = pareto_front({a: (mean(tok[a]), mean(rec[a])) for a in archs})

    hits_s = dict.fromkeys(archs, 0)
    hits_r = dict.fromkeys(archs, 0)
    for k in range(replicates):
        for a in pareto_front({x: (tok_b[x][k], suc_b[x][k]) for x in archs}):
            hits_s[a] += 1
        for a in pareto_front({x: (tok_b[x][k], rec_b[x][k]) for x in archs}):
            hits_r[a] += 1

    report = ParetoReport(
        source=str(matrix_dir / "rows.csv"),
        replicates=replicates,
        seed=seed,
        clusters=n,
    )
    for a in archs:
        report.points.append(
            ArchPoint(
                architecture=str(a),
                clusters=n,
                tokens=interval(mean(tok[a]), tok_b[a]),
                success=interval(mean(suc[a]), suc_b[a]),
                delayed_recall=interval(mean(rec[a]), rec_b[a]),
                p_frontier_success=round(hits_s[a] / replicates, 4),
                p_frontier_recall=round(hits_r[a] / replicates, 4),
                on_front_success=a in front_s,
                on_front_recall=a in front_r,
            )
        )
    if HEADLINE in tok:
        for c in CONTRASTS:
            if c not in tok:
                continue
            report.contrasts.append(
                Contrast(
                    headline=HEADLINE,
                    comparator=c,
                    d_tokens=paired_difference(tok[HEADLINE], tok[c], draws),
                    d_success=paired_difference(suc[HEADLINE], suc[c], draws),
                    d_delayed_recall=paired_difference(rec[HEADLINE], rec[c], draws),
                )
            )
    return report


def _fmt(i: Interval, digits: int = 4) -> str:
    return f"{i.mean:.{digits}f} [{i.low:.{digits}f}, {i.high:.{digits}f}]"


def render_markdown(report: ParetoReport) -> str:
    lines = [
        "# Quality--cost Pareto analysis (store matrix)",
        "",
        f"Source: `{report.source}`. Paired cluster bootstrap over "
        f"{report.clusters} task instances (task, seed), {report.replicates} replicates, "
        f"seed {report.seed}. Intervals are 95% percentile intervals.",
        "",
        "## Architectures",
        "",
        "| Architecture | Tokens | Success | Delayed recall | Front (succ) | P(front, succ) | Front (recall) | P(front, recall) |",
        "|---|---|---|---|:-:|---:|:-:|---:|",
    ]
    for p in report.points:
        lines.append(
            f"| {LABELS.get(p.architecture, p.architecture)} | {_fmt(p.tokens, 1)} | "
            f"{_fmt(p.success)} | {_fmt(p.delayed_recall)} | "
            f"{'yes' if p.on_front_success else ''} | {p.p_frontier_success:.3f} | "
            f"{'yes' if p.on_front_recall else ''} | {p.p_frontier_recall:.3f} |"
        )
    if report.contrasts:
        head = LABELS.get(report.contrasts[0].headline, report.contrasts[0].headline)
        lines += [
            "",
            f"## Paired contrasts: {head} minus comparator",
            "",
            "Negative token deltas mean the headline is cheaper. An interval that "
            "excludes 0 is a difference the bootstrap supports at 95%.",
            "",
            "| Comparator | Δ tokens | Δ success | Δ delayed recall |",
            "|---|---|---|---|",
        ]
        for c in report.contrasts:
            lines.append(
                f"| {LABELS.get(c.comparator, c.comparator)} | {_fmt(c.d_tokens, 1)} | "
                f"{_fmt(c.d_success)} | {_fmt(c.d_delayed_recall)} |"
            )
    lines += [
        "",
        "## How to read this",
        "",
        "- An architecture on the front is not beaten on both cost and quality by any other.",
        "- P(front) near 1 means that status is robust to resampling; near 0.5 means it is fragile.",
        "- Several BA-HAM variants can coincide (identical points); ties are all non-dominated.",
        "- No memory sits on the front only as the degenerate zero-cost, zero-quality corner.",
        "- This is the deterministic store simulator: intervals reflect task-instance "
        "variation, not model sampling noise.",
        "",
    ]
    return "\n".join(lines)


def render_svg(report: ParetoReport, quality: str = "success") -> str:
    """A dependency-free scatter with CI whiskers and the front polyline."""
    w, h, ml, mr, mt, mb = 760, 480, 70, 170, 30, 55
    pw, ph = w - ml - mr, h - mt - mb
    max_tok = max(p.tokens.high for p in report.points) * 1.05 or 1.0

    def x(v: float) -> float:
        return ml + pw * (v / max_tok)

    def y(v: float) -> float:
        return mt + ph * (1 - v / 1.05)

    def q(p: ArchPoint) -> Interval:
        return p.success if quality == "success" else p.delayed_recall

    on_front = [
        p
        for p in report.points
        if (p.on_front_success if quality == "success" else p.on_front_recall)
    ]
    on_front.sort(key=lambda p: p.tokens.mean)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="Helvetica,Arial,sans-serif" font-size="11">',
        f'<rect width="{w}" height="{h}" fill="#ffffff"/>',
        f'<line x1="{ml}" y1="{mt + ph}" x2="{ml + pw}" y2="{mt + ph}" stroke="#333"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt + ph}" stroke="#333"/>',
        f'<text x="{ml + pw / 2}" y="{h - 15}" text-anchor="middle">Mean tokens per episode (lower is better)</text>',
        f'<text x="18" y="{mt + ph / 2}" text-anchor="middle" transform="rotate(-90 18 {mt + ph / 2})">'
        f"Mean {'success' if quality == 'success' else 'delayed recall'} (higher is better)</text>",
    ]
    for t in range(0, 6):
        v = max_tok * t / 5
        parts.append(
            f'<text x="{x(v):.1f}" y="{mt + ph + 16}" text-anchor="middle" fill="#555">{v:.0f}</text>'
        )
        qv = t / 5
        parts.append(
            f'<text x="{ml - 8}" y="{y(qv) + 4:.1f}" text-anchor="end" fill="#555">{qv:.1f}</text>'
        )
        parts.append(
            f'<line x1="{ml}" y1="{y(qv):.1f}" x2="{ml + pw}" y2="{y(qv):.1f}" stroke="#eee"/>'
        )
    if len(on_front) > 1:
        pts = " ".join(f"{x(p.tokens.mean):.1f},{y(q(p).mean):.1f}" for p in on_front)
        parts.append(
            f'<polyline points="{pts}" fill="none" stroke="#2a7" stroke-width="2" stroke-dasharray="5,3"/>'
        )
    for p in report.points:
        cx, cy = x(p.tokens.mean), y(q(p).mean)
        front = p in on_front
        color = "#2a7" if front else "#c44" if "baham" not in p.architecture else "#36c"
        parts.append(
            f'<line x1="{x(p.tokens.low):.1f}" y1="{cy:.1f}" x2="{x(p.tokens.high):.1f}" y2="{cy:.1f}" stroke="{color}" opacity="0.6"/>'
        )
        parts.append(
            f'<line x1="{cx:.1f}" y1="{y(q(p).low):.1f}" x2="{cx:.1f}" y2="{y(q(p).high):.1f}" stroke="{color}" opacity="0.6"/>'
        )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{5 if front else 4}" fill="{color}"/>'
        )
    # legend on the right, one row per architecture (avoids label collisions)
    lx = ml + pw + 14
    for i, p in enumerate(sorted(report.points, key=lambda p: -q(p).mean)):
        front = p in on_front
        color = "#2a7" if front else "#c44" if "baham" not in p.architecture else "#36c"
        ly = mt + 14 + i * 16
        parts.append(f'<circle cx="{lx}" cy="{ly - 4}" r="4" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 9}" y="{ly}" fill="#222">{LABELS.get(p.architecture, p.architecture)}'
            f" ({p.tokens.mean:.0f}, {q(p).mean:.2f})</text>"
        )
    parts.append("</svg>")
    return "\n".join(parts)


def write_report(report: ParetoReport, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        out_dir / "pareto.json",
        out_dir / "report.md",
        out_dir / "pareto_success.svg",
        out_dir / "pareto_recall.svg",
    ]
    paths[0].write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    paths[1].write_text(render_markdown(report), encoding="utf-8")
    paths[2].write_text(render_svg(report, "success"), encoding="utf-8")
    paths[3].write_text(render_svg(report, "recall"), encoding="utf-8")
    return paths
