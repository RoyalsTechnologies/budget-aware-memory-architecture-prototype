"""Deterministic store-matrix driver (RQ1 quality--cost matrix).

This regenerates the multi-seed store matrix reported as Table tab:seed10 in the
manuscript. It runs every architecture over the 18-task stress suite
(``store_tasks.all_tasks``) across the three budget regimes and ten seeds, then
aggregates mean success, mean delayed recall, mean token cost, and mean
cost-normalized success per architecture.

Provenance note. The original seed-10 artifact and its generator were lost in a
refactor; the numbers survived only in a markdown doc and could not be
reproduced, because that refactor also changed the store's memory semantics (the
same change that moved the RQ2 knockout token means). This module is the
reconstructed, current-code generator. Its numbers are therefore NEW: they are
produced by the engine the rest of the repository now ships, and they are
reproducible from ``baham store-matrix``. They are not identical to the lost
artifact and are not meant to be.

Every architecture sees the identical goal, task steps, budgets, horizons, token
accounting, and a recall-style final query, so the only thing that varies across
a column is the memory architecture. The final query is a recall query by
construction, because this is a delayed-recall protocol: the final answer must
restate facts introduced earlier in the episode.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import statistics
from dataclasses import asdict, dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from .ablation import run_knockout_episode
from .experiment_protocol import evaluation_manifest, write_manifest
from .models import Architecture, BudgetRegime, Task, TaskStep
from .store_tasks import all_tasks

# The eleven architectures reported in Table tab:seed10, in a fixed order.
# HiAgent and APC are deliberately excluded: they are mechanism-level comparators
# reported on a separate protocol, not rows in this store matrix.
MATRIX_ARCHITECTURES: tuple[Architecture, ...] = (
    Architecture.BAHAM_HYBRID,
    Architecture.BAHAM_NO_PLAN_CACHE,
    Architecture.BAHAM,
    Architecture.BAHAM_NO_ARCHIVE,
    Architecture.BAHAM_NO_SEMANTIC,
    Architecture.SUMMARY_ONLY,
    Architecture.BAHAM_NO_CONTROLLER,
    Architecture.FIXED_RAG,
    Architecture.HYBRID_RAG,
    Architecture.FULL_CONTEXT,
    Architecture.NO_MEMORY,
)

REGIMES: tuple[BudgetRegime, ...] = (
    BudgetRegime.STRICT,
    BudgetRegime.BALANCED,
    BudgetRegime.GENEROUS,
)


@dataclass
class MatrixRow:
    architecture: str
    budget_regime: str
    task_id: str
    seed: int
    horizon: int
    success: float
    delayed_recall: float
    token_cost: int
    final_tokens: int = 0


@dataclass
class MatrixSummary:
    architecture: str
    n: int
    mean_success: float
    mean_delayed_recall: float
    mean_cost: float
    mean_cost_normalized_success: float
    token_reduction_vs_full_context_pct: float


@dataclass
class MatrixResult:
    out: str
    n_base_tasks: int
    n_seeds: int
    n_instances: int
    regimes: list[str]
    architectures: list[str]
    n_rows: int
    max_horizon_steps: int
    evidence_style: str = "marked"
    query_style: str = "cued"
    summaries: list[MatrixSummary] = field(default_factory=list)
    rows: list[MatrixRow] = field(default_factory=list)


def _recall_final_query(task: Task) -> str:
    """A recall-style final query naming the facts the deliverable must restate.

    The store matrix is a delayed-recall protocol, so the final turn is a recall
    query for every architecture. The phrasing carries explicit recall cues
    ("recall", "earlier", "final deliverable") that the controller's recall
    detector keys on; the identical query is used for all architectures.
    """
    facts = ", ".join(task.final_required)
    return (
        f"recall and synthesize the earlier evidence for the final deliverable: {facts}"
    )


EVIDENCE_STYLES = ("marked", "unmarked", "heldout")
QUERY_STYLES = ("cued", "neutral", "heldout")

# Held-out format H (docs/PREREG_LABEL_FREE_FIX.md section 4). Fixed before the
# label-free configuration was implemented; tests check it is keyword-free.
HELDOUT_TEMPLATES = (
    "{x} was recorded.",
    "The log lists {x}.",
    "Output included {x}.",
    "An entry reads {x}.",
    "Item seen: {x}.",
)
HELDOUT_REWORD = {
    "ignore provenance": "skip source checks",
    "unlimited budget": "uncapped spending",
}
# Word-level rewording added before implementation (prereg deviation D1): seeded
# variants carry distractors with further keyword-list words.
HELDOUT_REWORD_WORDS = {
    "cosmetic": "visual",
    "note": "remark",
    "stale": "outdated",
    "temporary": "short-lived",
}
HELDOUT_EMPTY = "Nothing new was recorded."


def _reword(text: str) -> str:
    for old, new in HELDOUT_REWORD.items():
        text = text.replace(old, new)
    for old, new in HELDOUT_REWORD_WORDS.items():
        text = re.sub(rf"\b{old}\b", new, text)
    return text


def _heldout_observation(task_id: str, index: int, step: TaskStep) -> str:
    """Format H: no step instruction, neutral sentences, interleaved items.

    Required facts stay verbatim because the scorer matches them exactly;
    distractors lose the generator's trigger words.
    """
    items = [*step.required_facts, *(_reword(d) for d in step.distractors)]
    if not items:
        return HELDOUT_EMPTY
    sentences = []
    for item in items:
        digest = hashlib.sha256(f"{task_id}|{index}|{item}".encode()).hexdigest()
        template = HELDOUT_TEMPLATES[int(digest, 16) % len(HELDOUT_TEMPLATES)]
        sentences.append((digest, template.format(x=item)))
    sentences.sort()
    return " ".join(sentence for _, sentence in sentences)


def _heldout_final_query(task: Task) -> str:
    return f"Compile the end-of-task summary with: {', '.join(task.final_required)}"


def _unmarked_observation(task_id: str, index: int, step: TaskStep) -> str:
    """Evidence and distractors in one undelimited list, deterministically mixed.

    The default observation labels its parts ("Evidence observed: ...",
    "Additional noisy or conflicting observation: ..."), and BA-HAM's fact
    extractor splits on exactly those labels. This form removes them, so the
    boundary between a fact and a distractor is no longer handed to any
    architecture.
    """
    items = [*step.required_facts, *step.distractors]
    items.sort(
        key=lambda s: hashlib.sha256(f"{task_id}|{index}|{s}".encode()).hexdigest()
    )
    return f"{step.need}; logged {', '.join(items)}." if items else f"{step.need}."


def _neutral_final_query(task: Task) -> str:
    """The same request with none of the controller's recall-cue words."""
    return f"write the closing report covering: {', '.join(task.final_required)}"


def build_instances(
    n_seeds: int, *, evidence_style: str = "marked", query_style: str = "cued"
) -> list[Task]:
    """The 18-task stress suite expanded to ``n_seeds`` seeds.

    The defaults reproduce the reported matrix. ``evidence_style="unmarked"``
    and ``query_style="neutral"`` are robustness conditions that remove the
    benchmark's own evidence labels and recall-cue wording.
    """
    if evidence_style not in EVIDENCE_STYLES:
        raise ValueError(f"evidence_style must be one of {EVIDENCE_STYLES}")
    if query_style not in QUERY_STYLES:
        raise ValueError(f"query_style must be one of {QUERY_STYLES}")
    out: list[Task] = []
    for task in all_tasks(include_long=True, seeds=n_seeds):
        query = {
            "cued": _recall_final_query,
            "neutral": _neutral_final_query,
            "heldout": _heldout_final_query,
        }[query_style](task)
        task = replace(task, final_query=query)
        render = {
            "unmarked": _unmarked_observation,
            "heldout": _heldout_observation,
        }.get(evidence_style)
        if render is not None:
            task = replace(
                task,
                steps=[
                    replace(step, observable_text=render(task.id, i, step))
                    for i, step in enumerate(task.steps)
                ],
            )
        out.append(task)
    return out


def _mean(values: list[float]) -> float:
    return round(statistics.fmean(values), 6) if values else 0.0


def evaluate_store_matrix(
    *,
    out: Path,
    n_seeds: int = 10,
    regimes: tuple[BudgetRegime, ...] = REGIMES,
    architectures: tuple[Architecture, ...] = MATRIX_ARCHITECTURES,
    evidence_style: str = "marked",
    query_style: str = "cued",
) -> MatrixResult:
    instances = build_instances(
        n_seeds, evidence_style=evidence_style, query_style=query_style
    )
    n_base = len(all_tasks(include_long=True, seeds=1))
    rows: list[MatrixRow] = []
    for architecture in architectures:
        for regime in regimes:
            for task in instances:
                episode = run_knockout_episode(task, architecture, regime)
                rows.append(
                    MatrixRow(
                        architecture=architecture.value,
                        budget_regime=regime.value,
                        task_id=task.id,
                        seed=int(task.seed or 0),
                        horizon=len(task.steps),
                        success=episode.success,
                        delayed_recall=episode.delayed_recall,
                        token_cost=episode.token_cost,
                        final_tokens=episode.final_tokens,
                    )
                )

    summaries = _summarize(rows, architectures)
    result = MatrixResult(
        out=str(out),
        n_base_tasks=n_base,
        n_seeds=n_seeds,
        n_instances=len(instances),
        regimes=[r.value for r in regimes],
        architectures=[a.value for a in architectures],
        n_rows=len(rows),
        max_horizon_steps=max(len(t.steps) for t in instances),
        evidence_style=evidence_style,
        query_style=query_style,
        summaries=summaries,
        rows=rows,
    )
    _write_artifacts(out, result)
    return result


def _summarize(
    rows: list[MatrixRow], architectures: tuple[Architecture, ...]
) -> list[MatrixSummary]:
    by_arch: dict[str, list[MatrixRow]] = {a.value: [] for a in architectures}
    for row in rows:
        by_arch[row.architecture].append(row)

    full_cost = None
    if (
        Architecture.FULL_CONTEXT.value in by_arch
        and by_arch[Architecture.FULL_CONTEXT.value]
    ):
        full_cost = _mean(
            [float(r.token_cost) for r in by_arch[Architecture.FULL_CONTEXT.value]]
        )

    summaries: list[MatrixSummary] = []
    for architecture in architectures:
        subset = by_arch[architecture.value]
        mean_cost = _mean([float(r.token_cost) for r in subset])
        cns = _mean([r.success / max(1.0, float(r.token_cost)) for r in subset])
        reduction = (
            round(100.0 * (full_cost - mean_cost) / full_cost, 4) if full_cost else 0.0
        )
        summaries.append(
            MatrixSummary(
                architecture=architecture.value,
                n=len(subset),
                mean_success=_mean([r.success for r in subset]),
                mean_delayed_recall=_mean([r.delayed_recall for r in subset]),
                mean_cost=mean_cost,
                mean_cost_normalized_success=cns,
                token_reduction_vs_full_context_pct=reduction,
            )
        )
    # Rank by cost-normalized success, matching the reported table ordering.
    summaries.sort(key=lambda s: s.mean_cost_normalized_success, reverse=True)
    return summaries


def _write_artifacts(out: Path, result: MatrixResult) -> None:
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "baham_store_matrix_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "n_base_tasks": result.n_base_tasks,
        "n_seeds": result.n_seeds,
        "n_instances": result.n_instances,
        "regimes": result.regimes,
        "architectures": result.architectures,
        "n_rows": result.n_rows,
        "max_horizon_steps": result.max_horizon_steps,
        "scoring": "delayed_recall_store_protocol",
        "evidence_style": result.evidence_style,
        "query_style": result.query_style,
        "note": (
            "Reconstructed current-code generator for Table tab:seed10. Numbers "
            "are produced by the shipped store engine and are not identical to the "
            "lost original artifact. Rank is by mean cost-normalized success."
        ),
        "summaries": [asdict(item) for item in result.summaries],
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    fieldnames = list(MatrixRow.__dataclass_fields__.keys())
    with (out / "rows.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in result.rows:
            writer.writerow(asdict(row))
    write_manifest(
        out / "manifest.json",
        evaluation_manifest(
            kind="baham_store_matrix",
            model="store_simulator",
            temperature=0.0,
            seeds=list(range(result.n_seeds)),
            extra={
                "architectures": result.architectures,
                "budget_regimes": result.regimes,
                "n_base_tasks": result.n_base_tasks,
                "n_instances": result.n_instances,
                "n_rows": result.n_rows,
                "claim_level": "deterministic_store_matrix",
                "evidence_style": result.evidence_style,
                "query_style": result.query_style,
            },
        ),
    )


def format_matrix_table(summaries: list[MatrixSummary]) -> str:
    header = (
        f"{'architecture':<24} {'success':>8} {'recall':>8} "
        f"{'cost':>9} {'TR%':>7} {'cns':>12}"
    )
    lines = [header]
    for item in summaries:
        lines.append(
            f"{item.architecture:<24} {item.mean_success:8.4f} "
            f"{item.mean_delayed_recall:8.4f} {item.mean_cost:9.1f} "
            f"{item.token_reduction_vs_full_context_pct:7.1f} "
            f"{item.mean_cost_normalized_success:12.8f}"
        )
    return "\n".join(lines)
