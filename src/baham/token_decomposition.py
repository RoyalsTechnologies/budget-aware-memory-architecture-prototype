"""Decompose a live-suite token gap into step-count and per-step-size effects.

Reviewer question this answers: "Does BA-HAM save tokens because it manages
memory, or because it simply finishes in fewer steps?"

For a reference architecture R and a comparator O over the tasks both completed
(matched tasks), total tokens are T = S * p (steps times mean tokens per step).
The gap is split exactly with the midpoint (Shapley) decomposition::

    T_O - T_R = (S_O - S_R) * (p_O + p_R) / 2    # step effect
              + (p_O - p_R) * (S_O + S_R) / 2    # per-step size effect

Two further views remove the step-count confound entirely:

* shared-horizon tokens: per task, sum only the first k steps where
  k = min(steps_R, steps_O), so both sides are compared at equal length;
* retrieval profile: retrievals per step (how often a non-empty pack was
  requested) and items per retrieval (pack width).

Inputs are the committed suite artifacts
``outputs/<prefix>__<architecture>/summary.json`` whose ``suite_tasks`` give
per-task steps and whose ``step_token_costs`` give the flattened per-step costs
in task order.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_PREFIX = "playground_forex_t01_t18"
DEFAULT_REFERENCE = "baham"
DEFAULT_COMPARATORS = ("fixed_rag", "hiagent", "agentic_plan_caching")
LABELS = {
    "baham": "BA-HAM",
    "fixed_rag": "Budgeted Retrieval",
    "hiagent": "HiAgent",
    "agentic_plan_caching": "APC",
}


@dataclass
class SuiteTrace:
    architecture: str
    per_task_steps: dict[str, list[int]]
    per_task_meta: dict[str, dict[str, Any]]
    useful_memory_ratio: float | None


@dataclass
class Decomposition:
    reference: str
    comparator: str
    matched_tasks: int
    excluded_tasks: list[str]
    ref_steps: int
    cmp_steps: int
    ref_tokens: int
    cmp_tokens: int
    ref_tokens_per_step: float
    cmp_tokens_per_step: float
    token_gap: int
    step_effect: float
    size_effect: float
    step_effect_share: float
    size_effect_share: float
    ref_shared_horizon_tokens: int
    cmp_shared_horizon_tokens: int
    shared_horizon_gap_pct: float
    ref_tail_tokens: int
    cmp_tail_tokens: int
    ref_retrievals_per_step: float
    cmp_retrievals_per_step: float
    ref_items_per_retrieval: float
    cmp_items_per_retrieval: float
    ref_useful_memory_ratio: float | None
    cmp_useful_memory_ratio: float | None


@dataclass
class DecompositionReport:
    prefix: str
    reference: str
    decompositions: list[Decomposition] = field(default_factory=list)


def load_trace(outputs: Path, prefix: str, architecture: str) -> SuiteTrace:
    path = outputs / f"{prefix}__{architecture}" / "summary.json"
    row = json.loads(path.read_text(encoding="utf-8"))[0]
    tasks = row["suite_tasks"]
    flat = list(row.get("step_token_costs") or [])
    expected = sum(int(t["steps"]) for t in tasks)
    if len(flat) != expected:
        raise ValueError(
            f"{path}: step_token_costs has {len(flat)} entries but suite_tasks "
            f"sum to {expected} steps; cannot align per-task traces"
        )
    per_steps: dict[str, list[int]] = {}
    meta: dict[str, dict[str, Any]] = {}
    cursor = 0
    for task in tasks:
        n = int(task["steps"])
        per_steps[task["task_id"]] = [int(x) for x in flat[cursor : cursor + n]]
        meta[task["task_id"]] = task
        cursor += n
    return SuiteTrace(
        architecture=architecture,
        per_task_steps=per_steps,
        per_task_meta=meta,
        useful_memory_ratio=row.get("useful_memory_ratio"),
    )


def _safe_div(a: float, b: float) -> float:
    return a / b if b else 0.0


def decompose(ref: SuiteTrace, cmp_: SuiteTrace) -> Decomposition:
    matched = [
        tid
        for tid in ref.per_task_steps
        if tid in cmp_.per_task_steps
        and ref.per_task_steps[tid]
        and cmp_.per_task_steps[tid]
    ]
    excluded = sorted(
        tid
        for tid in set(ref.per_task_steps) | set(cmp_.per_task_steps)
        if tid not in matched
    )

    s_r = sum(len(ref.per_task_steps[t]) for t in matched)
    s_o = sum(len(cmp_.per_task_steps[t]) for t in matched)
    t_r = sum(sum(ref.per_task_steps[t]) for t in matched)
    t_o = sum(sum(cmp_.per_task_steps[t]) for t in matched)
    p_r = _safe_div(t_r, s_r)
    p_o = _safe_div(t_o, s_o)
    gap = t_o - t_r
    step_effect = (s_o - s_r) * (p_o + p_r) / 2.0
    size_effect = (p_o - p_r) * (s_o + s_r) / 2.0

    h_r = h_o = 0
    for t in matched:
        k = min(len(ref.per_task_steps[t]), len(cmp_.per_task_steps[t]))
        h_r += sum(ref.per_task_steps[t][:k])
        h_o += sum(cmp_.per_task_steps[t][:k])

    def retrieval_profile(trace: SuiteTrace) -> tuple[float, float]:
        calls = sum(
            int(trace.per_task_meta[t].get("retrieval_calls") or 0) for t in matched
        )
        items = sum(
            int(trace.per_task_meta[t].get("unique_memory_items") or 0) for t in matched
        )
        steps = sum(len(trace.per_task_steps[t]) for t in matched)
        return _safe_div(calls, steps), _safe_div(items, calls)

    r_rate, r_width = retrieval_profile(ref)
    o_rate, o_width = retrieval_profile(cmp_)

    return Decomposition(
        reference=ref.architecture,
        comparator=cmp_.architecture,
        matched_tasks=len(matched),
        excluded_tasks=excluded,
        ref_steps=s_r,
        cmp_steps=s_o,
        ref_tokens=t_r,
        cmp_tokens=t_o,
        ref_tokens_per_step=round(p_r, 2),
        cmp_tokens_per_step=round(p_o, 2),
        token_gap=gap,
        step_effect=round(step_effect, 1),
        size_effect=round(size_effect, 1),
        step_effect_share=round(_safe_div(step_effect, gap), 4),
        size_effect_share=round(_safe_div(size_effect, gap), 4),
        ref_shared_horizon_tokens=h_r,
        cmp_shared_horizon_tokens=h_o,
        shared_horizon_gap_pct=round(100.0 * _safe_div(h_o - h_r, h_o), 2),
        ref_tail_tokens=t_r - h_r,
        cmp_tail_tokens=t_o - h_o,
        ref_retrievals_per_step=round(r_rate, 3),
        cmp_retrievals_per_step=round(o_rate, 3),
        ref_items_per_retrieval=round(r_width, 3),
        cmp_items_per_retrieval=round(o_width, 3),
        ref_useful_memory_ratio=ref.useful_memory_ratio,
        cmp_useful_memory_ratio=cmp_.useful_memory_ratio,
    )


def build_report(
    outputs: Path = Path("outputs"),
    prefix: str = DEFAULT_PREFIX,
    reference: str = DEFAULT_REFERENCE,
    comparators: tuple[str, ...] = DEFAULT_COMPARATORS,
) -> DecompositionReport:
    ref = load_trace(outputs, prefix, reference)
    report = DecompositionReport(prefix=prefix, reference=reference)
    for name in comparators:
        report.decompositions.append(decompose(ref, load_trace(outputs, prefix, name)))
    return report


def render_markdown(report: DecompositionReport) -> str:
    ref_label = LABELS.get(report.reference, report.reference)
    lines = [
        f"# Token-gap decomposition: {ref_label} vs comparators",
        "",
        f"Source: `outputs/{report.prefix}__<architecture>/summary.json` "
        "(per-task steps from `suite_tasks`, per-step costs from `step_token_costs`).",
        "",
        "Midpoint (Shapley) split of each comparator's extra tokens over the "
        f"reference ({ref_label}) on matched tasks (both completed >0 steps):",
        "",
        "| Comparator | Matched | Steps (ref/cmp) | Tokens/step (ref/cmp) | Token gap | "
        "Step effect | Per-step size effect | Shared-horizon gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d in report.decompositions:
        lines.append(
            f"| {LABELS.get(d.comparator, d.comparator)} | {d.matched_tasks} | "
            f"{d.ref_steps}/{d.cmp_steps} | {d.ref_tokens_per_step:.0f}/{d.cmp_tokens_per_step:.0f} | "
            f"{d.token_gap:+,} | {d.step_effect:+,.0f} ({100 * d.step_effect_share:+.1f}%) | "
            f"{d.size_effect:+,.0f} ({100 * d.size_effect_share:+.1f}%) | "
            f"{d.shared_horizon_gap_pct:+.1f}% |"
        )
    lines += [
        "",
        "Retrieval profile on the same matched tasks:",
        "",
        "| Architecture | Retrievals per step | Items per retrieval | Useful-memory ratio |",
        "|---|---:|---:|---:|",
    ]
    first = report.decompositions[0] if report.decompositions else None
    if first:
        lines.append(
            f"| {ref_label} | {first.ref_retrievals_per_step:.3f} | "
            f"{first.ref_items_per_retrieval:.3f} | {first.ref_useful_memory_ratio} |"
        )
    for d in report.decompositions:
        lines.append(
            f"| {LABELS.get(d.comparator, d.comparator)} | {d.cmp_retrievals_per_step:.3f} | "
            f"{d.cmp_items_per_retrieval:.3f} | {d.cmp_useful_memory_ratio} |"
        )
    lines += ["", "## Reading", ""]
    for d in report.decompositions:
        name = LABELS.get(d.comparator, d.comparator)
        if d.step_effect < 0 < d.size_effect:
            verdict = (
                f"{ref_label} took **more** steps than {name} ({d.ref_steps} vs "
                f"{d.cmp_steps}), so the step effect works *against* it; the entire "
                f"saving ({d.token_gap:,} tokens) comes from smaller per-step context "
                f"({d.ref_tokens_per_step:.0f} vs {d.cmp_tokens_per_step:.0f} tokens/step). "
                f"At equal length (shared horizon) {name} still spends "
                f"{d.shared_horizon_gap_pct:.1f}% more."
            )
        elif d.step_effect_share > 0.5:
            verdict = (
                f"Most of the gap to {name} is a step-count effect "
                f"({100 * d.step_effect_share:.0f}%): {ref_label} finishes in fewer steps."
            )
        else:
            verdict = (
                f"The gap to {name} is mostly per-step size "
                f"({100 * d.size_effect_share:.0f}%), with a step effect of "
                f"{100 * d.step_effect_share:.0f}%."
            )
        if d.excluded_tasks:
            verdict += f" Excluded (a side had 0 steps): {', '.join(d.excluded_tasks)}."
        lines.append(f"- {verdict}")
    lines += [
        "",
        "## Caveats",
        "",
        "- Single seed, temperature 0, one model; descriptive, not inferential.",
        "- These artifacts predate two fixes: the BA-HAM-only policy-rule assist was "
        "on, and horizon enforcement was off (tasks ran 3-5 steps). Rerun under the "
        "pre-registered protocol before citing as evidence.",
        "- A low useful-memory ratio with small per-step cost means BA-HAM mostly "
        "*omits* context (empty or index-only packs) rather than selecting better "
        "items; the decomposition separates that from early finishing but does not "
        "show the omitted context was unneeded.",
        "",
    ]
    return "\n".join(lines)


def write_report(report: DecompositionReport, out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / "decomposition.json"
    md = out_dir / "report.md"
    js.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
    md.write_text(render_markdown(report), encoding="utf-8")
    return js, md
