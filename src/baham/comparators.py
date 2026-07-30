from __future__ import annotations

import re
from dataclasses import dataclass

from .memory import EVIDENCE_MARKER, extract_keywords, extract_observed_evidence
from .models import MemoryItem, Task

HIAGENT_PAIR_KIND = "hiagent_action_observation_pair"
HIAGENT_WORKING_KIND = "hiagent_working_chunk"
HIAGENT_ACTIVE_KIND = "hiagent_active_subgoal"
HIAGENT_SUMMARIZED_KIND = "hiagent_completed_subgoal"

APC_TEMPLATE_KIND = "apc_plan_template"
APC_ADAPTED_KIND = "apc_adapted_plan"


@dataclass
class HiAgentSubgoalState:
    current_subgoal: str = ""
    subgoal_index: int = 0


@dataclass
class ApcTraceStep:
    step: int
    plan: str
    observation: str


def summarize_hiagent_subgoal(subgoal: str, pairs: list[MemoryItem]) -> str:
    """Paper §3.3: si = S(gi, o0, a0, ..., ot) as a concise subgoal summary."""
    facts: list[str] = []
    actions: list[str] = []
    for item in pairs:
        action = str(item.metadata.get("action", "")).strip()
        if action:
            actions.append(action)
        facts.extend(extract_observed_evidence(item.content))
    unique_facts: list[str] = []
    for fact in facts:
        if (
            fact not in unique_facts
            and not fact.startswith("poisoned")
            and fact != "stale unlimited budget"
        ):
            unique_facts.append(fact)
    action_text = "; ".join(actions[-4:]) if actions else subgoal
    if unique_facts:
        return (
            f"HiAgent summarized subgoal observation for {subgoal}: "
            f"actions={action_text}; evidence=" + "; ".join(unique_facts[-8:])
        )
    return (
        f"HiAgent summarized subgoal observation for {subgoal}: "
        f"actions={action_text}; subgoal marked complete"
    )


def generalize_apc_text(text: str) -> str:
    """Rule-based APC filter: remove context-specific evidence and literals."""
    cleaned = text
    if EVIDENCE_MARKER in cleaned:
        cleaned = cleaned.split(EVIDENCE_MARKER, 1)[0]
    cleaned = re.sub(r"\b\d+(?:\.\d+)?\b", "<value>", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .")
    return cleaned or text.strip()


def build_apc_template_from_trace(
    trace: list[ApcTraceStep], task: Task
) -> tuple[str, list[str], list[str], list[str]]:
    """Paper §3.2: extract one generalized plan template after completed execution."""
    generalized_steps: list[str] = []
    seen: set[str] = set()
    for entry in trace:
        step_text = generalize_apc_text(entry.plan)
        if step_text and step_text not in seen:
            seen.add(step_text)
            generalized_steps.append(f"execute subtask: {step_text}")
    if not generalized_steps:
        generalized_steps = [
            "identify workflow subtask",
            "apply cached procedural pattern",
            "validate constraints before final response",
        ]
    template_steps = generalized_steps + [
        "validate constraints before final response",
    ]
    template = (
        f"APC structured plan template: goal_family={task.task_type}; "
        f"horizon={task.horizon}; "
        f"steps={' | '.join(template_steps)}"
    )
    keyword_source = " ".join(
        [task.description, task.task_type, task.horizon, *template_steps]
    )
    keywords = extract_keywords(keyword_source, limit=12)
    reuse_conditions = [
        task.task_type,
        task.horizon,
        generalize_apc_text(task.description),
    ]
    return template, keywords, template_steps, reuse_conditions
