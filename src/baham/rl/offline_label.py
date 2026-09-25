"""Offline / hindsight relabeling of saved agent runs for LinearSoftmaxPolicy.

Unlike the aspirational CMDP sketch (working/quantity/idle), this module maps
logs onto BA-HAM's real discrete action space:

    (route ∈ {plan_cache, fact_index, episodic, semantic, archive, mixed},
     k ∈ {1,2,3},
     maintenance ∈ {noop, update_fact_index, archive_old})

Pipeline
--------
1. Replay each ``outputs/agent_runs/*.json`` into a ``SimulatedAgent`` memory store.
2. At every tool step, encode the 20-D state and label with ``infer_expert_action``
   (utility twin teacher).
3. Optional **hindsight** overrides using the full episode look-ahead:
   - repeated tool/subgoal → prefer plan_cache on recurrence
   - early observation facts that reappear in ``final_answer`` → fact_index near end
   - episodic over capacity / high cumulative tokens → archive_old

Output files are ``baham_rl_episode_v1`` JSON compatible with
``trajectories.load_episodes`` / ``baham train-rl --trajectories``.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..agent import SimulatedAgent
from ..budgets import get_budget
from ..models import Architecture, BudgetRegime, Task, TaskStep
from .actions import BahamAction, decode_action, encode_action
from .controller import BahamRlController, infer_expert_action
from .state import encode_state
from .trajectories import (
    EpisodeTrajectory,
    RetrieveStepLog,
    default_trajectories_dir,
    shaped_return,
)


_FACT_RE = re.compile(
    r"(?:balance|openTradeCount|NAV|rsi|EUR_USD|GBP_USD|USD_JPY)"
    r"""["':=\s]+([A-Za-z0-9_.,$-]+)""",
    re.IGNORECASE,
)


@dataclass
class OfflineLabelResult:
    written: list[str]
    skipped: int
    steps_labeled: int
    hindsight_overrides: int


def _iter_run_files(runs: Path) -> list[Path]:
    if runs.is_file():
        return [runs]
    if not runs.is_dir():
        return []
    return sorted(runs.glob("*.json"))


def _extract_needles(text: str) -> set[str]:
    needles: set[str] = set()
    for match in _FACT_RE.findall(text or ""):
        token = match.strip().strip(",\"'")
        if len(token) >= 3:
            needles.add(token.lower())
    # bare instrument codes
    for pair in re.findall(r"\b[A-Z]{3}_[A-Z]{3}\b", text or ""):
        needles.add(pair.lower())
    return needles


def _memory_query(goal: str, log: dict[str, Any], *, is_final: bool) -> str:
    action = str(log.get("action") or "")
    if is_final or action == "finish":
        return f"recover early facts for the final deliverable. Goal: {goal}"
    return f"{goal} {action}".strip()


def _hindsight_action(
    *,
    base: BahamAction,
    step_idx: int,
    horizon: int,
    action_name: str,
    action_counts: dict[str, int],
    early_needles: set[str],
    final_needles: set[str],
    episodic_len: int,
    max_archive: int,
    cumulative_tokens: int,
    token_threshold: int,
) -> tuple[BahamAction, bool]:
    """Apply look-ahead overrides; return (action, overridden?)."""
    route, k, maint = base.route, base.k, base.maintenance
    overridden = False
    near_end = step_idx >= max(1, horizon - 1)
    # Repeated tool → plan cache on later occurrences (APC-style thrift).
    if action_counts.get(action_name, 0) > 1 and action_name not in {
        "finish",
        "parse_error",
        "",
    }:
        if action_counts[action_name] >= 2:
            route, k = "plan_cache", 1
            overridden = True
    # Facts that matter at the end → fact_index near the finish.
    if near_end and early_needles & final_needles:
        route = "fact_index"
        k = min(2, max(1, k))
        maint = "update_fact_index"
        overridden = True
    # Pressure → archive.
    if episodic_len > max_archive or cumulative_tokens > token_threshold:
        maint = "archive_old"
        overridden = True
    action = encode_action(route, k, maint)
    return action, overridden


def relabel_agent_run(
    data: dict[str, Any],
    *,
    use_hindsight: bool = True,
    token_threshold: int = 4000,
) -> tuple[EpisodeTrajectory | None, int]:
    """Replay one agent_run dict into a labeled EpisodeTrajectory.

    Returns ``(episode_or_None, n_hindsight_overrides)``.
    """
    logs = [log for log in (data.get("logs") or []) if isinstance(log, dict)]
    tool_logs = [
        log
        for log in logs
        if str(log.get("action") or "") not in {"", "parse_error"}
    ]
    if len(tool_logs) < 1:
        return None, 0

    goal = str(data.get("goal") or "")
    regime = BudgetRegime(data.get("budget_regime") or BudgetRegime.BALANCED.value)
    budget = get_budget(regime)
    run_id = str(data.get("run_id") or data.get("id") or "offline")
    agent_type = str(data.get("agent_type") or "")
    success = 1.0 if data.get("success") else 0.0
    token_cost = int(data.get("token_cost") or 0)

    # Precompute look-ahead statistics.
    action_counts: dict[str, int] = {}
    for log in tool_logs:
        name = str(log.get("action") or "")
        action_counts[name] = action_counts.get(name, 0) + 1
    early = tool_logs[: max(1, len(tool_logs) // 2)]
    early_needles: set[str] = set()
    for log in early:
        early_needles |= _extract_needles(str(log.get("observation") or ""))
    final_needles = _extract_needles(str(data.get("final_answer") or ""))

    # Replay memory with utility twin (teacher store), no live RL policy.
    agent = SimulatedAgent(
        Architecture.BAHAM_UTILITY,
        regime,
        budget,
        prefer_rl=False,
        rl_horizon=max(8, len(tool_logs)),
    )
    task = Task(
        id=f"offline_{run_id}",
        task_type="workflow",
        horizon="long",
        stress="clean",
        description=goal or "offline relabel",
        steps=[
            TaskStep(
                need=str(log.get("action") or f"step_{i}"),
                required_facts=[],
                observable_text=str(log.get("observation") or "")[:2000],
            )
            for i, log in enumerate(tool_logs, 1)
        ],
        final_required=[],
        final_query="recover early facts for the final deliverable",
    )

    ctrl = BahamRlController(policy=None)
    horizon = len(tool_logs)
    steps_out: list[RetrieveStepLog] = []
    overrides = 0
    seen_actions: dict[str, int] = {}
    cumulative = 0

    for idx, log in enumerate(tool_logs, 1):
        action_name = str(log.get("action") or "")
        seen_actions[action_name] = seen_actions.get(action_name, 0) + 1
        cumulative += int(log.get("token_cost") or 0)
        is_final = idx >= horizon or action_name == "finish"
        query = _memory_query(goal, log, is_final=is_final)

        state = encode_state(
            agent.memory,
            budget,
            query,
            step=idx,
            horizon=horizon,
            budget_regime=regime,
        )
        mask = ctrl._mask(agent.memory, query, budget)
        expert = infer_expert_action(
            agent.memory, query, budget, step=idx, horizon=horizon
        )
        if use_hindsight:
            expert, did = _hindsight_action(
                base=expert,
                step_idx=idx,
                horizon=horizon,
                action_name=action_name,
                action_counts=seen_actions,
                early_needles=early_needles,
                final_needles=final_needles,
                episodic_len=len(agent.memory.episodic),
                max_archive=budget.max_archive_items,
                cumulative_tokens=cumulative,
                token_threshold=token_threshold,
            )
            if did:
                overrides += 1
        expert_idx = expert.index
        if not mask[expert_idx]:
            expert_idx = next(
                (
                    i
                    for i, ok in enumerate(mask)
                    if ok and decode_action(i).route == "mixed"
                ),
                next(i for i, ok in enumerate(mask) if ok),
            )
            expert = decode_action(expert_idx)

        steps_out.append(
            RetrieveStepLog(
                step=idx,
                query=query[:500],
                state=list(state),
                mask=list(mask),
                expert_index=expert.index,
                policy_index=expert.index,  # offline: expert == target policy label
                used_fallback=True,
                route=expert.route,
                k=expert.k,
                maintenance=expert.maintenance,
            )
        )

        # Commit observation into memory after labeling (causal: label uses pre-write state).
        obs = str(log.get("observation") or "")
        plan = str(log.get("thought") or action_name or "step")
        agent.write(task, idx, obs[:4000], plan[:500])
        # Soft retrieve so plan-cache / index paths can form across the replay.
        agent.retrieve(query)

    if not steps_out:
        return None, 0

    episode = EpisodeTrajectory(
        run_id=f"offline_{run_id}",
        agent_type=agent_type,
        architecture=Architecture.BAHAM.value,
        budget_regime=regime.value,
        goal=goal[:300],
        success=success,
        token_cost=token_cost,
        episode_return=shaped_return(success, token_cost),
        steps=steps_out,
    )
    return episode, overrides


def label_agent_runs(
    runs_dir: Path,
    out_dir: Path | None = None,
    *,
    use_hindsight: bool = True,
    token_threshold: int = 4000,
    limit: int | None = None,
) -> OfflineLabelResult:
    """Relabel saved agent runs into trajectory JSON files."""
    out = out_dir or default_trajectories_dir()
    out.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    skipped = 0
    steps_labeled = 0
    hindsight_overrides = 0

    files = _iter_run_files(runs_dir)
    if limit is not None:
        files = files[:limit]
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            skipped += 1
            continue
        if not isinstance(data, dict) or not data.get("logs"):
            skipped += 1
            continue
        episode, overrides = relabel_agent_run(
            data, use_hindsight=use_hindsight, token_threshold=token_threshold
        )
        if episode is None:
            skipped += 1
            continue
        dest = out / f"{episode.run_id}.json"
        dest.write_text(json.dumps(episode.to_dict(), indent=2), encoding="utf-8")
        written.append(str(dest))
        steps_labeled += len(episode.steps)
        hindsight_overrides += overrides
    return OfflineLabelResult(
        written=written,
        skipped=skipped,
        steps_labeled=steps_labeled,
        hindsight_overrides=hindsight_overrides,
    )
