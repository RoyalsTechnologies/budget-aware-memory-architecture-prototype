"""Train the BA-HAM RL controller (imitation → REINFORCE).

Supports synthetic delayed-recall tasks and/or logged real-agent trajectories
under ``outputs/rl/trajectories/``.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..budgets import get_budget
from ..models import Architecture, BudgetRegime, Task
from .actions import decode_action
from .apply import apply_retrieve_action, pin_fact_index_on_recall
from .controller import (
    BahamRlController,
    default_checkpoint_path,
    infer_expert_action,
)
from .policy import LinearSoftmaxPolicy
from .state import encode_state
from .tasks import iter_training_tasks, parse_horizons
from .trajectories import (
    default_trajectories_dir,
    imitation_batch_from_episodes,
    load_episodes,
    reinforce_batch_from_episodes,
)


@dataclass
class TrainResult:
    checkpoint: str
    manifest: str
    imitate_loss: float
    episodes: int
    mean_return: float
    mean_success: float
    mean_delayed_recall: float
    mean_tokens: float
    logged_episodes: int = 0
    source: str = "synthetic"
    auto_loaded_trajectories: bool = False
    trajectory_path: str | None = None
    logged_steps: int = 0
    imitation_examples: int = 0
    synthetic_tasks: int = 0


def default_manifest_path(checkpoint: Path) -> Path:
    """Sidecar manifest path for a policy checkpoint."""
    return checkpoint.with_name(f"{checkpoint.stem}.manifest.json")


def _write_training_manifest(
    *,
    path: Path,
    result: TrainResult,
    seed: int,
    regime: BudgetRegime,
    n_tasks: int,
    imitate_epochs: int,
    rl_epochs: int,
    episodes_per_epoch: int,
    mix_synthetic: bool,
    trajectory_source: str,
    trajectory_path: Path | None,
    logged_run_ids: list[str],
) -> None:
    """Persist audit-grade data provenance for the RL checkpoint.

    The controller may be trained from synthetic delayed-recall tasks, logged
    real-agent retrieve trajectories, or a mixture. Because local logs are
    intentionally auto-discovered for convenience, the manifest makes that
    choice explicit and citable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "kind": "baham_rl_training_manifest_v1",
        "created_at": datetime.now(UTC).isoformat(),
        "checkpoint": result.checkpoint,
        "result": asdict(result),
        "training_config": {
            "seed": seed,
            "budget_regime": regime.value,
            "n_tasks": n_tasks,
            "imitate_epochs": imitate_epochs,
            "rl_epochs": rl_epochs,
            "episodes_per_epoch": episodes_per_epoch,
            "mix_synthetic": mix_synthetic,
        },
        "data_provenance": {
            "summary": result.source,
            "uses_utility_teacher": True,
            "utility_teacher": "BahamRlController.infer_expert_action over BA-HAM action space",
            "uses_synthetic_tasks": "synthetic" in result.source,
            "synthetic_tasks": result.synthetic_tasks,
            "uses_logged_agent_trajectories": result.logged_episodes > 0,
            "logged_episodes": result.logged_episodes,
            "logged_steps": result.logged_steps,
            "trajectory_source": trajectory_source,
            "auto_loaded_trajectories": result.auto_loaded_trajectories,
            "trajectory_path": str(trajectory_path) if trajectory_path else None,
            "logged_run_ids": logged_run_ids,
        },
        "reproducibility_warning": (
            "This checkpoint used local logged agent trajectories. Report this "
            "manifest with results, and do not compare against runs trained "
            "without the same trajectory set."
            if result.logged_episodes > 0
            else "No logged agent trajectories were used."
        ),
    }
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def _score_episode(
    task: Task, retrieved_text: str, token_cost: int
) -> tuple[float, float, float]:
    """Return (success, delayed_recall, shaped_return).

    Cost-normalized return so thrift matters once quality is high:
    fat packs with perfect recall no longer dominate lean packs.
    """
    hits = sum(1 for f in task.final_required if f.lower() in retrieved_text.lower())
    delayed = hits / max(1, len(task.final_required))
    success = 1.0 if delayed >= 1.0 else (0.5 if delayed >= 0.5 else 0.0)
    quality = success + 0.75 * delayed
    # Thrift competes among successful recall packs; incomplete recall cannot
    # win by merely being cheap (lexicographic quality-then-cost).
    thrift = 700.0 / (700.0 + max(0, token_cost))
    if delayed >= 1.0:
        ret = quality * thrift + 0.40
    elif delayed >= 0.5:
        ret = 0.45 * quality * thrift
    else:
        ret = 0.15 * quality * thrift
    return success, delayed, ret


def collect_imitation_batch(
    tasks: list[Task],
    regime: BudgetRegime = BudgetRegime.BALANCED,
    *,
    regimes: list[BudgetRegime] | None = None,
) -> tuple[list[list[float]], list[int], list[list[bool]]]:
    from ..agent import SimulatedAgent

    train_regimes = regimes or [regime]
    states: list[list[float]] = []
    actions: list[int] = []
    masks: list[list[bool]] = []
    for regime in train_regimes:
        budget = get_budget(regime)
        for task in tasks:
            agent = SimulatedAgent(
                Architecture.BAHAM_UTILITY,
                regime,
                budget,
                prefer_rl=False,
            )
            horizon = len(task.steps)
            for idx, step in enumerate(task.steps, 1):
                query = f"{task.description} {step.need}"
                state = encode_state(
                    agent.memory,
                    budget,
                    query,
                    step=idx,
                    horizon=horizon,
                    budget_regime=regime,
                )
                expert = infer_expert_action(
                    agent.memory, query, budget, step=idx, horizon=horizon
                )
                ctrl = BahamRlController(policy=None)
                mask = ctrl._mask(agent.memory, query, budget)
                if not mask[expert.index]:
                    expert_idx = next(
                        (
                            i
                            for i, ok in enumerate(mask)
                            if ok and decode_action(i).route == "mixed"
                        ),
                        next(i for i, ok in enumerate(mask) if ok),
                    )
                else:
                    expert_idx = expert.index
                states.append(state)
                actions.append(expert_idx)
                masks.append(mask)
                agent.write(task, idx, step.observation(), step.need)
                agent.retrieve(query)
    return states, actions, masks


def run_episode(
    task: Task,
    controller: BahamRlController,
    regime: BudgetRegime,
    *,
    explore: bool = True,
    rng: random.Random | None = None,
) -> tuple[list[tuple[list[float], int, list[bool]]], float, float, float, int]:
    from ..agent import SimulatedAgent

    rng = rng or random.Random()
    budget = get_budget(regime)
    agent = SimulatedAgent(
        Architecture.BAHAM,
        regime,
        budget,
        rl_controller=controller,
        prefer_rl=True,
    )
    horizon = len(task.steps)
    traj: list[tuple[list[float], int, list[bool]]] = []
    for idx, step in enumerate(task.steps, 1):
        query = f"{task.description} {step.need}"
        state = encode_state(
            agent.memory,
            budget,
            query,
            step=idx,
            horizon=horizon,
            budget_regime=regime,
        )
        mask = controller._mask(agent.memory, query, budget)
        if controller.policy is None:
            action_idx = infer_expert_action(
                agent.memory, query, budget, step=idx, horizon=horizon
            ).index
        elif explore:
            action_idx = controller.policy.sample(state, mask, rng=rng)
        else:
            action_idx = controller.policy.greedy(state, mask)
        traj.append((state, action_idx, mask))
        action = decode_action(action_idx)
        controller.last_action = action
        items = apply_retrieve_action(agent.memory, action, query, budget, hybrid=False)
        items = pin_fact_index_on_recall(agent.memory, items, query, budget, k=action.k)
        if not items:
            items = agent.memory.retrieve_baham(query, budget)
        agent.token_cost += sum(i.token_cost for i in items)
        agent.write(task, idx, step.observation(), step.need)

    final_q = task.query_for_final()
    final_items = controller.retrieve(
        agent.memory,
        budget,
        final_q,
        step=horizon,
        horizon=horizon,
        budget_regime=regime,
        explore=False,
    )
    agent.token_cost += sum(i.token_cost for i in final_items)
    text = "\n".join(i.content for i in final_items)
    success, delayed, ret = _score_episode(task, text, agent.token_cost)
    return traj, ret, success, delayed, agent.token_cost


def train_baham_rl(
    *,
    out: Path | None = None,
    n_tasks: int = 24,
    imitate_epochs: int = 25,
    rl_epochs: int = 15,
    episodes_per_epoch: int = 16,
    seed: int = 0,
    regime: BudgetRegime | str = BudgetRegime.BALANCED,
    trajectories: Path | None = None,
    mix_synthetic: bool = True,
    horizons: tuple[int, ...] | str | None = None,
) -> TrainResult:
    """Imitate the utility heuristic, then fine-tune with REINFORCE.

    ``trajectories`` — directory/file of logged real-agent episodes
    (``baham_rl_episode_v1``). When provided, expert labels from those logs
    feed imitation and logged policy actions feed REINFORCE. Synthetic tasks
    remain the default filler / eval set unless ``mix_synthetic=False`` and
    enough logged episodes exist.

    ``horizons`` — synthetic episode lengths (e.g. ``(8, 12, 16, 100)``).
    """
    regime = BudgetRegime(regime)
    out = out or default_checkpoint_path()
    rng = random.Random(seed)
    horizon_tuple = (
        parse_horizons(horizons)
        if isinstance(horizons, str) or horizons is None
        else tuple(int(h) for h in horizons)
    )
    tasks = iter_training_tasks(n_tasks, horizons=horizon_tuple, seed=seed)
    policy = LinearSoftmaxPolicy.random(seed=seed)
    # Imitate thrifty expert labels across all budgets so strict does not
    # inherit a balanced-only "safe and heavy" policy.
    all_regimes = [
        BudgetRegime.STRICT,
        BudgetRegime.BALANCED,
        BudgetRegime.GENEROUS,
    ]

    traj_path = trajectories
    trajectory_source = "explicit" if trajectories is not None else "none"
    auto_loaded_trajectories = False
    if traj_path is None:
        # Auto-pick logged real runs when present. The manifest below records
        # this as trajectory_source=auto so publication runs cannot silently
        # depend on local artifacts.
        default_dir = default_trajectories_dir()
        if default_dir.is_dir() and any(default_dir.glob("*.json")):
            traj_path = default_dir
            trajectory_source = "auto"
            auto_loaded_trajectories = True
    logged = load_episodes(traj_path) if traj_path is not None else []
    if traj_path is not None and not logged and trajectory_source == "explicit":
        trajectory_source = "explicit-empty"

    states: list[list[float]] = []
    actions: list[int] = []
    masks: list[list[bool]] = []
    source_parts: list[str] = []

    if logged:
        ls, la, lm = imitation_batch_from_episodes(logged)
        states.extend(ls)
        actions.extend(la)
        masks.extend(lm)
        source_parts.append(f"logged:{len(logged)}")

    use_synthetic = mix_synthetic or not logged
    if use_synthetic:
        ss, sa, sm = collect_imitation_batch(tasks, regime=regime, regimes=all_regimes)
        states.extend(ss)
        actions.extend(sa)
        masks.extend(sm)
        source_parts.append("synthetic")

    if not states:
        raise ValueError(
            "No imitation data: provide --trajectories with logged episodes "
            "or enable synthetic mix (default)."
        )

    imitate_loss = policy.imitate(
        states, actions, masks, lr=0.15, epochs=imitate_epochs
    )

    controller = BahamRlController(policy=policy, greedy=False, fallback=True)
    total_eps = 0
    logged_trajs, logged_returns = (
        reinforce_batch_from_episodes(logged) if logged else ([], [])
    )

    for _ in range(rl_epochs):
        trajs = []
        returns = []
        # Prefer replaying logged real-agent episodes when available.
        if logged_trajs:
            for _j in range(episodes_per_epoch):
                idx = rng.randrange(len(logged_trajs))
                trajs.append(logged_trajs[idx])
                returns.append(logged_returns[idx])
                total_eps += 1
        if use_synthetic or not logged_trajs:
            n_synth = (
                episodes_per_epoch
                if not logged_trajs
                else max(1, episodes_per_epoch // 2)
            )
            for _j in range(n_synth):
                task = tasks[rng.randrange(len(tasks))]
                ep_regime = all_regimes[rng.randrange(len(all_regimes))]
                traj, ret, _success, _delayed, _tokens = run_episode(
                    task, controller, ep_regime, explore=True, rng=rng
                )
                returns.append([ret] * len(traj))
                trajs.append(traj)
                total_eps += 1
        policy.reinforce_update(trajs, returns, lr=0.04)

    policy.save(out)
    eval_ctrl = BahamRlController(policy=policy, greedy=True, fallback=True)
    eval_s: list[float] = []
    eval_d: list[float] = []
    eval_t: list[float] = []
    eval_r: list[float] = []
    for task in tasks[: min(8, len(tasks))]:
        _, ret, s, d, t = run_episode(task, eval_ctrl, regime, explore=False, rng=rng)
        eval_s.append(s)
        eval_d.append(d)
        eval_t.append(t)
        eval_r.append(ret)

    logged_steps = sum(len(ep.steps) for ep in logged)
    logged_run_ids = [ep.run_id for ep in logged]
    result = TrainResult(
        checkpoint=str(out),
        manifest=str(default_manifest_path(out)),
        imitate_loss=round(imitate_loss, 6),
        episodes=total_eps,
        mean_return=round(sum(eval_r) / max(1, len(eval_r)), 6),
        mean_success=round(sum(eval_s) / max(1, len(eval_s)), 6),
        mean_delayed_recall=round(sum(eval_d) / max(1, len(eval_d)), 6),
        mean_tokens=round(sum(eval_t) / max(1, len(eval_t)), 6),
        logged_episodes=len(logged),
        source="+".join(source_parts) if source_parts else "none",
        auto_loaded_trajectories=auto_loaded_trajectories,
        trajectory_path=str(traj_path) if traj_path else None,
        logged_steps=logged_steps,
        imitation_examples=len(states),
        synthetic_tasks=len(tasks) if use_synthetic else 0,
    )
    _write_training_manifest(
        path=default_manifest_path(out),
        result=result,
        seed=seed,
        regime=regime,
        n_tasks=n_tasks,
        imitate_epochs=imitate_epochs,
        rl_epochs=rl_epochs,
        episodes_per_epoch=episodes_per_epoch,
        mix_synthetic=mix_synthetic,
        trajectory_source=trajectory_source,
        trajectory_path=traj_path,
        logged_run_ids=logged_run_ids,
    )
    return result
