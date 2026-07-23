"""Train the BA-HAM RL controller (imitation → REINFORCE) on synthetic tasks."""

from __future__ import annotations

import random
from dataclasses import dataclass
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
from .tasks import iter_training_tasks


@dataclass
class TrainResult:
    checkpoint: str
    imitate_loss: float
    episodes: int
    mean_return: float
    mean_success: float
    mean_delayed_recall: float
    mean_tokens: float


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
        items = apply_retrieve_action(
            agent.memory, action, query, budget, hybrid=False
        )
        items = pin_fact_index_on_recall(
            agent.memory, items, query, budget, k=action.k
        )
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
) -> TrainResult:
    """Imitate the utility heuristic, then fine-tune with REINFORCE."""
    regime = BudgetRegime(regime)
    out = out or default_checkpoint_path()
    rng = random.Random(seed)
    tasks = iter_training_tasks(n_tasks, seed=seed)
    policy = LinearSoftmaxPolicy.random(seed=seed)
    # Imitate thrifty expert labels across all budgets so strict does not
    # inherit a balanced-only "safe and heavy" policy.
    all_regimes = [
        BudgetRegime.STRICT,
        BudgetRegime.BALANCED,
        BudgetRegime.GENEROUS,
    ]
    states, actions, masks = collect_imitation_batch(
        tasks, regime=regime, regimes=all_regimes
    )
    imitate_loss = policy.imitate(
        states, actions, masks, lr=0.15, epochs=imitate_epochs
    )

    controller = BahamRlController(policy=policy, greedy=False, fallback=True)
    total_eps = 0
    mean_return = 0.0

    for _ in range(rl_epochs):
        trajs = []
        returns = []
        ep_rets = []
        for _j in range(episodes_per_epoch):
            task = tasks[rng.randrange(len(tasks))]
            ep_regime = all_regimes[rng.randrange(len(all_regimes))]
            traj, ret, _success, _delayed, _tokens = run_episode(
                task, controller, ep_regime, explore=True, rng=rng
            )
            returns.append([ret] * len(traj))
            trajs.append(traj)
            ep_rets.append(ret)
            total_eps += 1
        policy.reinforce_update(trajs, returns, lr=0.04)
        mean_return = sum(ep_rets) / len(ep_rets)

    policy.save(out)
    eval_ctrl = BahamRlController(policy=policy, greedy=True, fallback=True)
    eval_s: list[float] = []
    eval_d: list[float] = []
    eval_t: list[float] = []
    eval_r: list[float] = []
    for task in tasks[: min(8, len(tasks))]:
        _, ret, s, d, t = run_episode(
            task, eval_ctrl, regime, explore=False, rng=rng
        )
        eval_s.append(s)
        eval_d.append(d)
        eval_t.append(t)
        eval_r.append(ret)

    return TrainResult(
        checkpoint=str(out),
        imitate_loss=round(imitate_loss, 6),
        episodes=total_eps,
        mean_return=round(sum(eval_r) / max(1, len(eval_r)), 6),
        mean_success=round(sum(eval_s) / max(1, len(eval_s)), 6),
        mean_delayed_recall=round(sum(eval_d) / max(1, len(eval_d)), 6),
        mean_tokens=round(sum(eval_t) / max(1, len(eval_t)), 6),
    )
