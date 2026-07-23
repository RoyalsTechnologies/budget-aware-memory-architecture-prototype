"""Synthetic delayed-recall tasks for BA-HAM RL training (no LLM required)."""

from __future__ import annotations

import random

from ..models import Task, TaskStep


def make_delayed_recall_task(
    *,
    task_id: str,
    horizon: int = 12,
    n_early_facts: int = 2,
    seed: int = 0,
) -> Task:
    """Build a long-horizon task whose final query must recover early facts."""
    rng = random.Random(seed)
    steps: list[TaskStep] = []
    early: list[str] = []
    for i in range(horizon):
        if i < n_early_facts:
            fact = f"early_fact_{i}_{seed}"
            early.append(fact)
            facts = [fact]
        else:
            facts = [f"noise_{i}_{rng.randint(0, 999)}"]
        steps.append(
            TaskStep(
                need=f"step {i}",
                required_facts=facts,
                observable_text=f"step {i}. Evidence observed: {', '.join(facts)}.",
            )
        )
    return Task(
        id=task_id,
        task_type="synthesis",
        horizon="long",
        stress="clean",
        # Keep mid-horizon description free of recall cues so the controller
        # does not treat every step as an expensive final-recall pack.
        description="Complete the multi-step synthesis workflow.",
        steps=steps,
        final_required=early,
        seed=seed,
        final_query="recover early facts for the final deliverable",
    )


def iter_training_tasks(
    n: int = 32,
    *,
    horizons: tuple[int, ...] = (8, 12, 16),
    seed: int = 0,
) -> list[Task]:
    tasks: list[Task] = []
    for i in range(n):
        h = horizons[i % len(horizons)]
        tasks.append(
            make_delayed_recall_task(
                task_id=f"rl_train_{i:03d}",
                horizon=h,
                n_early_facts=2,
                seed=seed + i,
            )
        )
    return tasks
