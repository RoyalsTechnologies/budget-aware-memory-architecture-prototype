# Long-Horizon Validation

## What makes the prototype long-horizon

The prototype now includes explicit long-horizon tasks rather than merely labeling tasks as long. Long-horizon pressure is created through:

1. **Task length:** explicit 10-, 12-, and 15-step tasks are included by default.
2. **Delayed recall:** facts introduced in early steps are required in the final deliverable many steps later.
3. **Distractor accumulation:** noisy, irrelevant, stale, and poisoned observations appear between useful facts.
4. **Memory pressure:** strict, balanced, and generous budget regimes limit retrieval count and context size.
5. **Final memory-based scoring:** success is computed from final retrieved context, so the system must actually retain and retrieve prior evidence.

## New metrics

Each run now records:

- `horizon_steps`: number of steps in the task.
- `delayed_recall_gap`: distance between the first required fact and final evaluation.
- `delayed_recall_success`: proportion of first-step facts recovered at final evaluation.

These metrics make long-horizon behavior measurable.

## Commands

Run the full evaluation, including long-horizon tasks:

```bash
PYTHONPATH=src python3 -m baham.cli run --out outputs/long_horizon_eval
```

Run only the shorter pilot tasks:

```bash
PYTHONPATH=src python3 -m baham.cli run --short-only --out outputs/short_pilot
```

Run long-horizon evaluation with BA-HAM ablations:

```bash
PYTHONPATH=src python3 -m baham.cli run --ablations --out outputs/long_horizon_ablations
```

## Current long-horizon check

The latest run produced:

- 180 total rows.
- Maximum task length: 15 steps.
- Minimum task length: 3 steps.
- 45 rows from explicit 10+ step long-horizon tasks.

Long-task aggregate results:

| Architecture | Long-task success | Delayed recall success | Long-task mean cost |
|---|---:|---:|---:|
| no_memory | 0.000 | 0.000 | 219.0 |
| full_context | 1.000 | 1.000 | 1332.9 |
| fixed_rag | 1.000 | 1.000 | 822.2 |
| summary_only | 1.000 | 1.000 | 923.2 |
| baham | 0.922 | 0.889 | 620.7 |

## Interpretation

The agent is now meaningfully long-horizon. BA-HAM does not simply optimize short tasks; it is evaluated on extended workflows where early information must be recovered after many intervening steps. Current results show the expected tradeoff: BA-HAM uses fewer resources than full-context, fixed-RAG, and summary-only strategies on long tasks, but it sacrifices some delayed-recall success under budget control.

This is suitable as pilot evidence for the thesis, especially for discussing quality-cost tradeoffs in long-horizon memory management.
