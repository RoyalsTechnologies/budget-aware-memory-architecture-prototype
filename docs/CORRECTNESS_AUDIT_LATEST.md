# Latest Correctness Audit

## Date

2026-05-27

## Commands run

```bash
python3 -m py_compile src/baham/*.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m baham.cli run --short-only --out outputs/correctness_short
PYTHONPATH=src python3 -m baham.cli run --out outputs/correctness_long
PYTHONPATH=src python3 -m baham.cli run --ablations --out outputs/correctness_ablations
```

## Result

All syntax checks and unit tests passed.

## Output schema validation

The generated CSV files include the required fields:

- task_id
- architecture
- budget_regime
- stress
- horizon_steps
- delayed_recall_gap
- delayed_recall_success
- success
- token_cost
- retrieval_calls
- latency_ms
- retrieval_precision
- useful_memory_ratio
- redundant_context_ratio
- plan_consistency
- robustness
- cost_normalized_success

Expected row counts were verified:

| Output | Rows | Meaning |
|---|---:|---|
| outputs/correctness_short/summary.csv | 135 | 9 shorter tasks x 3 regimes x 5 baseline architectures |
| outputs/correctness_long/summary.csv | 180 | 12 tasks x 3 regimes x 5 baseline architectures |
| outputs/correctness_ablations/summary.csv | 324 | 12 tasks x 3 regimes x 9 architectures including ablations |

## Long-horizon validation

The full evaluation includes explicit long-horizon tasks:

- long_horizon_archive_15_step
- long_horizon_budget_controller_12_step
- long_horizon_poisoned_10_step

The maximum task length is 15 steps. The long-horizon run contains 45 rows from 10+ step tasks. The no-memory baseline has zero delayed-recall success on these tasks, confirming that final scoring requires retained/retrieved memory rather than hidden accumulation.

## Long-horizon aggregate results

| Architecture | Long-task success | Delayed recall success | Long-task mean cost |
|---|---:|---:|---:|
| no_memory | 0.000 | 0.000 | 219.0 |
| full_context | 1.000 | 1.000 | 1332.9 |
| fixed_rag | 1.000 | 1.000 | 822.2 |
| summary_only | 1.000 | 1.000 | 923.2 |
| baham | 0.922 | 0.889 | 620.7 |

## Fairness checks

- All baseline architectures receive the same task-phase query.
- BA-HAM does not receive extra oracle query keywords.
- Each task/regime cell contains exactly the five expected baseline architectures.
- Final success is computed from final retrieved memory context, not from invisible cumulative state.

## Important interpretation

The prototype is now structurally correct for pilot evaluation. It shows the intended long-horizon quality-cost tradeoff:

- Full-context, fixed-RAG, and summary-only achieve stronger raw long-horizon recall but spend more.
- BA-HAM spends substantially less and preserves high, though not perfect, delayed recall.
- This supports a pilot thesis claim about quality-cost efficiency, not a final universal claim that BA-HAM dominates all baselines.

## Remaining limitations

- Retrieval is lexical, not embedding-based.
- Token cost is word-count based, not tokenizer-accurate.
- The task suite is deterministic and synthetic.
- Unit coverage is still light; it validates execution, not every metric edge case.
- Plan-cache and archive ablations need more specialized task pressure before final thesis claims.
