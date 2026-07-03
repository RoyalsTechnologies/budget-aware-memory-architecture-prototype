# Publication Upgrade Log

## Completed Upgrades

### 1. Tokenizer-Aware Cost Estimation

Added `src/baham/costing.py`.

- Uses `tiktoken` with `cl100k_base` when available.
- Falls back to a punctuation-aware token approximation when `tiktoken` is absent.
- Replaced simple whitespace word counting in memory items and query-cost accounting.

### 2. Repeated Seeded Task Variants

Added deterministic seeded variants through:

```bash
PYTHONPATH=src python3 -m baham.cli run --seeds 2 --out outputs/publication_long_seeded
```

The CLI now supports:

```bash
--seeds N
```

Each variant keeps required facts stable but perturbs distractors and task wording, enabling confidence intervals without nondeterministic model calls.

### 3. Stronger Archive and Plan-Cache Stress Tests

Added stronger long-horizon tasks:

- `long_horizon_plan_cache_18_step`
- `long_horizon_archive_pressure_30_step`

The archive-pressure task currently expands to 32 steps, increasing delayed-recall/context-pressure evidence beyond the earlier 10-, 12-, and 15-step tasks.

### 4. Confidence Intervals and Statistical Reporting

Added `src/baham/analysis.py`.

Every experiment now writes:

- `publication_analysis.json`
- `statistical_summary.csv`
- `pareto_frontier.csv`
- `pareto_success_cost.svg`
- `pareto_delayed_recall_cost.svg`

The statistical summary reports means and 95% confidence intervals by architecture and budget regime.

### 5. Pareto Frontier Export

The Pareto export identifies quality-cost efficient architectures using mean success and mean cost.

Publication-ready SVG plots are generated for:

- success vs. token cost;
- delayed recall vs. token cost;
- Pareto-efficient architecture markers.

### 6. Dashboard Preference

The Ant Design dashboard now prefers publication-oriented seeded runs when available:

1. `publication_ablations_seeded`
2. `publication_long_seeded`
3. `correctness_long`

## New Validation Runs

Commands run:

```bash
python3 -m py_compile src/baham/*.py src/baham/web/*.py
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -m baham.cli run --short-only --seeds 2 --out outputs/publication_smoke
PYTHONPATH=src python3 -m baham.cli run --seeds 2 --out outputs/publication_long_seeded
PYTHONPATH=src python3 -m baham.cli run --ablations --seeds 2 --out outputs/publication_ablations_seeded
```

Generated output checks:

| Output | Rows | Max steps | Seeds | Pareto rows | Statistical rows |
|---|---:|---:|---:|---:|---:|
| `outputs/publication_long_seeded` | 420 | 32 | 0, 1 | 5 | 15 |
| `outputs/publication_ablations_seeded` | 756 | 32 | 0, 1 | 9 | 27 |

## Current Publication-Grade Evidence Direction

The upgraded run preserves the core finding: BA-HAM has lower raw success than high-cost baselines but stronger cost-normalized efficiency. The ablation run also shows:

- removing semantic memory reduces performance;
- removing the controller increases raw success but increases cost;
- archive and plan-cache effects are now tested under stronger pressure, though still require careful interpretation.

## Remaining Publication Work

The next highest-value upgrade is optional embedding/hybrid retrieval. After that, the paper should include publication-ready figures generated from `pareto_frontier.csv` and `statistical_summary.csv`.
