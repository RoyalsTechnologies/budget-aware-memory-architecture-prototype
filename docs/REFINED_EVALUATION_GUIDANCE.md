# Refined Evaluation Guidance

## What was refined

The first prototype was a useful smoke test, but it was too small for thesis evidence. The refined version improves the evaluation in four ways:

1. **Expanded task suite:** increased from 3 tasks to 9 tasks across information synthesis, planning/workflow, and adversarial memory.
2. **More realistic stress conditions:** added clean, noisy, stale, conflicting, and poisoned-memory cases.
3. **Fairer evaluation logic:** all architectures now receive the same task-phase query; BA-HAM no longer receives extra oracle keywords.
4. **Corrected success scoring:** final success is computed from final retrieved memory context, not from facts accumulated invisibly across steps.
5. **Refined budget thresholds:** strict, balanced, and generous regimes now use more plausible retrieval and context limits.
6. **Added ablation modes:** semantic memory, plan cache, archive, and controller can be removed for marginal-contribution analysis.

## Current baseline results

Command:

```bash
PYTHONPATH=src python3 -m baham.cli run --out outputs/refined_baseline
```

Aggregate results from `outputs/refined_baseline/summary.csv`:

| Architecture | Mean success | Mean cost | Mean robustness | Mean cost-normalized success |
|---|---:|---:|---:|---:|
| no_memory | 0.000 | 77.3 | 0.000 | 0.000000 |
| full_context | 1.000 | 306.4 | 0.896 | 0.003406 |
| fixed_rag | 0.978 | 254.7 | 0.922 | 0.004021 |
| summary_only | 0.985 | 233.2 | 0.882 | 0.004415 |
| baham | 0.744 | 167.3 | 0.738 | 0.004490 |

## Interpretation

The refined prototype now shows a more academically plausible tradeoff:

- Full-context and fixed-RAG achieve high task success but at higher cost.
- Summary-only remains strong in this deterministic synthetic suite but loses some robustness under stress.
- BA-HAM uses substantially fewer tokens than full-context and fixed-RAG and currently has the strongest mean cost-normalized success, but lower raw success.

This is useful for thesis framing because it supports a nuanced claim: **budget-aware memory may improve quality-cost efficiency, but aggressive budget control can reduce raw task success if thresholds are too strict or retrieval is under-selected.**

## Ablation results

Command:

```bash
PYTHONPATH=src python3 -m baham.cli run --ablations --out outputs/refined_with_ablations
```

Current ablation summary:

| Architecture | Mean success | Mean cost | Mean cost-normalized success |
|---|---:|---:|---:|
| baham | 0.744 | 167.3 | 0.004490 |
| baham_no_semantic | 0.681 | 163.0 | 0.004132 |
| baham_no_plan_cache | 0.744 | 166.6 | 0.004522 |
| baham_no_archive | 0.744 | 167.3 | 0.004490 |
| baham_no_controller | 0.959 | 243.5 | 0.004218 |

## Interpretation of ablations

- Removing semantic memory reduces success, suggesting semantic abstraction is currently useful.
- Removing the controller increases raw success but raises cost, which supports the controller's role as a cost-control mechanism.
- Plan-cache and archive ablations currently have little effect, which means the task suite still needs stronger tasks that specifically require procedural reuse and archival reconstruction.

## Thesis-use status

These results are now suitable as **pilot evidence**, not final thesis evidence. They can support Chapter Four and guide Chapter Five, but before final submission the following should still be improved:

1. Add more plan-cache-dependent tasks.
2. Add stronger archive-reconstruction tasks where early evidence is pushed out of active context.
3. Add repeated runs or task variants to support confidence intervals.
4. Replace lexical retrieval with optional embedding retrieval or reranking.
5. Use tokenizer-accurate cost estimation.
6. Add plots: quality-cost Pareto frontier and per-stress-condition robustness.

## Recommended thesis claim at this stage

A defensible claim is:

> Pilot results suggest that BA-HAM improves cost-normalized performance relative to full-context and fixed-retrieval baselines, although this improvement is achieved by trading off some raw task success under strict budget control. Ablation analysis indicates that semantic abstraction contributes to BA-HAM performance, while further task refinement is required to evaluate plan-cache and archival-memory contributions robustly.
