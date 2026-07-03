# Publication Strengthening Plan

## Working Research Title

**Budget-Aware Memory Architectures for Long-Horizon Agentic Systems**

The implemented artifact remains **BA-HAM: Budget-Aware Hierarchical Agent Memory**. BA-HAM is the proposed architecture evaluated within the broader research topic; it should not replace the thesis title.

## Main Contribution

This research contributes a **budget-aware hierarchical memory architecture for long-horizon agentic systems**. The key idea is that agent memory should not merely retrieve more context, summarize history, or retain all past interactions. Instead, long-horizon agents need a memory controller that decides **what to retain, abstract, compress, retrieve, and ignore under explicit computational budget constraints**.

The proposed BA-HAM architecture contributes:

1. **A budget-aware memory-control framework** that treats memory use as an optimization problem balancing task success, recall, robustness, latency, and token/context cost.
2. **A hierarchical memory design** combining working memory, episodic memory, semantic memory, plan-cache memory, and compressed archival memory.
3. **A comparative evaluation protocol** for long-horizon agent memory under strict, balanced, and generous budget regimes.
4. **A cost-quality evidence model** using success, delayed recall, retrieval precision, useful-memory ratio, redundant-context ratio, robustness, and cost-normalized success.
5. **A reproducible prototype and dashboard** that allow experiment outputs to be inspected, compared, and extended.

## Publication Readiness Verdict

Current status: **promising pilot study, not yet full publication-grade evidence**.

The prototype is valuable because it already shows a plausible quality-cost tradeoff: BA-HAM reduces memory cost while preserving substantial long-horizon recall. However, for publication, the work needs stronger empirical grounding and sharper positioning against existing memory approaches.

## Defensible Claim Today

A safe current claim is:

> Pilot results suggest that budget-aware hierarchical memory can improve cost-normalized long-horizon agent performance relative to full-context and fixed-retrieval baselines, although aggressive budget control may reduce raw task success. The results support BA-HAM as a promising architecture for quality-cost efficient agent memory, but further evaluation is required before making broad generalization claims.

## Stronger Target Claim After Strengthening

The target publication claim should be:

> Across long-horizon agentic tasks and multiple budget regimes, BA-HAM achieves a superior quality-cost tradeoff compared with no-memory, full-context, fixed-RAG, and summary-only baselines, while preserving delayed recall and robustness under noisy, stale, conflicting, and poisoned memory conditions. Ablation results show that semantic abstraction and budget control are key contributors to this efficiency.

## What Must Be Strengthened

### 1. Novelty and Positioning

Clarify that BA-HAM differs from:

- **Full-context agents:** retain everything but scale poorly with context cost.
- **Fixed-RAG agents:** retrieve from memory but do not adapt retrieval depth to budget regime or memory value.
- **Summary-only memory:** compresses history but may lose provenance, task-specific details, and adversarial distinctions.
- **Generic agent memory systems:** often provide memory mechanisms without explicit budget-aware control.

The novelty is the **explicit budget-aware controller over multiple memory tiers**.

### 2. Evaluation Design

Publication-grade evaluation should add:

- More long-horizon tasks, ideally 30-step, 50-step, and 100-step variants.
- More task families: planning, information synthesis, tool-use simulation, adversarial memory, preference retention, and delayed constraint recall.
- Repeated randomized task variants or seeds.
- Confidence intervals and effect sizes.
- Per-budget-regime analysis rather than only aggregate averages.
- Per-stress-condition analysis.
- Pareto frontier plots for success versus cost.

### 3. Cost Model

Current word-count cost is acceptable for pilot analysis but weak for publication. Add:

- tokenizer-based token estimates;
- context-window occupancy;
- retrieval-call cost;
- compression cost;
- optional latency model;
- cost-normalized success with sensitivity analysis.

### 4. Retrieval Model

Current lexical retrieval should be supplemented with:

- optional embedding retrieval;
- hybrid lexical + embedding retrieval;
- reranking;
- provenance-aware filtering;
- poisoned-memory quarantine.

The publication should report both deterministic lexical pilot results and stronger retrieval variants.

### 5. Ablation Design

The current ablations are useful but under-pressure plan-cache and archive tiers. Add task families where each tier is necessary:

- **No semantic memory:** should fail abstraction-transfer tasks.
- **No plan cache:** should fail repeated procedural workflow tasks.
- **No archive:** should fail very long delayed-recall tasks after active-memory eviction.
- **No controller:** should preserve recall but spend substantially more.

### 6. Reproducibility Package

Publication package should include:

- Dockerized dashboard and API;
- fixed experiment scripts;
- versioned output folders;
- exported CSV/JSON summaries;
- generated figures;
- experiment manifest with task counts, architectures, budget regimes, and seeds.

## Proposed Publication Experiments

### Experiment 1: Baseline Quality-Cost Comparison

**Question:** Does BA-HAM improve cost-normalized performance compared with common memory baselines?

Architectures:

- no-memory
- full-context
- fixed-RAG
- summary-only
- BA-HAM

Metrics:

- success
- delayed recall
- token cost
- cost-normalized success
- retrieval precision
- useful-memory ratio
- redundant-context ratio

### Experiment 2: Budget-Regime Sensitivity

**Question:** How does each architecture behave under strict, balanced, and generous budgets?

Expected outcome:

- Full-context remains high-success but high-cost.
- No-memory fails delayed recall.
- Fixed-RAG and summary-only perform well but are less adaptive.
- BA-HAM shows strongest efficiency under constrained budgets.

### Experiment 3: Long-Horizon Recall Stress Test

**Question:** Can BA-HAM preserve early task-critical information over extended horizons?

Add task lengths:

- 10 steps
- 15 steps
- 30 steps
- 50 steps
- 100 steps

Metrics:

- delayed recall success
- cost growth rate
- context redundancy
- archive recovery rate

### Experiment 4: Robustness Under Memory Contamination

**Question:** Does budget-aware hierarchical memory improve robustness under noisy, stale, conflicting, or poisoned memory?

Stress conditions:

- clean
- noisy
- stale
- conflicting
- poisoned

Metrics:

- robustness
- poisoned-memory inclusion rate
- trusted-evidence recall
- provenance preservation

### Experiment 5: BA-HAM Ablation Study

**Question:** Which BA-HAM components matter most?

Ablations:

- BA-HAM without semantic memory
- BA-HAM without plan cache
- BA-HAM without archive
- BA-HAM without budget controller

Expected contribution:

- semantic memory improves abstraction and transfer;
- plan cache improves repeated workflows;
- archive improves very long delayed recall;
- budget controller lowers cost but may trade off raw success.

## Recommended Paper Structure

1. **Introduction**
   - Long-horizon agents face memory-cost pressure.
   - Existing approaches over-retain, under-select, or compress without sufficient control.
   - Present BA-HAM and contributions.

2. **Related Work**
   - Agent memory systems.
   - RAG and retrieval-augmented agents.
   - Long-context LLMs.
   - Summarization memory.
   - Memory compression and forgetting.
   - Cost-aware inference and adaptive computation.

3. **Method: BA-HAM**
   - Memory tiers.
   - Budget controller.
   - Utility function.
   - Retrieval, retention, compression, and quarantine policies.

4. **Experimental Design**
   - Tasks.
   - Baselines.
   - Budget regimes.
   - Metrics.
   - Reproducibility setup.

5. **Results**
   - Aggregate results.
   - Budget-regime comparison.
   - Long-horizon delayed recall.
   - Robustness.
   - Ablations.
   - Pareto frontier.

6. **Discussion**
   - Quality-cost tradeoff.
   - Failure modes.
   - Generalization limits.
   - Practical implications.

7. **Threats to Validity**
   - Synthetic tasks.
   - deterministic scoring.
   - retrieval model limitations.
   - tokenizer/cost approximation.
   - missing real LLM/tool-use evaluation.

8. **Conclusion**
   - BA-HAM as a budget-aware memory architecture for long-horizon agents.

## Immediate Engineering Tasks

1. Add tokenizer-aware cost estimation.
2. Add seeded task variants and repeated runs.
3. Add publication analysis script for aggregate tables, confidence intervals, and Pareto data.
4. Add stronger archive and plan-cache stress tasks.
5. Add optional embedding retrieval backend.
6. Export publication-ready figures from the dashboard or Python scripts.

## Bottom Line

The research has a publishable direction, but the present evidence should be framed as **pilot evidence**. To become publication-ready, the strongest next move is to turn BA-HAM from a deterministic prototype into a reproducible benchmark-style evaluation with stronger task diversity, repeated trials, tokenizer-based costing, ablations that clearly isolate each memory tier, and publication-quality statistical reporting.
