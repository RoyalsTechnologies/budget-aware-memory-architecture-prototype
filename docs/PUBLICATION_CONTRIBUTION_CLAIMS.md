# Publication Contribution Claims

## One-Sentence Contribution

This research introduces **BA-HAM**, a budget-aware hierarchical memory architecture that enables long-horizon agents to manage retrieval, retention, abstraction, compression, and recall under explicit computational budget constraints.

## Three Core Contributions

1. **Architecture:** A hierarchical memory design for agentic systems that separates working, episodic, semantic, plan-cache, and archival memory rather than treating memory as a single retrieval store.

2. **Budget-Aware Control:** A memory controller that selects memory actions according to a cost-quality utility model, allowing agents to trade off recall quality, robustness, latency, and token/context cost.

3. **Evaluation Framework:** A reproducible evaluation protocol comparing BA-HAM against no-memory, full-context, fixed-RAG, and summary-only baselines across budget regimes, long-horizon delayed-recall tasks, stress conditions, and ablations.

## Strong Abstract Draft

Long-horizon agentic systems must preserve task-relevant information across extended interactions, yet indiscriminate context retention increases computational cost and may expose agents to stale, noisy, or poisoned memory. Existing approaches such as full-context retention, fixed retrieval-augmented generation, and summary-only memory provide partial solutions but often lack explicit control over memory use under constrained budgets. This study proposes **BA-HAM: Budget-Aware Hierarchical Agent Memory**, a memory architecture that organizes agent memory into working, episodic, semantic, plan-cache, and compressed archival tiers governed by a budget-aware controller. The controller selects memory actions by balancing expected task utility against token, latency, redundancy, and risk costs. A deterministic prototype evaluates BA-HAM against no-memory, full-context, fixed-RAG, and summary-only baselines across strict, balanced, and generous budget regimes using long-horizon synthesis, planning, and adversarial-memory tasks. Pilot results indicate that BA-HAM can improve cost-normalized performance while preserving substantial delayed recall, although aggressive budget control may reduce raw success relative to high-cost baselines. These findings suggest that budget-aware memory control is a promising design principle for scalable long-horizon agents and motivate further evaluation with tokenizer-accurate costing, randomized task variants, and real LLM-based agent workloads.

## Claim Ladder

### Conservative Claim

BA-HAM provides a reproducible prototype and evaluation framework for studying quality-cost tradeoffs in long-horizon agent memory.

### Moderate Claim

Pilot results suggest that BA-HAM improves cost-normalized long-horizon memory performance relative to full-context and fixed-retrieval baselines under constrained budgets.

### Strong Claim, Only After Further Experiments

Across diverse long-horizon tasks and budget regimes, BA-HAM achieves a superior Pareto tradeoff between task success and memory cost while maintaining delayed recall and robustness under noisy, stale, conflicting, and poisoned memory conditions.

## What Not to Claim Yet

Avoid claiming that:

- BA-HAM universally outperforms all memory architectures.
- BA-HAM has been validated on real-world production agents.
- The current synthetic benchmark proves general agent-memory superiority.
- The current word-count cost model equals real token/API cost.
- Plan-cache and archive tiers are fully validated by current ablations.

## Best Publication Framing

The paper should be framed as a **systems-and-evaluation contribution**:

> We identify budget-aware memory control as an under-specified problem in long-horizon agents, propose BA-HAM as a concrete architecture, and provide a reproducible prototype and benchmark protocol showing how memory quality, recall, robustness, and cost can be evaluated jointly.

This framing is stronger than claiming only a new algorithm, because the research contributes both an architecture and an evaluation lens.
