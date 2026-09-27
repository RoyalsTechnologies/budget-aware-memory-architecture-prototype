# Publication Contribution Claims

## One-Sentence Contribution

**BA-HAM** shows that long-horizon agent memory should be treated as **budgeted hierarchical control**: a five-tier store governed by an explicit controller (interpretable utility twin and/or learned discrete policy) improves the success–delayed-recall–token trade-off versus HiAgent and Agentic Plan Caching under shared evaluation protocols.

## Three Core Contributions

1. **Architecture:** Hierarchical working / episodic / semantic / plan-cache / archive memory that separates procedural reuse from factual delayed recall.

2. **Budget-Aware Control:** Dual controller over the same tiers—(a) formal utility ranking with safety/relevance gates (`baham_utility`), (b) learned discrete route×k×maintenance policy (`baham`) with utility fallback and hard index/archive constraints. On the held-out delayed-recall store protocol the two match at a quality ceiling (1.00/1.00, 19.4 vs 21.8 tokens); the policy fires on the final recall step and falls back mid-horizon.

3. **Evaluation Framework:** Focused SOTA comparison (HiAgent, APC) plus mechanism ablations, delayed-recall and cost-normalized metrics, and reproducible dashboard/CLI artifacts—including a completed live forex agent bridge. A coding-agent path is implemented on the same seam; it is not a reported evaluation.

## Claim Ladder

### Conservative Claim (always safe)

BA-HAM provides a reproducible architecture and evaluation protocol for studying quality–cost–robustness trade-offs in long-horizon agent memory under explicit budget regimes.

### Moderate Claim (supported by current evidence)

Under the controlled SOTA vs. BA-HAM protocol, budgeted hierarchical control achieves a better success–recall–cost operating point than HiAgent and substantially better factual delayed recall than APC, with ~62% lower mean tokens than HiAgent at matched/high quality.

### Strong Claim (only after further experiments)

Across held-out tasks, public agent benchmarks, and model families, a learned BA-HAM controller consistently improves the Pareto frontier relative to both its utility twin and flat learned (non-hierarchical) controllers.

## What Not to Claim

Avoid claiming that:

- BA-HAM invents hierarchical or cognitive memory tiers.
- BA-HAM “solves” the memory trilemma in an absolute sense.
- Near-100% synthetic scores generalize to all production agents.
- The current linear REINFORCE policy is a novel deep-RL algorithm.
- APC is useless in general (it is weak on *factual delayed recall*, not on all procedural tasks).
- Token-normalized utility equals real provider billing without qualification.

## Best Publication / Defense Framing

Frame as a **systems-and-evaluation** contribution:

> We identify budget-blindness in structured agent memory as an under-specified problem, propose BA-HAM as a concrete hierarchical store with dual budget-aware controllers, and provide a reproducible protocol showing improved quality–cost trade-offs versus Budgeted Retrieval, HiAgent, and APC.

This is stronger than claiming only a new learning algorithm or only a new taxonomy.
