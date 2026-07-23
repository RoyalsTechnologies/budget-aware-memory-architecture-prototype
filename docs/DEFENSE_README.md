# Thesis Defense Guide

Advisor-style review of **Budget-Aware Memory Architectures for Long-Horizon Agentic Systems** and the **BA-HAM** prototype. Use this for slides, committee responses, and publication framing.

Related artifacts:

- `THESIS_DRAFT.md` — full thesis draft (A+ claim framing)
- `docs/PUBLICATION_CONTRIBUTION_CLAIMS.md` — conservative / moderate / strong claims
- `docs/BENCHMARK_BASELINE_ALIGNMENT.md` — HiAgent / APC comparator alignment
- `docs/LONG_HORIZON_VALIDATION.md` — long-horizon validation notes

---

## Overall Verdict (Committee-Ready)

This is a **strong MS systems-and-evaluation thesis** when framed correctly:

> Long-horizon agent memory should be treated as **budgeted hierarchical control**. BA-HAM’s five-tier store + dual controller (utility twin / learned policy with hard constraints) improves the success–delayed-recall–token operating point versus HiAgent and APC under a shared protocol.

It is **not** a claim that you invented cognitive memory tiers, solved the trilemma absolutely, or introduced a new deep-RL algorithm. Those overclaims are what turn an A into a B.

**Primary baselines:** HiAgent · APC · BA-HAM (`baham`)  
**Ablations:** `baham_utility`, `baham_no_controller`, tier knockouts  
**External validity bridges:** long-horizon coding agent · forex agent

---

## 1. Core Intellectual Contribution

Most agent-memory work is heuristic: rolling summaries, fixed top-$k$, or prompt formatting sold as architecture.

This thesis makes a sharper CS claim:

> **Memory management under explicit budget regimes is a first-class control problem for long-horizon agents.**

### Why committees should accept this

1. **Clear gap:** HiAgent structures working memory but is budget-blind; APC caches plans but fails factual delayed recall.
2. **Mechanism-matched comparison:** You compare against the right SOTA cousins, not a strawman zoo.
3. **Dual controller science:** Utility twin is interpretable; RL asks learnability over the *same* action space; hard constraints protect delayed recall.
4. **Metrics that match the claim:** success, delayed recall, tokens, cost-normalized success, robustness—not accuracy alone.
5. **Reproducibility:** Docker dashboard, isolated runs, open `baham train-rl`.

---

## 2. Empirical Story You Can Defend

From `outputs/thesis_three_way_benchmark` (controlled protocol):

| Architecture | Mean Success | Mean Delayed Recall | Mean Token Cost | CNS | Pareto |
| :--- | ---: | ---: | ---: | ---: | :---: |
| **BA-HAM** | **1.0000** | **1.0000** | **473.07** | **0.00368146** | **Yes** |
| HiAgent | 0.9694 | 0.9722 | 1256.93 | 0.00136335 | No |
| APC | 0.0370 | 0.0370 | 238.15 | 0.00022862 | No |

**Defend like this:**

- BA-HAM’s win is **cost at matched/high quality** (~**62.4%** fewer tokens than HiAgent).
- Treat absolute 1.0 scores as **protocol ceilings**, not universal perfection.
- APC’s failure is on **factual delayed recall**, not a claim that plans are useless.

---

## 3. Research Questions (Memorize These)

- **RQ1:** Does budgeted hierarchical control beat HiAgent/APC on the Pareto trade-off?
- **RQ2:** Which BA-HAM parts are necessary (controller, index, plan-cache, archive)?
- **RQ3:** Can a learned discrete policy match/beat the utility twin without breaking hard constraints?
- **RQ4:** Does the controller seam transfer to tool-using coding/forex agents?

---

## 4. Likely Committee Questions

### Q1. Isn’t this just clever heuristics / IR ranking?

> The novelty is the *problem formulation and system*: explicit budget regimes over hierarchical procedural+factual memory, compared to mechanism-matched SOTA. The utility function is intentionally transparent (scientific interpretability). The learned controller tests whether the same action space is optimizable from data. We do not claim a new deep learning architecture.

### Q2. Why is synthetic success ~100%? Ceiling effects?

> Yes—the controlled simulator isolates memory logic and can saturate quality metrics. Our primary claim is therefore the **Pareto cost reduction at matched quality**, plus ablations and agent bridges. We explicitly discuss ceiling effects as a limitation.

### Q3. What is the RL contribution?

> RL is a **discrete controller over BA-HAM actions** (route × k × maintenance), trained by imitating the utility twin then REINFORCE, with hard fact-index and archive constraints. It is a systems learnability result, not a new RL algorithm. If it does not beat `baham_utility` on held-out tasks, the utility twin remains the primary interpretable controller—and that is still a valid thesis.

### Q4. Why only HiAgent and APC?

> They are the closest structured SOTA mechanisms: hierarchical working memory vs procedural caching. Auxiliary baselines (RAG, full-context) exist as ablations/internal checks; expanding the main table dilutes the claim.

### Q5. What must you *not* claim?

- Universal dominance over all memory systems  
- Production proof from the simulator alone  
- That APC is useless everywhere  
- That token utility ≡ dollar billing  
- That five tiers are a scientific invention  

---

## 5. Recommended Defense Slide Order

1. Problem: long-horizon cost, delayed recall, contamination  
2. Gap: HiAgent budget-blind; APC recall-weak  
3. RQs  
4. BA-HAM tiers + dual controller + hard constraints  
5. Protocol: budgets, metrics, HiAgent/APC  
6. Results: Pareto table + 62.4% cost story (humble on ceilings)  
7. Ablations: utility twin / no-controller / tiers  
8. Agents: coding + forex as external validity  
9. Limits + future work (held-out RL, public benchmarks)  
10. Reproducibility demo  

---

## 6. Quick Reproduction Commands

Long-horizon coding evaluation (primary live path):

```bash
PYTHONPATH=src python3 -m baham.cli coding-eval --out outputs/coding_eval
```

Train / refresh the learned controller:

```bash
PYTHONPATH=src python3 -m baham.cli train-rl --out outputs/rl/baham_policy.json
```

Force utility twin only:

```bash
# architecture=baham_utility  (CLI/agent runs)
# or BAHAM_RL_DISABLE=1
```

Dashboard:

```bash
docker compose up --build
```

Open `http://127.0.0.1:8044`.

---

## Bottom Line for an A+

**Safe A+ claim:**

> Budget-aware hierarchical memory control improves the quality–cost trade-off for long-horizon agents relative to HiAgent and APC, while preserving delayed recall under constrained budgets; a dual utility/learned controller over the same tiers makes the design both interpretable and extensible.

**What earns the “+”:** honest ceilings, clear RQs, mechanism ablations, dual-controller science, reproducible artifact—not louder adjectives.
