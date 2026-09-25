# Thesis Defense Guide

Advisor-style review of **Budget-Aware Memory Architectures for Long-Horizon Agentic Systems** and the **BA-HAM** prototype. Use this for slides, committee responses, and publication framing.

Related artifacts:

- `THESIS_DRAFT.md` — full thesis draft (committee-ready claim framing)
- `docs/PUBLICATION_CONTRIBUTION_CLAIMS.md` — conservative / moderate / strong claims
- `docs/BENCHMARK_BASELINE_ALIGNMENT.md` — HiAgent / APC comparator alignment
- `docs/LONG_HORIZON_VALIDATION.md` — long-horizon validation notes

---

## Overall Verdict (Committee-Ready)

This is a **strong MS systems-and-evaluation thesis** when framed correctly:

> Long-horizon agent memory should be treated as **budgeted hierarchical control**. BA-HAM’s five-tier store + dual controller (utility twin / learned policy with hard constraints) improves the success–delayed-recall–token operating point versus Budgeted Retrieval, HiAgent, and APC under a shared protocol.

It is **not** a claim that you invented cognitive memory tiers, solved the trilemma absolutely, or introduced a new deep-RL algorithm. Those overclaims are what turn an A into a B.

**Primary comparison:** BA-HAM (`baham`) vs Budgeted Retrieval (`fixed_rag`) · HiAgent · APC
**Ablations:** `baham_utility`, `baham_no_controller`, tier knockouts
**External validity bridges:** long-horizon coding agent · forex agent

---

## 1. Core Intellectual Contribution

Most agent-memory work is heuristic: rolling summaries, fixed top-$k$, or prompt formatting sold as architecture.

This thesis makes a sharper CS claim:

> **Memory management under explicit budget regimes is a first-class control problem for long-horizon agents.**

### Why committees should accept this

1. **Clear gap:** Budgeted Retrieval enforces a simple retrieval/context cap but lacks hierarchical control; HiAgent structures working memory but is budget-blind; APC caches plans but fails factual delayed recall.
2. **Mechanism-matched comparison:** You compare against a simple budget-aware retriever and the closest structured SOTA cousins, not a strawman zoo.
3. **Dual controller science:** Utility twin is interpretable; RL asks learnability over the *same* action space; hard constraints protect delayed recall.
4. **Metrics that match the claim:** success, delayed recall, tokens, cost-normalized success, robustness—not accuracy alone.
5. **Reproducibility:** Docker dashboard, isolated runs, open `baham train-rl`.

---

## 2. Empirical Story You Can Defend

**Primary result** is the live MetaTrader 5 run (`step50_live`), not the simulator.

| Architecture | Success | Delayed Recall | Tokens | Steps | CNS |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **BA-HAM** | **1.00** | **1.00** | **10,430** | **7** | **0.000096** |
| Budgeted Retrieval | 1.00 | 1.00 | 20,504 | 8 | 0.000049 |
| HiAgent | 1.00 | 1.00 | 27,763 | 10 | 0.000036 |
| APC | 1.00 | 1.00 | 27,862 | 10 | 0.000036 |

Quality is matched. The claim is token cost. The 18-task simulator is a supporting mechanism check only. Document QA is not a thesis goal.

**To strengthen N / RQ3**, run the defense forex protocol (two tasks, five architectures including `baham_utility`, two repeat runs, balanced budget):

```bash
bash scripts/run_defense_forex_eval.sh
```

Requires `.env` LLM credentials and a healthy `siliconmt5` container. Live LLM repeats are not deterministic; `--seeds` labels independent runs.

**Defend like this:**

- BA-HAM’s win is **cost at matched/high quality** (~**62.4%** fewer tokens than HiAgent).
- Treat absolute 1.0 scores as **protocol ceilings**, not universal perfection.
- APC’s failure is on **factual delayed recall**, not a claim that plans are useless.

---

## 3. Research Questions (Memorize These)

- **RQ1:** Does budgeted hierarchical control beat Budgeted Retrieval, HiAgent, and APC on the Pareto trade-off?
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

### Q4. Why include Budgeted Retrieval, HiAgent, and APC?

> They isolate three alternative explanations: fixed top-k retrieval under a budget, hierarchical working-memory organization, and procedural plan caching. Budgeted Retrieval tests whether BA-HAM is only winning because it caps context; HiAgent and APC test the closest structured SOTA mechanisms.

### Q5. What must you *not* claim?

- Universal dominance over all memory systems
- Production proof from the simulator alone
- That APC is useless everywhere
- That token utility ≡ dollar billing
- That five tiers are a scientific invention

---

## 5. Recommended Defense Slide Order

1. Problem: long-horizon cost, delayed recall, contamination
2. Gap: fixed retrieval has no controller; HiAgent budget-blind; APC recall-weak
3. RQs
4. BA-HAM tiers + dual controller + hard constraints
5. Protocol: budgets, metrics, Budgeted Retrieval/HiAgent/APC
6. Results: Pareto table + 62.4% cost story (humble on ceilings)
7. Ablations: utility twin / no-controller / tiers
8. Agents: coding + forex as external validity
9. Limits + future work (held-out RL, public benchmarks)
10. Reproducibility demo

---

## 6. Long-Horizon Training Protocol (Maintain This)

**Main checkpoint recipe** (do not replace with smoke-only 1000-step runs):

```bash
PYTHONPATH=src python3 -m baham.cli train-rl \
  --horizons 16,100,1000 \
  --n-tasks 12 \
  --imitate-epochs 15 \
  --rl-epochs 10 \
  --episodes-per-epoch 8 \
  --out outputs/rl/baham_policy.json
```

**Stress table** (report separately from forex): horizons **8 / 100 / 1000** on delayed-recall vs Budgeted Retrieval (`fixed_rag`), HiAgent, APC, `baham`, `baham_utility`. Artifact: `outputs/rl/long_horizon_eval.json`.

Held-out results with the current main checkpoint:

| Horizon | BA-HAM recall | BA-HAM tokens | HiAgent tokens | APC recall |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 1.0 | ~29 | ~730 | 0.0 |
| 100 | 1.0 | ~37 | ~9.3k | 0.0 |
| 1000 | 1.0 | ~37 | ~95k | 0.0 |

**Defense line:** stress-test the controller at \(10^3\)-step delayed recall; live forex remains a shorter external-validity bridge (optimize forex tokens via early finish / empty-retrieve omit, not by claiming synthetic memory thrift alone).

Offline twin+hindsight labels (optional mix):

```bash
PYTHONPATH=src python3 -m baham.cli label-offline --runs outputs/agent_runs --out outputs/rl/trajectories
```

---

## 7. Quick Reproduction Commands

Long-horizon coding evaluation (primary live path):

```bash
PYTHONPATH=src python3 -m baham.cli coding-eval --out outputs/coding_eval
```

Train / refresh the learned controller (mixed horizons — preferred):

```bash
PYTHONPATH=src python3 -m baham.cli train-rl \
  --horizons 16,100,1000 \
  --out outputs/rl/baham_policy.json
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

## Bottom Line for a Distinction-Level Defense

**Safe top-grade claim:**

> Budget-aware hierarchical memory control improves the quality–cost trade-off for long-horizon agents relative to Budgeted Retrieval, HiAgent, and APC, while preserving delayed recall under constrained budgets; a dual utility/learned controller over the same tiers makes the design both interpretable and extensible.

**What earns the “+”:** honest ceilings, clear RQs, mechanism ablations, dual-controller science, reproducible artifact—not louder adjectives.


## Cross-Domain Publication-Readiness Matrix

The artifact now supports the examiner-requested expansion beyond a single run:

```bash
PYTHONPATH=src python3 -m baham.cli publication-eval \
  --out outputs/publication_eval \
  --seeds 0,1,2,3,4 \
  --budget-regime balanced
```

This runs the benchmark architecture set on forex and coding/app-building tasks, records repeated-seed rows, and writes aggregate means, sample standard deviations, and 95% confidence-interval half-widths. Full execution still requires live LLM/MT5 resources, but the protocol is implemented rather than merely proposed.


## Full-Universe Forex Stress Task

The codebase supports a 126-pair RSI workflow in `data/tasks/forex_126_rsi_trade.jsonl`. The task calls `analyze_pairs_and_trade` with `instruments=all`, `max_pairs=126`, `order_mode=best_signal`, and `max_units=1`. This analyzes the currency-pair universe and places exactly one capped order on the strongest RSI signal when live orders are explicitly enabled.

Defense-safe wording: this strengthens long-horizon memory stress because the agent must compress many pair-level observations, preserve early account facts, select one trade, and report open risk. It does not prove trading profitability.
