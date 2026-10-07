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

> Long-horizon agent memory should be treated as **budgeted hierarchical control**. On a ten-seed store matrix, BA-HAM’s five-tier store + dual controller improves the quality–cost trade-off versus Budgeted Retrieval and full-context without dominating raw success. A live MT5 run shows the same seam works; it does not yet rank quality.

It is **not** a claim that you invented cognitive memory tiers, solved the trilemma absolutely, or introduced a new deep-RL algorithm. Those overclaims are what turn an A into a B.

**Primary comparison:** BA-HAM (`baham`) vs Budgeted Retrieval (`fixed_rag`) · HiAgent · APC
**Ablations:** `baham_utility`, `baham_no_controller`, tier knockouts
**External validity shown:** live forex agent. Coding agent is implemented on the same seam; no coding table is reported.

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

**Statistical result** is the ten-seed store matrix (quality and cost both move). `step50_live` is a live protocol check at a quality ceiling.

On the seed-10 matrix, hybrid BA-HAM has mean success **0.96** and delayed recall **0.98** at **150** tokens; full-context keeps success **1.00** at **953** tokens. That is a quality–cost trade-off (an 84% token reduction), not raw-success dominance.

`step50_live` (one matched pass): every architecture scores success and delayed recall **1.00**. Token counts on that pass were 10,430 / 20,504 / 27,763 / 27,862 in 7 / 8 / 10 / 10 steps (about 1,490 / 2,563 / 2,776 / 2,786 tokens per step). The 50-step number is a safety cap. The task is one account read plus one EUR_USD analysis. **Do not call this run long-horizon.** The `long_horizon` flag on the task only selects the multi-phase prompt. Long-horizon length in the reported results is the store matrix (up to 32 steps). Designed longer live catalog is experiment `T1_T18` (eighteen portfolio-manager tasks); a matched table for it is unrun. Total tokens mix fewer calls with cheaper calls; tokens/step still favors BA-HAM, so the gap is not only early finish. Those numbers are a point estimate, not a finding. The completed artifact does not record the model; later runs write `manifest.json` (model, temperature 0, tokenizer, prompt hash, seeds) and a shared-horizon / tail split when per-step traces exist.

**To turn the live token column into a finding**, run the defense forex protocol (two tasks, five architectures including `baham_utility`, two repeat runs, balanced budget):

```bash
bash scripts/run_defense_forex_eval.sh
```

Requires `.env` LLM credentials and a healthy `siliconmt5` container. Live LLM repeats are not deterministic; `--seeds` labels independent runs. The driver writes a protocol manifest.

**Defend like this:**

- The quality–cost claim is the **ten-seed store matrix**, not the live 1.00s.
- Treat `step50_live` 1.00 scores as **protocol ceilings**. Do not lead with 62.4% fewer tokens. If asked whether more steps simply consume more tokens: yes, each extra step is another bill, but tokens/step on that pass is still lower for BA-HAM.
- APC’s failure is on **factual delayed recall** in the simulator, not a claim that plans are useless.

---

## 3. Research Questions (Memorize These)

- **RQ1:** Does budgeted hierarchical control improve the quality–cost trade-off vs Budgeted Retrieval, HiAgent, and APC? Statistical answer: seed-10 matrix. Live `step50_live` cannot rank quality.
- **RQ2:** Which BA-HAM parts are necessary (controller, index, plan-cache, archive)?
- **RQ3:** On held-out delayed-recall store tasks, does `baham` match `baham_utility` without breaking hard constraints? Store result: both 1.00/1.00, 19.4 vs 21.8 tokens, final-recall fallback 0, mid-horizon fallback 1.00. Live MT5 (`llama3:latest`, defense tasks): both 1.00/1.00 on fx055 (7,406 vs 7,418 tokens) and 0.00/1.00 on fx002 (52,191 vs 53,112). Utility twin remains the mid-horizon controller. Artifacts: `outputs/rl/rq3_heldout/`, `outputs/forex_eval_rq3_live/`.
- **RQ4:** Does the controller seam transfer to a tool-using forex agent? Answered by the live MT5 loop. A coding-agent subclass exists; it is not a reported result.

---

## 4. Likely Committee Questions

### Q1. Isn’t this just clever heuristics / IR ranking?

> The novelty is the *problem formulation and system*: explicit budget regimes over hierarchical procedural+factual memory, compared to mechanism-matched SOTA. The utility function is intentionally transparent (scientific interpretability). The learned controller tests whether the same action space is optimizable from data. We do not claim a new deep learning architecture.

### Q2. Why is synthetic success ~100%? Ceiling effects?

> The three-way simulator can saturate. The **ten-seed matrix does not**: hybrid BA-HAM success is 0.96 vs full-context 1.00, at 150 tokens vs 953. `step50_live` is a live ceiling (all 1.00). Do not treat those 1.00s as a quality result. The live token column is \(n{=}1\).

### Q3. What is the RL contribution?

> RL is a **discrete controller over BA-HAM actions** (route × k × maintenance), trained by imitating the utility twin then REINFORCE, with hard fact-index and archive constraints. It is a systems learnability result, not a new RL algorithm. On the held-out store protocol it matches `baham_utility` at a quality ceiling (1.00/1.00, 19.4 vs 21.8 tokens) and fires on the final recall step; mid-horizon retrieves fall back to the teacher. The utility twin remains the primary interpretable controller—and that is still a valid thesis.

### Q4. Why include Budgeted Retrieval, HiAgent, and APC?

> They isolate three alternative explanations: fixed top-k retrieval under a budget, hierarchical working-memory organization, and procedural plan caching. Budgeted Retrieval tests whether BA-HAM is only winning because it caps context; HiAgent and APC test the closest structured SOTA mechanisms.

### Q5. What must you *not* claim?

- Universal dominance over all memory systems
- Production proof from the simulator alone
- That APC is useless everywhere
- That token utility ≡ dollar billing
- That five tiers are a scientific invention
- That `step50_live` is a long-horizon result (it finished in 7–10 steps)

### Q6. Isn’t the live task too short to be “long-horizon”?

> Yes. `step50_live` finished in 7–10 steps. Fifty is the cap, not the work. The recall gap is an account fact restated after one pair. Long-horizon evidence is the store: tasks to 32 steps, plus a separate store stress at 8 / 100 / 1,000. The longer live forex file exists and has not been run as the matched table.

### Q7. Aren’t token savings just fewer steps?

> Each extra step is another billed model call, so total tokens mix loop length with prompt size. On `step50_live`, BA-HAM also has lower tokens/step (about 1,490 vs 2,563–2,786). Later evals write **Tokens @ H** (prefix through the shortest completed run) plus extra-step tail tokens. The Results table and token chart mark that shared horizon. Do not treat the 62.4% total as a pure memory-thrift finding.

---

## 5. Recommended Defense Slide Order

1. Problem: long-horizon cost, delayed recall, contamination
2. Gap: fixed retrieval has no controller; HiAgent budget-blind; APC recall-weak
3. RQs
4. BA-HAM tiers + dual controller + hard constraints
5. Protocol: budgets, metrics, Budgeted Retrieval/HiAgent/APC
6. Results: seed-10 quality–cost matrix, then step50 as a live ceiling / point estimate
7. Ablations: utility twin / no-controller / tiers
8. Agents: live forex as the RQ4 result; coding as an implemented, unreported pathway
9. Limits + future work (live baham vs utility, public benchmarks)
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

**RQ3 table** (report separately from forex): held-out `baham` vs `baham_utility` on horizons **8 / 16 / 32**, three regimes. Artifact: `outputs/rl/rq3_heldout/`. Reproduce with `bash scripts/run_rq3_heldout_eval.sh`.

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

Long-horizon coding evaluation (implemented driver; not a reported RQ4 table):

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
