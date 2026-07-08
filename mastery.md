# Mastery Guide: Long-Horizon Agent Memory

A structured learning path for mastering the field behind this thesis:

**Budget-Aware Memory Architectures for Long-Horizon Agentic Systems**

Use this document in order:

1. Learn the five core materials below
2. Map each paper to code in this repository
3. Follow the **Master → Expert** progression at the end

Related project docs:

- `THESIS_DRAFT.md`
- `docs/DEFENSE_README.md`
- `docs/BENCHMARK_BASELINE_ALIGNMENT.md`
- `docs/LONG_HORIZON_VALIDATION.md`

---

## What “this field” actually is

You are not just learning “LLM agents.” You are learning a intersection of:

- **Agent memory architecture** — how agents store, retrieve, compress, and forget information
- **Long-horizon task design** — delayed recall, distractors, memory pressure, final-step scoring
- **Retrieval systems** — lexical, embedding, hybrid, reranking, provenance
- **Budget-aware control** — trading success, recall, robustness, latency, and token cost
- **Evaluation methodology** — reproducible benchmarks, ablations, Pareto analysis, confidence intervals
- **Agent systems engineering** — tool use, dashboards, isolated reproduction, real-world workloads

Mastering the field means you can **design**, **implement**, **evaluate**, and **defend** a memory architecture — not just read papers about one.

---

## The five materials to master first

### 1. MemGPT: Towards LLMs as Operating Systems

**Authors:** Charles Packer, Sarah Wooders, Kevin Lin, Vivian Fang, Shishir G. Patil, Ion Stoica, Joseph E. Gonzalez (2023)
**Paper:** [https://arxiv.org/abs/2310.08560](https://arxiv.org/abs/2310.08560)

**Why learn this**

This is the foundational paper for treating agent memory like **tiered storage**, not one flat chat history. It introduces main context vs external context, paging, and explicit memory operations.

**What it teaches you**

- Why full-context agents break at long horizons
- How to design memory tiers and eviction policies
- How agent memory resembles OS virtual memory

**Read in this repo**

- `src/baham/memory.py` — tier structure and retrieval paths
- `src/baham/models.py` — `Tier` enum and architecture definitions

**Key question to answer**

> What problem does paging solve that summarization alone cannot?

---

### 2. HiAgent: Hierarchical Working Memory Management for Solving Long-Horizon Agent Tasks

**Authors:** Mengkang Hu, Tianxing Chen, Qiguang Chen, Yao Mu, Wenqi Shao, Ping Luo (2024)
**Paper:** [https://arxiv.org/abs/2408.09559](https://arxiv.org/abs/2408.09559)

**Why learn this**

This is the **primary benchmark comparator** in this thesis. You cannot defend BA-HAM well unless you understand what HiAgent optimizes for — and what it does not.

**What it teaches you**

- Subgoal-centered working memory
- Chunking action-observation history
- Hierarchical retrieval instead of flat transcripts

**Read in this repo**

- `src/baham/agent.py` — HiAgent write path (`hiagent_working_chunk`, `hiagent_active_subgoal`, `hiagent_completed_subgoal`)
- `src/baham/memory.py` — `retrieve_hiagent()`
- `docs/BENCHMARK_BASELINE_ALIGNMENT.md`
- `tests/test_research_rigor.py` — HiAgent contract tests

**Key question to answer**

> Why does structured working memory improve long-horizon reasoning but still inflate token cost?

---

### 3. Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents

**Authors:** Qizheng Zhang, Michael Wornow, Gerry Wan, Kunle Olukotun (2025)
**Paper:** [https://arxiv.org/pdf/2506.14852](https://arxiv.org/pdf/2506.14852)

**Why learn this**

This is the **secondary benchmark comparator**. It teaches a different memory philosophy: **procedural reuse**, not factual retention.

**What it teaches you**

- Test-time plan extraction and caching
- Keyword and semantic plan matching
- Plan adaptation for faster, cheaper execution

**Read in this repo**

- `src/baham/agent.py` — APC write path (`apc_plan_template`)
- `src/baham/memory.py` — `retrieve_agentic_plan_cache()`
- `outputs/thesis_three_way_benchmark/` — APC failure on delayed recall

**Key question to answer**

> When does plan caching help, and when does it catastrophically fail?

---

### 4. Generative Agents: Interactive Simulacra of Human Behavior

**Authors:** Joon Sung Park, Joseph C. O'Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, Michael S. Bernstein (2023)
**Paper:** [https://arxiv.org/pdf/2304.03442](https://arxiv.org/pdf/2304.03442)

**Why learn this**

This is the classic paper on **memory streams**, importance scoring, and retrieval over long agent lifetimes.

**What it teaches you**

- Memory as a stream, not a transcript
- Retrieval based on recency, importance, and relevance
- How long-horizon behavior emerges from memory policy

**Read in this repo**

- `src/baham/memory.py` — salience, trust, risk, and utility scoring
- `src/baham/budgets.py` — budget regimes that change retrieval behavior

**Key question to answer**

> What is missing from recency/importance/relevance scoring that a budget controller must add?

---

### 5. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks

**Authors:** Patrick Lewis, Ethan Perez, Aleksandara Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela (2020)
**Paper:** [https://arxiv.org/pdf/2005.11401](https://arxiv.org/pdf/2005.11401)

**Why learn this**

Most agent memory systems are, in some form, **RAG applied to past interactions**. If you do not understand RAG deeply, you cannot master agent memory architecture.

**What it teaches you**

- When retrieval helps and when it fails
- Precision/recall trade-offs in memory retrieval
- Why fixed top-$k$ retrieval is brittle under budget pressure

**Read in this repo**

- `src/baham/retrieval.py` — lexical and hybrid relevance
- `src/baham/memory.py` — `retrieve_fixed()`, `retrieve_baham()`, diversity filtering

**Key question to answer**

> Why is fixed top-$k$ retrieval insufficient for budget-constrained long-horizon agents?

---

## Recommended study order

Do not read these randomly. Use this sequence:

| Week | Material | Goal |
| ---: | --- | --- |
| 1 | MemGPT | Understand tiered memory and context paging |
| 2 | RAG (Lewis et al.) | Understand retrieval fundamentals |
| 3 | Generative Agents | Understand long-horizon memory streams |
| 4 | HiAgent | Understand structured working memory |
| 5 | Agentic Plan Caching | Understand procedural test-time memory |
| 6 | This repository | Connect theory to implementation and results |

After each paper, write a one-page note with:

1. Problem solved
2. Mechanism used
3. Evaluation method
4. Failure mode
5. How BA-HAM differs

---

## Bonus practical resource

**Anthropic — Building Effective Agents**
[https://www.anthropic.com/research/building-effective-agents](https://www.anthropic.com/research/building-effective-agents)

Use this to connect thesis theory to real tool-using agents such as:

- `src/baham/agents/coding_agent.py`
- `src/baham/agents/forex.py`

---

## How to know you have reached “master” level

You are a **master** of this field when you can do all of the following without looking things up:

1. **Explain the memory trilemma** — quality, cost, and robustness — and give a concrete example of each trade-off
2. **Compare HiAgent, APC, and BA-HAM** in one paragraph, including when each fails
3. **Draw BA-HAM’s tiers and controller** on a whiteboard from memory
4. **Read `statistical_summary.csv` and `pareto_frontier.csv`** and explain what claim is defensible vs overstated
5. **Implement or modify one memory policy** in `src/baham/memory.py` and predict its effect before running tests
6. **Design a new long-horizon task** that stresses one specific tier (semantic, plan-cache, archive, controller)
7. **Defend the thesis** using `docs/DEFENSE_README.md` without memorizing scripts verbatim

If you can do those seven things, you are no longer just reading about the field — you are operating inside it.

---

## How to move from master to expert

**Master** means you understand the field deeply.
**Expert** means you can **extend the field**, not just explain it.

Here is the practical path.

### Stage 1: Reproduce, then break things

Experts do not stop at reading papers or running demos.

**Do this:**

```bash
PYTHONPATH=src python3 -m baham.cli run --out outputs/mastery_baseline
PYTHONPATH=src python3 -m baham.cli run --ablations --out outputs/mastery_ablations
PYTHONPATH=src python3 -m unittest discover -s tests -v
docker compose up --build
```

Then intentionally break the system:

- Remove semantic memory and rerun one archive-pressure task
- Disable the budget controller and measure token inflation
- Increase poisoned-memory rate and compare HiAgent vs BA-HAM
- Change strict/balanced/generous budgets and plot the Pareto shift

**Expert skill gained:** causal understanding, not descriptive understanding.

---

### Stage 2: Build your own benchmark, not just use ours

A master can explain the `thesis_three_way_benchmark` (the SOTA vs. BA-HAM benchmark).
An expert asks: **“What task would falsify my claim?”**

Create one new task family that targets a weakness you suspect:

- a task where plan-cache helps but semantic memory does not
- a task where archive recovery is mandatory
- a task where APC should win on cost but lose on delayed recall
- a task with adversarial memory contamination at step 1 and evaluation at step 30+

Add it to `data/tasks/` or extend `src/baham/tasks.py`, then rerun only the SOTA vs. BA-HAM benchmark architectures.

**Expert skill gained:** benchmark design, not benchmark consumption.

---

### Stage 3: Move from deterministic simulation to real LLM evidence

Simulation mastery is necessary but not sufficient for expert status in agent memory.

Run the real agents in this repo:

```bash
PYTHONPATH=src python3 -m baham.cli coding-agent --task-id <id> --workspace .
PYTHONPATH=src python3 -m baham.cli forex-agent --goal "Analyze EUR/USD and summarize open risk"
```

Then design a small real-world study:

- same task
- same budget regime
- same architecture
- multiple seeds or repeated runs
- report success, token cost, delayed recall proxy, and failure cases

**Expert skill gained:** external validity — knowing where your theory stops working.

---

### Stage 4: Publish a sharp claim, not a broad one

Masters summarize results.
Experts choose the **smallest claim that is truly defensible** and push it into the literature.

Use this claim ladder:

**Safe expert claim**

> Budget-aware hierarchical memory control improves the quality-cost trade-off in long-horizon agent tasks relative to HiAgent and Agentic Plan Caching, while preserving delayed recall and robustness under contaminated memory.

**Stronger expert claim**

> Across diverse long-horizon tasks and budget regimes, BA-HAM achieves a superior Pareto trade-off between task success and memory cost while maintaining delayed recall under noisy, stale, conflicting, and poisoned memory.

Only make the stronger claim after:

- more seeds
- more task families
- real LLM workloads
- sensitivity analysis on controller weights
- hybrid retrieval experiments

Write the paper around:

- one problem
- one architecture
- one benchmark
- one Pareto result
- one ablation insight

**Expert skill gained:** scientific restraint and contribution sharpening.

---

### Stage 5: Teach and review others’ work

You become an expert when you can evaluate **other people’s** memory systems using the same lens.

For any new agent-memory paper, ask:

1. What memory tiers exist?
2. Is retrieval budget-aware or fixed?
3. How is delayed recall measured?
4. Are poisoned/stale/conflicting memories tested?
5. Is the baseline fair and mechanism-aligned?
6. Is the cost model tokenizer-aware or approximate?
7. Can I reproduce the main figure?

Practice by reviewing:

- MemGPT-style paging systems
- HiAgent-style hierarchical working memory
- APC-style procedural caching
- summary-only agents
- vector-RAG agents

Write 10-bullet reviews. Over time, you will start seeing the same failure modes repeatedly.

**Expert skill gained:** research taste and reviewer-level judgment.

---

### Stage 6: Invent the next architecture

Masters implement BA-HAM.
Experts ask what comes **after** BA-HAM.

Possible expert-level extensions:

- **Dynamic budget negotiation** — the agent switches regimes mid-task based on uncertainty or cost
- **Cross-agent shared semantic memory** — multiple agents share abstracted facts but keep private episodic traces
- **Memory risk scoring from provenance graphs** — stronger quarantine for untrusted sources
- **Hardware-accelerated hybrid retrieval** — embeddings + reranking under hard latency budgets
- **Memory-aware tool routing** — choose cheaper tools/models based on retrieved context size and confidence

Pick one extension, implement the smallest version, and evaluate it against the same three architectures.

**Expert skill gained:** original contribution.

---

## Master vs expert checklist

| Capability | Master | Expert |
| --- | :---: | :---: |
| Explain HiAgent, APC, BA-HAM | Yes | Yes |
| Reproduce thesis results | Yes | Yes |
| Modify one memory policy | Yes | Yes |
| Design a new stress task | Maybe | Yes |
| Run real LLM agent experiments | Maybe | Yes |
| Identify falsifying evidence | Maybe | Yes |
| Write a defensible paper claim | Maybe | Yes |
| Review others’ memory systems critically | Maybe | Yes |
| Propose and test a new architecture variant | No | Yes |

---

## 90-day expert track

If you want a concrete plan:

### Days 1–30: Master the literature

- Read the five papers in order
- Take one-page notes per paper
- Map each paper to files in this repo
- Reproduce `outputs/thesis_three_way_benchmark`

### Days 31–60: Master the system

- Run all tests and dashboard reproduction buttons
- Perform four ablation experiments by hand
- Add one new long-horizon task
- Write a 2-page “what breaks and why” memo

### Days 61–90: Move toward expert

- Run one real coding-agent and one forex-agent study
- Add one original controller or tier experiment
- Draft a 6-page workshop paper with one sharp claim
- Defend the work aloud using `docs/DEFENSE_README.md`

If you complete that track, you will not just “know the field.” You will be able to **push it forward**.

---

## Final professor note

The difference between master and expert is not intelligence. It is **ownership**.

A master understands BA-HAM.
An expert can say:

- where BA-HAM wins
- where BA-HAM should lose
- what experiment would prove it
- what architecture should come next

That is the level worth aiming for.
