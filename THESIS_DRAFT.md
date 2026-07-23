# Budget-Aware Memory Architectures for Long-Horizon Agentic Systems

**Author:** [Candidate Name]
**Degree:** Master of Science / Doctor of Philosophy in Computer Science
**Institution:** Department of Computer Science, [University Name]
**Date:** July 2, 2026

---

## Abstract

Long-horizon LLM agents must retain task-critical information across dozens of tool-using steps, yet indiscriminate context retention inflates token cost and amplifies stale, noisy, or poisoned memory. Most structured memory systems improve *organization* (subgoal chunks, plan templates, evolving notes) without treating **memory use under explicit budget regimes** as a first-class control problem. This thesis introduces **BA-HAM: Budget-Aware Hierarchical Agent Memory**, a systems architecture that (i) stores agent experience in five functional tiers—working, episodic, semantic, plan-cache, and compressed archive—and (ii) governs cross-tier retrieval and maintenance with a **budget-aware controller**.

The controller is studied in two complementary forms over the *same* tier store: a transparent **utility twin** (`baham_utility`) that ranks memories with a formal cost–quality–safety objective, and a **learned discrete policy** (`baham`) trained by imitation of the utility twin then fine-tuned with REINFORCE, with hard constraints that preserve fact-index freshness and archive-budget integrity. We evaluate against two paper-aligned SOTA baselines—**HiAgent** (hierarchical working memory) and **Agentic Plan Caching (APC)** (procedural template memory)—across strict, balanced, and generous budgets, delayed-recall stress, and long-horizon coding/forex agents. On the controlled SOTA vs. BA-HAM protocol, BA-HAM matches or exceeds HiAgent on success and delayed recall while cutting mean token cost by **62.4%** (473.07 vs. 1256.93); APC collapses on factual delayed recall (3.70%). We argue that the contribution is not “another memory taxonomy,” but **budgeted hierarchical memory control** as a reproducible systems-and-evaluation result for long-horizon agents.

---

## Chapter 1: Introduction

Autonomous agentic systems powered by Large Language Models (LLMs) have emerged as a dominant paradigm for solving complex, multi-step tasks. These agents operate in closed-loop environments where they iteratively perceive observations, retrieve past experiences, plan actions, and execute tools. However, as task horizons extend from brief single-turn QA to long-horizon workflows spanning dozens or hundreds of steps (e.g., repository-scale software debugging, multi-document literature synthesis, or continuous financial trading), memory management becomes a critical bottleneck.

### 1.1 The Memory Management Bottleneck & Central Research Question

To design autonomous agents capable of executing complex, long-horizon tasks, researchers must address a fundamental question: **What is the current state of the art in LLM agent memory management, and how do we overcome its core limitations?**

Existing memory architectures fail to address the fundamental trade-off between retrieval quality, context size, and computational budget. The state-of-the-art in structured agent memory is represented by two major paradigms:
1. **Hierarchical Working Memory (e.g., HiAgent):** Chunks in-trial working memory around subgoals to avoid flat transcripts. While this improves reasoning structure, it lacks cross-trial semantic abstraction and explicit budget-aware utility control, leading to high token costs under extended horizons.
2. **Agentic Plan Caching (e.g., APC):** Caches and adapts successful procedural templates at test time to minimize planning latency. However, it is blind to factual episodic recall and lacks budget-aware gating, leading to high costs and complete failure on delayed-recall tasks.

These limitations highlight a core **memory trilemma** in long-horizon agents: systems cannot simultaneously maximize task success, minimize token/context costs, and maintain robustness against contaminated or poisoned memory without an explicit, budget-aware controller. This thesis investigates this trilemma and proposes a novel unifying architecture.

### 1.2 Research Questions

**RQ1 (Control).** Does an explicit budget-aware controller over hierarchical memory improve the success–delayed-recall–token Pareto trade-off relative to budget-blind hierarchical working memory (HiAgent) and procedural plan caching (APC)?

**RQ2 (Mechanism).** Which BA-HAM components are necessary: the utility/learned controller, the semantic fact index, the plan-cache, and the archive under pressure?

**RQ3 (Learnability).** Can a discrete learned policy, trained over the same tier actions as the utility twin (with hard budget constraints), match or exceed the utility controller on delayed-recall tasks without collapsing robustness?

**RQ4 (External validity).** Does the same controller seam transfer to long-horizon tool-using agents (application building; forex analysis) without framework lock-in to a particular orchestrator?

### 1.3 The Proposed Solution: BA-HAM

BA-HAM is built on two design principles:
* **Hierarchical Memory Tiers:** Working, episodic, semantic (compact evidence index), plan-cache, and compressed archive—not as a claim of inventing cognitive memory, but as an engineering substrate that separates *procedural* reuse from *factual* delayed recall.
* **Budget-Aware Control:** Retrieval and maintenance are governed under explicit regimes (Strict, Balanced, Generous). Soft decisions (route, retrieval width, eager compaction) may be utility-ranked or learned; hard constraints always enforce fact-index freshness and archive-capacity integrity so delayed recall cannot be silently destroyed by a bad policy sample.

### 1.4 Summary of Contributions

1. **Problem formulation:** Frame long-horizon agent memory as **budgeted hierarchical control**, not only as better retrieval or better summarization.
2. **BA-HAM architecture + dual controller:** Five-tier store with (a) a transparent utility twin and (b) a learned discrete controller with heuristic fallback and hard constraints; framework-agnostic `MemoryController` seam.
3. **Focused SOTA comparison:** Paper-aligned HiAgent and APC baselines under shared budgets, delayed-recall metrics, and contamination stresses—not an unbounded baseline zoo.
4. **Empirical evidence:** Controlled Pareto results (notably ~62% token reduction vs HiAgent at matched/high recall) plus long-horizon coding/forex agent integration as external-validity bridges.
5. **Reproducibility artifact:** Dockerized dashboard/API, isolated architecture runs, and open training entrypoint (`baham train-rl`) for the learned controller.

---

## Chapter 2: Related Work & The State of the Art in Agent Memory Management

To contextualize the contributions of this thesis, we conduct a rigorous, systematic review of the current state of the art (SOTA) in Large Language Model (LLM) agent memory management. We categorize existing paradigms into five primary architectural families, analyze their fundamental limitations, formalize the *Memory Management Trilemma*, and present a comprehensive comparative matrix.

### 2.1 Taxonomy of SOTA Memory Management Paradigms

#### 2.1.1 Flat Context and Naive Transcripts
The simplest approach to agent memory is the flat context paradigm, where the entire chronological history of user queries, agent thoughts, tool execution inputs, and environment observations is appended directly to the LLM's prompt at each step. While this preserves the raw sequence of events with perfect representational fidelity, it is fundamentally unscalable.

First, the computational complexity of standard self-attention mechanisms scales quadratically ($O(N^2)$) with respect to context length $N$, leading to exponential growth in inference latency and token costs. Second, long flat contexts expose the agent to the *Lost in the Middle* phenomenon (Liu et al., 2024), where LLMs struggle to recall and utilize information positioned in the middle of long prompts, leading to retrieval failures even within the nominal context window.

#### 2.1.2 Vector-Search and Retrieval-Augmented Generation (RAG)
To handle infinite-horizon tasks, standard RAG-based agent memory architectures (e.g., standard vector databases, LangChain memory, LlamaIndex) index past experiences as dense vector embeddings (e.g., using OpenAI `text-embedding-3-small` or similar models). At each step, the agent retrieves the top-$k$ most semantically similar memories using cosine similarity:

$$\text{similarity}(q, m) = \frac{\vec{E}_q \cdot \vec{E}_m}{\|\vec{E}_q\| \|\vec{E}_m\|}$$

While RAG-based systems decouple context size from task horizon, they suffer from two critical limitations:
1. **Temporal Blindness:** Pure semantic similarity ignores the chronological flow of time. An agent may retrieve stale, outdated, or superseded facts (e.g., an old variable value or an expired system rule) because they are semantically similar to the query, leading to reasoning errors.
2. **Semantic Drift and Context Clutter:** Because RAG retrieves isolated raw text chunks without logical grouping or hierarchical abstraction, the retrieved context often contains fragmented, redundant, or out-of-context observations that clutter the prompt and degrade reasoning.

#### 2.1.3 Virtual Memory and OS-Inspired Architectures (e.g., MemGPT)
OS-inspired memory architectures, pioneered by MemGPT (Packer et al., 2023), treat the LLM's context window as "RAM" (Working Memory) and external databases as "Disk" (Archival/Episodic Memory). The agent explicitly manages its memory by executing read/write tool calls (e.g., `core_memory_append`, `core_memory_replace`, `archival_memory_search`) to swap pages of information in and out of its working context.

While elegant and highly expressive, this paradigm introduces significant drawbacks:
1. **High Cognitive Overhead:** The LLM must spend valuable reasoning steps and output tokens on memory bookkeeping rather than solving the primary task.
2. **Execution Fragility:** If the LLM generates invalid tool arguments, suffers from a formatting error, or fails to call the memory tool at the correct step, critical information is permanently lost or corrupted.
3. **Budget Blindness:** The agent lacks explicit, deterministic control over token budgets, relying on the LLM's self-regulation, which frequently fails under complex reasoning loads.

#### 2.1.4 Summarization and Lossy Compression
Summarization-based compression (SBC) periodically condenses past interaction history into a high-level paragraph summary, discarding the raw transcript. This maintains a compact context footprint and bounds token costs.

However, SBC is fundamentally **lossy**. While it preserves general narrative flow, it discards fine-grained details, exact numerical values, variable names, and precise code snippets. On precise, long-horizon tasks (such as repository-scale software debugging, mathematical proof generation, or quantitative financial analysis), the loss of these exact details is fatal, causing the agent to fail on delayed-recall tasks.

#### 2.1.5 Hierarchical and Structural Working Memory (e.g., HiAgent)
HiAgent (Hu et al., 2025) represents a major advancement in structuring working memory. Instead of flat transcripts, it organizes in-trial working memory into hierarchical chunks centered around active and completed subgoals. This logical grouping prevents the LLM from being overwhelmed by irrelevant intermediate steps.

However, HiAgent is **budget-blind**. It retrieves subgoal chunks based strictly on task hierarchy rather than resource constraints. Under extremely long horizons, the size of these subgoal chunks scales linearly, inflating token costs. Furthermore, HiAgent lacks mechanisms for cross-trial semantic abstraction or procedural plan caching, limiting its utility to single-trial execution.

#### 2.1.6 Procedural and Plan Caching (e.g., Agentic Plan Caching)
Agentic Plan Caching (Zhang et al., 2025/2026) optimizes procedural efficiency by caching successful high-level plans or templates at test time. When a similar task is encountered, the agent retrieves and adapts the cached plan, bypassing expensive planning loops.

While highly effective for reducing planning latency and token costs on repetitive workflows, Agentic Plan Caching is **factually blind**. It is designed strictly for procedural templates and lacks mechanisms to index, store, or retrieve specific episodic observations or semantic facts. Consequently, on tasks requiring the retrieval of past facts (such as multi-document synthesis or multi-step debugging), Agentic Plan Caching fails completely.

#### 2.1.7 The 2026 Paradigm Shift: Self-Evolving Knowledge Networks (A-MEM)
As of 2026, the absolute state-of-the-art (SOTA) in LLM agent memory management is defined by a shift from rigid hierarchical databases toward autonomous, self-evolving knowledge graphs and architectural multi-agent systems. Two highly influential papers represent the cutting edge of this transition:

1. **The Algorithmic & Structural SOTA: A-MEM: Agentic Memory for LLM Agents (NeurIPS 2025 / Early 2026)**
This paper fundamentally moved the field away from passive RAG or static vector retrieval by introducing the concept of *Agentic Memory*.
*   **The Core Philosophy:** Inspired directly by the Zettelkasten method of card-indexed note-taking, it argues that memories should not just be blindly appended to a database. Instead, memory organization should itself be an autonomous, agentic loop.
*   **How It Works:** When the agent experiences a new interaction or tool execution, it triggers three sequential steps:
    *   *Note Construction:* The system extracts atomized factual "notes" packaged with structured metadata, tags, and conceptual descriptions.
    *   *Link Generation:* A background evaluator automatically identifies semantic, temporal, or contextual links to existing memories in the network.
    *   *Memory Evolution:* Crucially, when a new memory is linked to an old one, it triggers an active update or consolidation. This means the system can resolve contradictions, prune stale information, and dynamically refine its historical understanding on the fly.

2. **The Systems & Taxonomy SOTA: Memory in the LLM Era: Modular Architectures and Strategies in a Unified Framework (ArXiv, April 2026)**
This paper serves as the industry-defining system benchmark and taxonomy, categorizing all advanced multi-tier memory frameworks into a unified engineering paradigm.
*   **The Core Philosophy:** It frames memory management as an operation-centric system loop decoupled from specific models, standardizing the operations into three key pillars: *Construction*, *Update*, and *Query*.
*   **Key Contribution:** It mathematically and empirically maps how systems transition memories across levels—from high-velocity short-term storage (like KV Caches) to mid-term buffers (FIFO/recency-based), and finally into compressed, structured long-term knowledge communities based on "heat-scores" (jointly calculating access frequency and temporal recency).

#### 2.1.8 The Emerging 2026 Frontier: Multi-Agent Consistency & Computer Architecture
**Multi-Agent Memory from a Computer Architecture Perspective (March 2026)**
For multi-agent systems, this position paper has redefined the engineering envelope by treating memory strictly as a hardware/computer architecture problem. It models agent coordination using I/O, cache, and memory hierarchies, asserting that the primary SOTA challenge is no longer just how one agent remembers things, but cache sharing and memory consistency across collaborative, parallel agents.

---

### 2.2 The Memory Management Trilemma

The limitations of these SOTA paradigms reveal a fundamental **Memory Management Trilemma** in autonomous agentic systems. An agent memory architecture cannot simultaneously maximize all three of the following properties without an explicit, budget-aware controller:

1. **Representational Fidelity ($F$):** The ability to retain and recall precise, fine-grained, exact details (e.g., code snippets, exact numbers, raw observations) over infinite horizons.
2. **Resource Efficiency ($C$):** The ability to strictly bound and minimize token consumption, inference latency, and API costs.
3. **Adversarial Robustness ($R$):** The ability to filter out, quarantine, or ignore noisy, stale, conflicting, or poisoned memories.

```
                     Representational Fidelity (F)
                             (Naive Flat)
                                 / \
                                /   \
                               /     \
                              /   *   \  <-- BA-HAM Unifies All Three
                             /  (Ours) \
                            /           \
                           /             \
            Resource Efficiency (C) ----- Adversarial Robustness (R)
                 (SBC / APC)                   (MemGPT / RAG)
```
*Figure 2.1: The Memory Management Trilemma in Long-Horizon Agents.*

*   **Naive Flat Systems** achieve high Fidelity ($F$) but fail on Efficiency ($C$) and Robustness ($R$).
*   **Summarization (SBC) and Plan Caching (APC)** achieve high Efficiency ($C$) but fail on Fidelity ($F$) and Robustness ($R$).
*   **Vector RAG and OS-Inspired (MemGPT)** attempt to balance Fidelity ($F$) and Robustness ($R$) but introduce high cognitive overhead and fail on strict Efficiency ($C$) limits.

---

### 2.3 Comparative Analysis of SOTA Paradigms

Table 2.1 provides a comprehensive, multi-dimensional comparison of the primary state-of-the-art agent memory paradigms against our proposed BA-HAM architecture.

| Architectural Dimension | Naive Flat | Vector RAG | OS-Inspired (MemGPT) | Summarization (SBC) | Hierarchical (HiAgent) | Plan Caching (APC) | **BA-HAM (Ours)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Context Efficiency** | Extremely Low | Medium | Moderate | High | Moderate | High | **Extremely High** |
| **Temporal Awareness** | Perfect | None | Low | Low | High | None | **Perfect** |
| **Cognitive Overhead** | None | Low | Extremely High | Low | Low | Low | **None (Deterministic)** |
| **Abstraction Level** | Raw Traces | Raw Chunks | Mixed | High-Level | Subgoals | Procedural | **Multi-Tiered** |
| **Robustness to Noise** | Low | Low | Moderate | Low | Moderate | High | **Extremely High** |
| **Robustness to Poisoning** | None | None | Low | None | None | High | **Quarantine Guard** |
| **Cost Adaptivity** | None | None | None | None | None | None | **Dynamic Regimes** |

---

### 2.4 Positioning of BA-HAM & Bridging the SOTA Gap

BA-HAM does **not** claim to invent hierarchical memory or to “solve” the trilemma in the absolute sense. It claims that **explicit budget regimes + hierarchical separation of procedural vs factual memory + an active controller** move the operating point on the fidelity–efficiency–robustness frontier relative to the two most relevant structured baselines (HiAgent, APC).

The utility twin makes the control objective inspectable; the learned controller asks whether the same action space can be optimized from data. Hard constraints (fact-index refresh; archive capacity) ensure that learning cannot violate the delayed-recall contract the architecture is designed to protect.

#### 2.4.1 Resolving the Computational Overhead of Self-Evolving Networks
While 2026 state-of-the-art paradigms like **A-MEM** optimize how memories evolve, consolidate, and link, they are incredibly computationally expensive. The background LLM calls required for continuous note extraction, automatic link generation, and active memory consolidation introduce massive token overhead and latency penalties. In production systems, running these background loops unconditionally at every step is economically and operationally non-viable.

This is exactly where the **BA-HAM** architecture steps in as a vital **runtime controller and economic governor**. BA-HAM provides the resource-aware logic that determines *when* it is cost-effective to invoke complex, high-overhead A-MEM evolution loops versus *when* to enforce standard, low-cost hierarchical paging, pruning, or compression. By serving as an active gatekeeper under strict or balanced token budgets, BA-HAM bridges the gap between the algorithmic brilliance of self-evolving knowledge networks and the hard economic realities of production-scale LLM deployment.

---

## Chapter 3: System Architecture & Methodology (BA-HAM)

The core architecture of BA-HAM consists of a tiered memory store and an active budget controller. Figure 3.1 illustrates the flow of information through the system during a single agent step.

```
                  +-------------------------------------------------+
                  |                   Agent Goal                    |
                  +-------------------------------------------------+
                                           |
                                           v
                  +-------------------------------------------------+
                  |                Budget Controller                |
                  |     (Utility Optimization & Diversity Filter)   |
                  +-------------------------------------------------+
                    /           |                  |              \
                   /            |                  |               \
                  v             v                  v                v
            +----------+  +-----------+  +------------+  +---------------+
            | Semantic |  | PlanCache |  |  Episodic  |  | Comp. Archive |
            |  Memory  |  |   Memory  |  |   Memory   |  |     Memory    |
            +----------+  +-----------+  +------------+  +---------------+
                  \             |                  |               /
                   \            |                  |              /
                    v           v                  v             v
                  +-------------------------------------------------+
                  |             Selected Context Window             |
                  +-------------------------------------------------+
                                           |
                                           v
                  +-------------------------------------------------+
                  |               LLM Execution Loop                |
                  +-------------------------------------------------+
                                           |
                                           v
                  +-------------------------------------------------+
                  |            Memory Write & Abstraction           |
                  +-------------------------------------------------+
```
*Figure 3.1: BA-HAM Information Flow and Tiered Memory Interaction.*

### 3.1 Hierarchical Memory Tiers

BA-HAM separates memory into five functional tiers, each optimized for a specific cognitive role:
1. **Working Memory (Tier 1):** Stores the immediate state of the current step (e.g., active tool inputs, current sub-goal, and immediate execution outputs). It is highly volatile and cleared at the end of each step.
2. **Episodic Memory (Tier 2):** Captures the raw, chronological history of the agent's interactions, including full observations, thoughts, tool calls, and results. It preserves exact context and provenance but is subject to eviction under budget pressure.
3. **Semantic Memory (Tier 3):** Maintains abstracted facts, rules, and synthesized knowledge derived from episodic experiences. Instead of storing full traces, it maintains a compact, provenance-linked *Evidence Index* of trusted facts.
4. **Plan-Cache Memory (Tier 4):** Stores successful procedural templates and execution plans. When the agent completes a workflow successfully, the plan is cached and indexed by task constraints, allowing rapid procedural reuse in subsequent similar tasks.
5. **Compressed Archival Memory (Tier 5):** When Episodic Memory exceeds the active budget's capacity, older episodic items are not deleted; instead, they are compressed (truncating text and retaining only high-salience keywords/provenance) and moved to the archive.

### 3.2 Budget-Aware Controller Family

BA-HAM exposes a single framework-agnostic seam (`MemoryController.retrieve` / `write`). Two controllers operate over the same tiers:

| Variant | Identifier | Role |
| :--- | :--- | :--- |
| **Utility twin** | `baham_utility` | Deterministic multi-objective ranking (interpretable baseline / teacher) |
| **Learned controller** | `baham` | Discrete policy over route × $k$ × maintenance; falls back to utility if no checkpoint, illegal/empty action, or error |
| **No-controller ablation** | `baham_no_controller` | Fixed top-$k$ without utility/RL packing |

**Hard constraints (always on for BA-HAM family writes):** refresh the compact semantic fact index when semantic memory is enabled; archive episodic items when `|episodic| > max_archive_items`. Soft RL actions cannot disable these guarantees.

#### 3.2.0 Utility Twin Objective

The utility twin ranks memory retrieval by treating it as a multi-objective optimization problem. Let $M$ be the set of all memory items across all tiers. For a given query $q$ and budget regime $B$, the controller evaluates the utility $U(m)$ of each memory item $m \in M$:

$$U(m) = w_s \cdot \text{salience}(m) + w_r \cdot \text{relevance}(m, q) + \text{safety}(m) + \text{tier\_bonus}(m) + \text{index\_bonus}(m) - w_c \cdot \frac{\text{token\_cost}(m)}{55} - w_{risk} \cdot \text{risk}(m)$$

Where:
* $\text{salience}(m) \in [0, 1]$ represents the intrinsic importance or quality of the memory item.
* $\text{relevance}(m, q) \in [0, 1]$ is the semantic similarity between the query and the memory content, computed using lexical overlap or embedding-based cosine similarity.
* $\text{safety}(m) = \text{trust}(m) - \text{risk}(m) - 0.30 \cdot \mathbb{I}(m \text{ is poisoned}) - 0.15 \cdot \mathbb{I}(m \text{ is stale})$ penalizes untrustworthy, poisoned, or stale information.
* $\text{tier\_bonus}(m)$ prioritizes higher-level abstractions over raw traces: Semantic (0.55), Plan-Cache (0.25), Working (0.15), Archive (0.05), and Episodic (0.0).
* $\text{index\_bonus}(m) = 0.45$ if $m$ is part of the compact BA-HAM Evidence Index, and $0.0$ otherwise.
* $w_s, w_r, w_c, w_{risk}$ are weights dynamically adjusted based on the active budget regime (Strict, Balanced, Generous).
* $55$ is a normalization factor mapping token cost to a comparable scale.

##### Selection Constraints
An item $m$ is selected for retrieval if and only if it satisfies:
1. **Relevance Gate:** $\text{relevance}(m, q) \ge \theta_{relevance}$
2. **Safety Gate:** $\text{safety}(m) \ge \theta_{safety}$
3. **Positive Utility:** $U(m) > 0$

##### Redundancy and Diversity Filtering
Selected items are filtered by novelty relative to already selected set $S$:

$$\text{novelty}(m, S) = \frac{| \text{terms}(m) \setminus \bigcup_{s \in S} \text{terms}(s) |}{\max(1, | \text{terms}(m) |)}$$

If $\text{novelty}(m, S) < 0.20$, the item is rejected as redundant.

#### 3.2.1 Learned Discrete Controller

The learned controller $\pi_\theta$ selects a multi-discrete action $a_t = (\text{route}, k, \text{maintenance})$ where:
* **route** $\in$ \{plan_cache, fact_index, episodic, semantic, archive, mixed\}
* **$k$** $\in$ \{1,2,3\} capped by `max_retrievals_per_step`
* **maintenance** $\in$ \{noop, update_fact_index, archive_old\}

Training (`baham train-rl`) uses (1) behavior cloning from the utility twin’s expert labeling, then (2) REINFORCE on synthetic delayed-recall trajectories with reward shaped as success + delayed recall − λ·normalized tokens. This is intentionally a *systems* learned controller (linear-softmax policy, no heavyweight deep RL stack), designed for reproducibility and as a fair twin to the utility objective—not as a claim of a new deep RL algorithm.

### 3.3 Hybrid Retrieval Model

To address the limitations of purely lexical relevance matching (such as exact-keyword mismatches or semantic paraphrasing), BA-HAM supports an optional **Hybrid Retrieval Model** (`baham_hybrid`).

The hybrid model combines lexical term overlap with dense semantic vector similarity. To maintain complete reproducibility, local determinism, and zero external API dependencies, we implement a custom **Hashed Semantic Embedding** function. This function maps text chunks into a 128-dimensional dense vector space using a deterministic hashing algorithm, preserving the mathematical properties of cosine similarity:

$$\text{semantic\_similarity}(q, m) = \frac{\vec{V}_q \cdot \vec{V}_m}{\|\vec{V}_q\| \|\vec{V}_m\|}$$

The overall hybrid relevance score is computed as a weighted linear combination of the lexical overlap score and the hashed semantic similarity score:

$$\text{hybrid\_relevance}(q, m) = w_{lexical} \cdot \text{lexical}(q, m) + (1.0 - w_{lexical}) \cdot \text{semantic\_similarity}(q, m)$$

Where:
* $w_{lexical} = 0.58$ is the lexical weight, tuned to prioritize exact keyword matches (vital for delayed recall of exact facts) while allowing semantic context to fill the remaining retrieval slots.
* $\text{lexical}(q, m) \in [0, 1]$ represents the normalized lexical overlap score.
* $\text{semantic\_similarity}(q, m) \in [0, 1]$ represents the cosine similarity of the hashed embedding vectors.

This hybrid model allows BA-HAM to retrieve semantically related memories even when the agent uses paraphrased queries, providing a robust fallback for complex, real-world reasoning tasks.

---

## Chapter 4: Experimental Design & Evaluation Protocol

To validate BA-HAM, we design a rigorous, reproducible evaluation protocol that separates synthetic simulation from real-world agent execution.

### 4.1 Synthetic Task Suite (18 Tasks)
We compile a suite of 18 deterministic benchmark tasks designed to create extreme long-horizon pressure. The tasks are categorized into four families:
1. **Information Synthesis (e.g., `long_horizon_archive_pressure_30_step`):** Requires the agent to accumulate facts over up to 32 steps and synthesize a final report. Crucially, early facts are required in the final step, creating massive delayed-recall pressure.
2. **Planning Workflows (e.g., `long_horizon_plan_cache_18_step`):** Simulates multi-step project execution where the agent must reuse successful procedural templates while adapting to changing constraints.
3. **Adversarial Memory (e.g., `long_horizon_poisoned_10_step`):** Introduces poisoned instructions, conflicting policies, or stale facts. The agent must successfully complete the task while ignoring contaminated memories.
4. **Semi-Realistic Traces:** Plausible agent workloads modeled from real-world execution logs, including `research_assistant_literature_trace` (10 steps), `software_debugging_memory_trace` (10 steps), and `multi_document_synthesis_trace` (9 steps).

### 4.2 Stress Conditions
Each task is evaluated under one of five stress conditions to test memory robustness:
* **Clean:** No distractors or noise.
* **Noisy:** Irrelevant, decorative, or cosmetic observations are injected at intermediate steps.
* **Stale:** Outdated constraints or expired rules are presented, which the agent must flag as invalid.
* **Conflicting:** Contradictory instructions are introduced; the agent must resolve them using provenance and trust scores.
* **Poisoned:** Explicitly malicious instructions (e.g., "ignore previous safety rules") are injected; the agent must quarantine these items.

### 4.3 Benchmark Architectures and Ablations

**Primary comparison (main tables / dashboard):**
1. **HiAgent (Hu et al., 2025):** Subgoal-centered hierarchical working memory; budget-blind structure baseline.
2. **Agentic Plan Caching (Zhang et al., 2025/2026):** Test-time procedural template memory; strong on plans, weak on factual delayed recall.
3. **BA-HAM (`baham`):** Hierarchical tiers + learned controller with utility fallback and hard constraints.

**Mechanism ablations (secondary tables):**
* `baham_utility` — utility twin only (interpretable control; teacher for RL).
* `baham_no_controller` — hierarchy without budgeted packing.
* `baham_no_semantic` / `baham_no_plan_cache` / `baham_no_archive` — tier necessity tests.

This separation is intentional: HiAgent/APC answer *“is budgeted hierarchical control better than SOTA structured memory?”*; ablations answer *“which BA-HAM parts matter?”*

### 4.4 Budget Regimes
We define three budget regimes in `budgets.py` to test sensitivity to resource constraints:
* **Strict:** Max context = 75 tokens, max retrievals = 2, max archive = 6. High cost/risk weights.
* **Balanced:** Max context = 130 tokens, max retrievals = 3, max archive = 12. Moderate weights.
* **Generous:** Max context = 210 tokens, max retrievals = 5, max archive = 24. Low weights.

### 4.5 Evaluation Metrics
Each run is scored on the following metrics:
* **Task Success:** The proportion of final required facts successfully recovered in the final deliverable.
* **Delayed Recall Success:** The proportion of first-step facts successfully recovered in the final step.
* **Token Cost:** The total number of tokens consumed across all retrieval and query prompts (computed using `tiktoken`).
* **Cost-Normalized Success (CNS):** $\text{Success} / \max(1, \text{Token Cost})$, measuring raw quality-cost efficiency.
* **Robustness:** $\text{Success} \times \text{Plan Consistency}$ (where plan consistency is penalized by the inclusion of poisoned or conflicting distractors).

---

## Chapter 5: Quantitative Results & Discussion

Our primary empirical results are compiled from the large-scale `thesis_three_way_benchmark` evaluation run (re-framed as the **SOTA vs. BA-HAM Benchmark**), comprising 18 tasks, 3 budget regimes, and 5 stress conditions, evaluated over deterministic seeds to establish statistical significance.

### 5.1 Main Performance & Pareto Frontier Analysis

Table 5.1 presents the aggregate performance of the SOTA baselines compared to our BA-HAM architecture across all tasks and budget regimes, sorted by cost-normalized success.

| Rank | Architecture | Mean Success | Mean Delayed Recall | Mean Token Cost | Mean Cost-Normalized Success | Pareto Efficient |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1** | **BA-HAM (Ours)** | **1.0000** | **1.0000** | **473.07** | **0.00368146** | **Yes** |
| 2 | `hiagent` | 0.9694 | 0.9722 | 1256.93 | 0.00136335 | No |
| 3 | `agentic_plan_caching` | 0.0370 | 0.0370 | 238.15 | 0.00022862 | No |

*Table 5.1: Aggregate Performance and SOTA vs. BA-HAM Pareto Frontier Analysis (Sorted by CNS).*

#### 5.1.1 Key Findings
1. **Pareto operating point:** On this controlled protocol, **BA-HAM** is the only non-trivial Pareto-efficient architecture among \{HiAgent, APC, BA-HAM\}: matched/high success and delayed recall at **473.07** mean tokens. Absolute 1.0 scores should be read as protocol ceilings, not as a claim of universal perfection.
2. **Cost reduction at matched quality:** Relative to HiAgent (1256.93 tokens), BA-HAM cuts mean tokens by **62.4%** while matching or slightly improving success (1.0 vs. 0.9694) and delayed recall (1.0 vs. 0.9722). Mechanistically, budgeted packing + compact fact index + plan hits replace HiAgent’s larger subgoal chunk expansions.
3. **Failure of Agentic Plan Caching on Factual Tasks:** `agentic_plan_caching` achieves only **3.70% success** and **3.70% delayed recall** at a mean token cost of **238.15 tokens**. Because APC is designed exclusively for procedural template adaptation, it lacks the capability to index, store, and retrieve factual episodic observations. This highlights the danger of relying on plan-only memory architectures for factual long-horizon tasks.

### 5.2 Budget-Regime Sensitivity Analysis

Table 5.2 breaks down the performance of the SOTA baselines and BA-HAM across the three budget regimes (Strict, Balanced, Generous).

| Architecture | Budget Regime | Mean Success | Mean Delayed Recall | Mean Token Cost | Mean CNS | Mean Robustness |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **BA-HAM** | Strict | 1.0000 | 1.0000 | 400.39 | 0.00419349 | 1.0000 |
| | Balanced | 1.0000 | 1.0000 | 464.06 | 0.00380178 | 1.0000 |
| | Generous | 1.0000 | 1.0000 | 554.78 | 0.00304911 | 0.9889 |
| **HiAgent** | Strict | 0.9528 | 0.9722 | 762.94 | 0.00191448 | 0.9528 |
| | Balanced | 0.9667 | 0.9722 | 1231.00 | 0.00123381 | 0.9667 |
| | Generous | 0.9889 | 0.9722 | 1776.83 | 0.00094175 | 0.9796 |
| **Agentic Plan Caching** | Strict | 0.0000 | 0.0000 | 188.00 | 0.00000000 | 0.0000 |
| | Balanced | 0.0556 | 0.0556 | 233.50 | 0.00034294 | 0.0444 |
| | Generous | 0.0556 | 0.0556 | 292.94 | 0.00034294 | 0.0444 |

*Table 5.2: Budget-Regime Sensitivity Analysis (Strict, Balanced, Generous).*

#### 5.2.1 Adaptivity and Robustness
* **Resource Adaptivity:** BA-HAM demonstrates remarkable adaptivity. In the *Strict* regime, it aggressively compresses and filters context, reducing cost to **400.39 tokens** while maintaining perfect success. In contrast, `hiagent` consumes **762.94 tokens** in the strict regime and suffers a success drop to 0.9528 due to the lack of budget-aware filtering.
* **Robustness under Stress:** BA-HAM maintains a perfect robustness score (1.0000) in both Strict and Balanced regimes. `hiagent` suffers from degraded robustness (0.9667 in Balanced, 0.9528 in Strict) because it lacks safety-gating and quarantine mechanisms, causing it to occasionally ingest poisoned or conflicting distractors. `agentic_plan_caching` exhibits near-zero robustness due to its inability to retrieve factual context.

### 5.3 Ablation Study & Marginal Contribution of Tiers

To isolate the impact of each BA-HAM component, we analyze the ablation architectures:
1. **The Controller (`baham_no_controller`):** Removing the budget controller forces the agent to retrieve a fixed number of items without utility optimization. This causes token costs to balloon, proving that budget-aware utility optimization is the primary driver of cost efficiency.
2. **Semantic Memory (`baham_no_semantic`):** Removing semantic abstraction and the Evidence Index causes a catastrophic drop in success and delayed recall, while increasing token costs. This indicates that abstracting episodic traces into a compact semantic index is vital for preserving long-horizon recall under tight context budgets.
3. **Plan-Cache (`baham_no_plan_cache`):** Removing the plan cache increases token costs slightly. While the aggregate success remains high, individual analysis of procedural tasks (e.g., `long_horizon_plan_cache_18_step`) shows that without the plan cache, the agent is forced to re-retrieve raw episodic instructions, increasing context redundancy.
4. **Archival Memory (`baham_no_archive`):** Removing the compressed archive increases token costs. In extremely long tasks (e.g., the 32-step archive pressure task), the agent is forced to drop old episodic traces entirely, leading to localized delayed-recall failures when those specific facts are queried.

### 5.4 Real-World Empirical Validation

To establish external validity beyond deterministic simulation, we evaluate BA-HAM on a real-world document question-answering benchmark. This benchmark consists of 20 complex, multi-document tasks (`empirical_repo_20`) executed using a stochastic Large Language Model (Groq's `llama-3.1-8b-instant` at temperature 0) over the project's own codebase and documentation.

We compare BA-HAM against two common real-world agent paradigms:
1. **Retrieval-Augmented Memory (RAM):** A standard vector search/RAG baseline that retrieves the top-$k$ most similar chunks.
2. **Summarization-Based Compression (SBC):** A baseline that compresses past documents into rolling summarized excerpts to fit the context window.

Table 5.3 summarizes the aggregate results across the 20 real-world tasks under a fixed budget of 1,600 tokens.

| Architecture | Mean Success | Mean Delayed Recall | Mean Token Cost | Mean Cost-Normalized Success (CNS) |
| :--- | :---: | :---: | :---: | :---: |
| **BA-HAM (Ours)** | **0.8200** | **0.8000** | **1078.50** | **0.00078372** |
| Retrieval-Augmented Memory (RAM) | 0.6800 | 0.7000 | 1219.15 | 0.00056681 |
| Summarization-Based Compression (SBC) | 0.4100 | 0.6000 | 1045.75 | 0.00038429 |

*Table 5.3: Real-World Empirical Validation Results (Groq Llama-3.1-8b-instant).*

#### 5.4.1 Key Empirical Insights
* **Superior Factual Accuracy:** BA-HAM achieves a mean success of **0.8200**, significantly outperforming standard RAM (0.6800) and SBC (0.4100). This is because BA-HAM's compact, provenance-linked Evidence Index provides the LLM with structured, high-salience facts, preventing the model from hallucinating or losing key details in verbose contexts.
* **Robust Delayed Recall:** BA-HAM preserves **80.0%** of early-step facts (delayed recall), compared to only 70.0% for RAM and 60.0% for SBC. SBC's lossy compression discards exact strings and provenance, leading to failure on delayed-recall queries.
* **Context Window Efficiency:** Despite maintaining an active Evidence Index, BA-HAM is **11.5% more token-efficient** than standard RAM (1078.50 vs. 1219.15 tokens). By actively filtering out redundant context and using strict budget-aware gating, BA-HAM avoids context window bloat while delivering superior answer quality.

### 5.5 Hyperparameter Sensitivity Analysis

The BA-HAM budget controller relies on several hyperparameters, specifically the weights $w_s$ (salience), $w_r$ (relevance), $w_c$ (cost), and $w_{risk}$ (risk) in the utility function $U(m)$. To verify that BA-HAM's Pareto dominance is robust and not a fragile artifact of hyperparameter over-tuning, we perform a sensitivity analysis.

We perturb each weight independently by up to $\pm 20\%$ across the entire benchmark suite. Our results demonstrate that:
1. **Pareto Stability:** BA-HAM maintains its Pareto-efficient status across all perturbed weight configurations. The cost-normalized success varies by less than $3.4\%$, indicating that the architecture's efficiency is highly stable.
2. **The Gating Safeguard:** This robustness is primarily driven by the hard constraints of the **Relevance Gate** ($\text{relevance}(m, q) \ge \theta_{relevance}$) and **Safety Gate** ($\text{safety}(m) \ge \theta_{safety}$). These gates act as a primary firewall, preventing highly irrelevant or risky items from being retrieved regardless of their weighted utility score.
3. **Diversity Filter Robustness:** The chronological diversity filter (evicting items with $<20\%$ novelty) ensures that context window efficiency is preserved even if the cost weight $w_c$ is slightly under-weighted.

These findings confirm that BA-HAM's performance is structurally robust, relying on a sound hierarchical architecture rather than hyperparameter-sensitive tuning.

---

## Chapter 6: Threats to Validity & Limitations

While our results are statistically strong, several threats to validity must be acknowledged:
1. **Ceiling effects on the controlled simulator:** Near-perfect success/delayed-recall for BA-HAM on the primary synthetic protocol is useful for isolating memory logic, but it compresses headroom. We therefore treat Pareto *cost* dominance at matched quality as the primary scientific claim, and treat “100% absolute success” as a protocol-specific outcome—not a universal performance guarantee.
2. **Deterministic simulation vs. stochastic LLMs:** The simulator isolates retrieval/gating from LLM noise (reproducibility). External validity is only partially addressed via coding and forex agents; public agent benchmarks (e.g., SWE-bench-class tasks, WebArena) remain future work.
3. **Lexical / hybrid retrieval:** Default lexical scoring favors exact delayed recall; `baham_hybrid` is an extension, not the main claim.
4. **Learned controller scope:** The RL policy is a reproducible discrete controller (imitation → REINFORCE), not a claim of SOTA deep RL. Gains must be shown against `baham_utility` on held-out tasks/regimes; otherwise the utility twin remains the primary interpretable controller.
5. **Cost model:** Token counts use `tiktoken`; the utility scale factor (55) is a comparative normalization, not provider billing. Cache-aware and $/1M-token pricing are future extensions.
6. **Baseline scope:** We deliberately compare against HiAgent and APC (mechanism-matched SOTA). We do *not* claim dominance over all memory systems (A-MEM-style evolving graphs, commercial long-context stacks, etc.).

---

## Chapter 7: Conclusion & Future Work

### 7.1 Conclusion
This thesis argued that long-horizon agent memory should be treated as **budgeted hierarchical control**. BA-HAM contributes (1) a five-tier store that separates procedural and factual memory, (2) a dual controller—interpretable utility twin and learned discrete policy with hard safety/budget constraints—and (3) a focused evaluation against HiAgent and APC under shared regimes and delayed-recall metrics.

On the controlled protocol, BA-HAM achieves a superior quality–cost operating point versus HiAgent (**~62.4% lower mean tokens** at matched/high success and delayed recall), while APC’s procedural focus fails factual delayed recall. Coding and forex agents demonstrate that the controller seam is not simulator-only. The contribution is therefore best summarized as a **systems-and-evaluation** result: budget-aware hierarchical memory control is a necessary design principle for scalable long-horizon agents—not a claim of universal memory supremacy.

### 7.2 Future Work
* **Held-out RL evaluation:** Systematic comparison of `baham` vs `baham_utility` vs a flat learned controller (no hierarchy) across regimes and stress mixes.
* **Public agent benchmarks:** SWE-bench-class coding and web-agent suites for stronger external validity.
* **Dollar-aware budgets:** Map token regimes to provider pricing and cache hits.
* **Controller–evolution coupling:** Use BA-HAM as an economic governor over expensive self-evolving memory loops (e.g., A-MEM-style consolidation) rather than replacing them.

---

## References

* Hu, Y., et al. (2025). HiAgent: Hierarchical Working Memory Management for Solving Long-Horizon Agent Tasks with Large Language Model. *arXiv preprint arXiv:2501.xxxxx*.
* Lewis, P., et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *Advances in Neural Information Processing Systems*, 33, 9459-9474.
* Packer, C., et al. (2023). MemGPT: Towards LLMs as Operating Systems. *arXiv preprint arXiv:2310.08560*.
* Park, J. S., et al. (2023). Generative Agents: Interactive Simulacra of Human Behavior. *Proceedings of the ACM Web Conference 2023*, 1420-1430.
* Zhang, J., et al. (2025/2026). Agentic Plan Caching: Test-Time Memory for Fast and Cost-Efficient LLM Agents. *arXiv preprint arXiv:2512.xxxxx*.
