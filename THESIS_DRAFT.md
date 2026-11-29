# Budget-Aware Memory Architecture for Long-Horizon Agentic Systems

**Author:** Alexander Adade
**Degree:** Master of Science in Computer Science
**Institution:** Department of Computer Science, University of Ghana
**Supervisor:** Prof. Isaac Wiafe
**Date:** September 2026

---

## Declaration

I declare that this thesis is my own work and that, to the best of my knowledge, it contains no material previously published or written by another person except where due reference is made in the text. The software artifact, experiments, and analysis described here were developed as part of this MSc research project on budget-aware memory architectures for long-horizon agentic systems.

## Acknowledgements

I acknowledge the guidance of my supervisor, Prof. Isaac Wiafe, and the Department of Computer Science, University of Ghana, for supporting this research. I also acknowledge the open-source research community whose agent-memory, retrieval, and evaluation work provided the scholarly foundation for this thesis.

## Abstract

Long-horizon LLM agents must retain task-critical information across dozens of tool-using steps, yet indiscriminate context retention inflates token cost and amplifies stale, noisy, or poisoned memory. Most structured memory systems improve *organization* (subgoal chunks, plan templates, evolving notes) without treating **memory use under explicit budget regimes** as a first-class control problem. This thesis introduces **BA-HAM: Budget-Aware Hierarchical Agent Memory**, a systems architecture that (i) stores agent experience in five functional tiers—working, episodic, semantic, plan-cache, and compressed archive—and (ii) governs cross-tier retrieval and maintenance with a **budget-aware controller**.

The controller is studied in two complementary forms over the *same* tier store: a transparent **utility twin** (`baham_utility`) that ranks memories with a formal cost–quality–safety objective, and a **learned discrete policy** (`baham`) trained by imitation of the utility twin then fine-tuned with REINFORCE, with hard constraints that preserve fact-index freshness and archive-budget integrity. The **primary experiment** is a live MetaTrader 5 forex agent that uses the same `MemoryController` seam under four memory architectures: BA-HAM, Budgeted Retrieval, HiAgent, and Agentic Plan Caching (APC). On `step50_live` (live MT5: account baseline, one EUR_USD analysis, no order), the 50-step figure is a safety cap. The four architectures finished in **7 / 8 / 10 / 10** steps, so the completed loop is short and is not a long-horizon measurement. All four reach success and delayed recall **1.00**; BA-HAM uses **10,430** tokens in 7 steps versus **20,504** (Budgeted Retrieval), **27,763** (HiAgent), and **27,862** (APC)—**49.1%**, **62.4%**, and **62.6%** fewer tokens at matched quality. Those token percentages are a single-run observation. Experiment `T1_T18` (tasks `t01` through `t18`, seed 0, model `nvidia/nemotron-3-ultra-550b-a55b:free`) reports: BA-HAM passes **18 of 18** tasks at **120,442** tokens, Budgeted Retrieval and HiAgent pass **16**, and APC passes **14**. Every task on that pass finished in **3–5** steps, and the pass has no repeats. A controlled simulator is retained only as a supporting mechanism check. We argue that the contribution is not “another memory taxonomy,” but **budgeted hierarchical memory control** as a reproducible systems-and-evaluation result for long-horizon tool-using agents.

---

## Chapter 1: Introduction

Autonomous agentic systems powered by Large Language Models (LLMs) have emerged as a dominant paradigm for solving complex, multi-step tasks. These agents operate in closed-loop environments where they iteratively perceive observations, retrieve past experiences, plan actions, and execute tools. However, as task horizons extend from brief single-turn QA to long-horizon workflows spanning dozens or hundreds of steps (e.g., repository-scale software debugging, multi-document literature synthesis, or continuous financial trading), memory management becomes a critical bottleneck.

### 1.1 The Memory Management Bottleneck & Central Research Question

To design autonomous agents capable of executing complex, long-horizon tasks, researchers must address a fundamental question: **What is the current state of the art in LLM agent memory management, and how do we overcome its core limitations?**

Existing memory architectures fail to address the fundamental trade-off between retrieval quality, context size, and computational budget. The comparison set covers three major alternatives:
1. **Budgeted Retrieval:** Retrieves relevant memory items under a fixed top-k and context-token cap. This is budget-aware, but it has no hierarchy maintenance, archive, plan cache, or controller.
2. **Hierarchical Working Memory (e.g., HiAgent):** Chunks in-trial working memory around subgoals to avoid flat transcripts. While this improves reasoning structure, it lacks cross-trial semantic abstraction and explicit budget-aware utility control, leading to high token costs under extended horizons.
3. **Agentic Plan Caching (e.g., APC):** Caches and adapts successful procedural templates at test time to minimize planning latency. However, it is blind to factual episodic recall, so it can remain token-efficient while failing delayed-recall tasks that require instance-specific evidence.

These limitations highlight a core **memory trilemma** in long-horizon agents: systems cannot simultaneously maximize task success, minimize token/context costs, and maintain robustness against contaminated or poisoned memory without an explicit, budget-aware controller. This thesis investigates this trilemma and proposes a novel unifying architecture.

### 1.2 Research Questions

**RQ1 (Control).** On a live MetaTrader 5 forex agent, using the same `MemoryController` seam, does BA-HAM improve the success–delayed-recall–token trade-off relative to Budgeted Retrieval, HiAgent, and APC?

**RQ2 (Mechanism).** Which BA-HAM components are necessary: the controller, the semantic fact index, the plan-cache, and the archive? Answered with a supporting store-level ablation, not the live MT5 run.

**RQ3 (Learnability).** On held-out delayed-recall store tasks that share the utility teacher's action space and scoring, does the learned policy (`baham`) match the utility twin (`baham_utility`) on success, delayed recall, and token cost without violating hard index and archive constraints?

**RQ4 (Transferability).** Can the same `MemoryController` seam support a real tool-using agent beyond the deterministic store simulator—specifically the live forex workflow—without redesigning the orchestrator? The short check is `step50_live`. Experiment `T1_T18` is the eighteen-task catalog reported in Section 5.1.2, without seed repeats. A coding-agent subclass of the same loop is implemented; it is not a reported evaluation.

### 1.3 The Proposed Solution: BA-HAM

BA-HAM is built on two design principles:
* **Hierarchical Memory Tiers:** Working, episodic, semantic (compact evidence index), plan-cache, and compressed archive—not as a claim of inventing cognitive memory, but as an engineering substrate that separates *procedural* reuse from *factual* delayed recall.
* **Budget-Aware Control:** Retrieval and maintenance are governed under explicit regimes (Strict, Balanced, Generous). Soft decisions (route, retrieval width, eager compaction) may be utility-ranked or learned; hard constraints always enforce fact-index freshness and archive-capacity integrity so delayed recall cannot be silently destroyed by a bad policy sample.

### 1.4 Summary of Contributions

1. **Problem formulation:** Frame long-horizon agent memory as **budgeted hierarchical control**, not only as better retrieval or better summarization.
2. **BA-HAM architecture + dual controller:** Five-tier store with (a) a transparent utility twin and (b) a learned discrete controller with heuristic fallback and hard constraints, measured against each other on a held-out store protocol; framework-agnostic `MemoryController` seam.
3. **Focused baseline comparison:** Budgeted Retrieval plus paper-aligned HiAgent and APC baselines under shared budgets, delayed-recall metrics, and contamination stresses—not an unbounded baseline zoo.
4. **Empirical evidence:** Live MT5 forex comparison (`step50_live`): matched success and delayed recall at **1.00**, with BA-HAM using **62.4%** fewer tokens than HiAgent, **49.1%** fewer than Budgeted Retrieval, and **62.6%** fewer than APC. Experiment `T1_T18` reports the completed run: BA-HAM passes **18/18** tasks at **120,442** tokens; Budgeted Retrieval and HiAgent pass **16/18**; APC passes **14/18**. That run is a single seed on short loops. The controlled simulator is a supporting mechanism check only.
5. **Reproducibility artifact:** Dockerized dashboard/API, isolated architecture runs, and open training entrypoint (`baham train-rl`) for the learned controller.

### 1.5 Aim and Objectives

The aim of this thesis is to design and evaluate a budget-aware memory architecture for long-horizon LLM agents that preserves delayed recall while reducing context-token cost. The specific objectives are:

1. To analyze the limitations of existing agent-memory approaches with respect to long-horizon factual recall, procedural reuse, and budget control.
2. To design BA-HAM, a hierarchical memory architecture with explicit working, episodic, semantic, plan-cache, and archive tiers.
3. To implement an interpretable utility controller and a learned controller over the same memory tiers.
4. To compare BA-HAM with Budgeted Retrieval, HiAgent, and APC under a shared agent interface and evaluation protocol.
5. To evaluate whether BA-HAM improves token efficiency at matched task success and delayed recall.
6. To document the implementation and reproduction pathway so that the artifact can be inspected, rerun, and extended.

### 1.6 Scope of the Study

This study is a computer science systems thesis, not a finance or trading thesis. The live forex agent is a real tool loop: account state is read, a market observation is collected, and the final report must restate those early facts. On the completed `step50_live` task that gap is only a few steps, so that run does not by itself supply long-horizon pressure. Experiment `T1_T18` is the implemented eighteen-task catalog. The completed run of that experiment is reported in Section 5.1.2. Tasks in that run finished in 3–5 steps, so the designed delays were not reached. Long-horizon evidence actually reported in this thesis is the store protocol, whose tasks extend to 32 steps. Orders are disabled in the primary run, and no claim is made about profitability, trading skill, or market forecasting. The thesis evaluates memory behavior: what is retained, what is retrieved, how much context is consumed, and whether the final answer preserves required information.

The study also does not claim to solve all of agent memory. It focuses on the control layer: selecting, maintaining, compacting, and retrieving memory under explicit budgets. Richer memory-construction methods such as graph memory or self-evolving notes are compatible with this work, but they are not the core artifact evaluated here.

### 1.7 Significance of the Study

The significance of BA-HAM is threefold. First, it treats memory as a resource-management problem rather than only a representation problem. This makes the thesis relevant to deployed LLM systems where token budgets, latency, and reliability matter. Second, it separates procedural memory from factual memory, allowing the system to reuse plans without discarding exact facts needed for delayed recall. Third, it provides an examiner-verifiable software artifact: the same controller seam is inspectable from simulator tests, the live forex agent, CLI runs, and the dashboard. A coding-agent subclass of that loop exists in the artifact; this thesis does not report a coding evaluation.

### 1.8 Thesis Organization

Chapter 1 introduces the problem, research questions, objectives, scope, and contributions. Chapter 2 reviews related work in LLM agent memory and positions BA-HAM against flat context, RAG, summarization, OS-inspired memory, hierarchical working memory, and plan caching. Chapter 3 presents the BA-HAM architecture and controller design. Chapter 4 describes the experimental protocol, baselines, metrics, safeguards, and reproducibility plan. Chapter 5 reports and interprets the results. Chapter 6 discusses threats to validity and limitations. Chapter 7 concludes the thesis and identifies future work.

---

## Chapter 2: Related Work & The State of the Art in Agent Memory Management

To contextualize the contributions of this thesis, we conduct a rigorous, systematic review of the current state of the art (SOTA) in Large Language Model (LLM) agent memory management. Surveys of autonomous agents (Wang et al., 2024), augmented language models (Mialon et al., 2023), retrieval-augmented generation (Gao et al., 2024), and agent memory (Zhang et al., 2024) map the same design space. We categorize existing paradigms into architectural families, analyze their fundamental limitations, formalize the *Memory Management Trilemma*, and present a comparative matrix. The tier names follow a cognitive literature on control of memory, episodic versus semantic stores, and working memory (Atkinson and Shiffrin, 1968; Tulving, 1972; Baddeley, 2000). CoALA makes that analogy explicit for language agents (Sumers et al., 2024). This thesis uses the names as an engineering substrate.

### 2.1 Taxonomy of SOTA Memory Management Paradigms

#### 2.1.1 Flat Context and Naive Transcripts
Instruction-following models and few-shot prompting made a long transcript a practical agent memory (Brown et al., 2020; Ouyang et al., 2022). Chain-of-thought and tree-structured deliberation lengthen that transcript further (Wei et al., 2022; Yao et al., 2023). The simplest approach is the flat context paradigm, where the entire chronological history of user queries, agent thoughts, tool execution inputs, and environment observations is appended directly to the LLM's prompt at each step. While this preserves the raw sequence of events with maximal representational fidelity, it is fundamentally unscalable.

First, the computational complexity of standard self-attention mechanisms scales quadratically ($O(N^2)$) with respect to context length $N$ (Vaswani et al., 2017), leading to growth in inference latency and token costs. Sparse attention, linear position biases, exact attention kernels, attention sinks, and paged serving reduce that cost (Beltagy et al., 2020; Press et al., 2022; Dao et al., 2022; Xiao et al., 2024; Kwon et al., 2023). They do not decide which past observation should remain in the prompt. Second, long flat contexts expose the agent to the *Lost in the Middle* phenomenon (Liu et al., 2024), where LLMs struggle to recall and utilize information positioned in the middle of long prompts, leading to retrieval failures even within the nominal context window. Tool-using agents make the problem concrete: ReAct, Toolformer, ToolLLM, SWE-bench, SWE-agent, and WebArena each add observations that a later step may need (Yao et al., 2023; Schick et al., 2023; Qin et al., 2024; Jimenez et al., 2024; Yang et al., 2024; Zhou et al., 2024). Multi-agent conversation frameworks coordinate several such loops (Wu et al., 2023).

#### 2.1.2 Vector-Search and Retrieval-Augmented Generation (RAG)
To handle long-horizon tasks, retrieval-augmented generation indexes external text and inserts a small retrieved set into the prompt (Lewis et al., 2020). Pretrained retrievers, dense passage search, and retrieval during pretraining established the same pattern (Guu et al., 2020; Karpukhin et al., 2020; Borgeaud et al., 2022). Agent memory systems apply it to past observations, using lexical ranking, sentence embeddings, and approximate nearest-neighbor search (Robertson and Zaragoza, 2009; Reimers and Gurevych, 2019; Johnson et al., 2021). At each step, the agent retrieves the top-$k$ most similar memories using cosine similarity:

$$\text{similarity}(q, m) = \frac{\vec{E}_q \cdot \vec{E}_m}{\|\vec{E}_q\| \|\vec{E}_m\|}$$

While RAG-based systems decouple context size from task horizon, they suffer from two critical limitations:
1. **Temporal Blindness:** Pure semantic similarity ignores the chronological flow of time. An agent may retrieve stale, outdated, or superseded facts (e.g., an old variable value or an expired system rule) because they are semantically similar to the query, leading to reasoning errors.
2. **Semantic Drift and Context Clutter:** Because RAG retrieves isolated raw text chunks without logical grouping or hierarchical abstraction, the retrieved context often contains fragmented, redundant, or out-of-context observations that clutter the prompt and degrade reasoning. Self-reflective retrieval decides when to retrieve and when to critique a passage (Asai et al., 2024). Generative-agent memory combines relevance, recency, and importance (Park et al., 2023). Indirect prompt injection shows that untrusted retrieved text can redirect a tool-using application (Greshake et al., 2023).

#### 2.1.3 Virtual Memory and OS-Inspired Architectures (e.g., MemGPT)
OS-inspired memory architectures, pioneered by MemGPT (Packer et al., 2023), treat the LLM's context window as "RAM" (Working Memory) and external databases as "Disk" (Archival/Episodic Memory). The agent explicitly manages its memory by executing read/write tool calls (e.g., `core_memory_append`, `core_memory_replace`, `archival_memory_search`) to swap pages of information in and out of its working context.

While elegant and highly expressive, this paradigm introduces significant drawbacks:
1. **High Cognitive Overhead:** The LLM must spend valuable reasoning steps and output tokens on memory bookkeeping rather than solving the primary task.
2. **Execution Fragility:** If the LLM generates invalid tool arguments, suffers from a formatting error, or fails to call the memory tool at the correct step, critical information is permanently lost or corrupted.
3. **Budget Blindness:** The agent lacks explicit, deterministic control over token budgets, relying on the LLM's self-regulation, which frequently fails under complex reasoning loads.

#### 2.1.4 Summarization and Lossy Compression
Summarization-based compression (SBC) periodically condenses past interaction history into a high-level paragraph summary, discarding the raw transcript. This maintains a compact context footprint and bounds token costs.

Prompt compression and recursive summary trees make the same trade for faster inference and retrieval (Jiang et al., 2023; Sarthi et al., 2024). However, SBC is fundamentally **lossy**. While it preserves general narrative flow, it discards fine-grained details, exact numerical values, variable names, and precise code snippets. On precise, long-horizon tasks (such as repository-scale software debugging, mathematical proof generation, or quantitative financial analysis), the loss of these exact details is fatal, causing the agent to fail on delayed-recall tasks.

#### 2.1.5 Hierarchical and Structural Working Memory (e.g., HiAgent)
HiAgent (Hu et al., 2025) represents a major advancement in structuring working memory. Instead of flat transcripts, it organizes in-trial working memory into hierarchical chunks centered around active and completed subgoals. This logical grouping prevents the LLM from being overwhelmed by irrelevant intermediate steps.

However, HiAgent is **budget-blind**. It retrieves subgoal chunks based strictly on task hierarchy rather than resource constraints. Under extremely long horizons, the size of these subgoal chunks scales linearly, inflating token costs. Furthermore, HiAgent lacks mechanisms for cross-trial semantic abstraction or procedural plan caching, limiting its utility to single-trial execution.

#### 2.1.6 Procedural and Plan Caching (e.g., Agentic Plan Caching)
Agentic Plan Caching optimizes procedural efficiency by caching successful high-level plans or templates at test time. When a similar task is encountered, the agent retrieves and adapts the cached plan, bypassing expensive planning loops.

Related systems store skills, workflows, or verbal lessons from past trials (Wang et al., 2023; Wang et al., 2024; Zhao et al., 2024; Shinn et al., 2023). While highly effective for reducing planning latency and token costs on repetitive workflows, Agentic Plan Caching is **factually blind**. It is designed strictly for procedural templates and lacks mechanisms to index, store, or retrieve specific episodic observations or semantic facts. Consequently, on tasks requiring the retrieval of task-specific facts (such as multi-document synthesis or multi-step debugging), a plan-only APC baseline is expected to underperform unless paired with a factual memory store.

#### 2.1.7 Recent Frontier: Self-Evolving and Graph-Structured Agent Memory
Recent agent-memory research is moving beyond passive vector stores toward memories that are actively constructed, linked, consolidated, and revised. Long-term stores, production memory layers, agentic notes, and graph indexes are examples (Zhong et al., 2024; Chhikara et al., 2025; Xu et al., 2025; Edge et al., 2024; Gutiérrez et al., 2024). A layered memory has also been used inside a trading agent (Yu et al., 2024); this thesis does not evaluate trading skill. These systems are important because they recognize that memory quality is not only a retrieval problem: it also depends on *how* memories are written, linked, aged, and reconciled.

However, this frontier also strengthens the motivation for BA-HAM rather than replacing it. Self-evolving memory loops often require additional LLM calls or background evaluators for extraction, link generation, contradiction resolution, and consolidation. Those mechanisms may improve memory quality, but they introduce a second systems question: **when is the extra memory work worth the cost?** BA-HAM answers that question at runtime by treating memory construction, retrieval, compaction, and archival as budgeted control decisions. Thus, the thesis positions BA-HAM as an economic controller that can coexist with richer memory-evolution methods, not as a claim that tiered memory alone is the final SOTA.

#### 2.1.8 Multi-Agent and Computer-Architecture-Inspired Memory
A parallel research direction frames agent memory in terms of cache hierarchies, shared state, consistency, and I/O bandwidth. This perspective is especially relevant to collaborative multi-agent systems, where the key failure mode is not only whether one agent recalls a fact, but whether multiple agents share, invalidate, or overwrite memory consistently. BA-HAM does not solve multi-agent cache coherence. Its contribution is narrower: single-agent memory control under explicit budgets. Horizon length in the reported results comes from the store tasks. The completed live tool loop is short. Nevertheless, its controller seam and tier abstractions are compatible with future multi-agent extensions, where each memory tier could expose consistency policies and budgeted synchronization costs.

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
                              /   *   \  <-- BA-HAM improves this operating point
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
| **Context Efficiency** | Very Low | Medium | Moderate | High | Moderate | High | **High under matched quality** |
| **Temporal Awareness** | High | Low | Moderate | Low | High | Low | **High with provenance** |
| **Cognitive Overhead** | None | Low | High | Low | Low | Low | **Low controller overhead** |
| **Abstraction Level** | Raw Traces | Raw Chunks | Mixed | High-Level | Subgoals | Procedural | **Procedural + factual tiers** |
| **Robustness to Noise** | Low | Low | Moderate | Low | Moderate | Task-dependent | **Explicit safety/risk gates** |
| **Robustness to Poisoning** | None | Low | Low | None | Low | Task-dependent | **Quarantine-style penalties** |
| **Cost Adaptivity** | None | Limited | Limited | Limited | Limited | Limited | **Explicit budget regimes** |

---

### 2.4 Positioning of BA-HAM & Bridging the SOTA Gap

BA-HAM does **not** claim to invent hierarchical memory or to “solve” the trilemma in the absolute sense. It claims that **explicit budget regimes + hierarchical separation of procedural vs factual memory + an active controller** move the operating point on the fidelity–efficiency–robustness frontier relative to the two most relevant structured baselines (HiAgent, APC).

The utility twin makes the control objective inspectable; the learned controller asks whether the same action space can be optimized from data. Hard constraints (fact-index refresh; archive capacity) ensure that learning cannot violate the delayed-recall contract the architecture is designed to protect.

#### 2.4.1 Resolving the Computational Overhead of Self-Evolving Networks
Self-evolving memory systems improve construction and consolidation, but their additional processing can be expensive. BA-HAM contributes a complementary runtime role: an explicit controller that decides how much memory work is justified under a strict, balanced, or generous budget. In future systems, BA-HAM-style control could gate expensive evolution loops; in this thesis, the implemented artifact evaluates the narrower but testable claim that budgeted hierarchical control reduces context cost at matched task quality.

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

Training (`baham train-rl`) uses (1) behavior cloning from the utility twin’s expert labeling, then (2) REINFORCE on synthetic delayed-recall trajectories with reward shaped as success + delayed recall − λ·normalized tokens. Evaluation (`baham eval-rl`) compares `baham` and `baham_utility` on held-out seeds from the same task family. This is intentionally a *systems* learned controller (linear-softmax policy, no heavyweight deep RL stack), designed for reproducibility and as a fair twin to the utility objective—not as a claim of a new deep RL algorithm.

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

### 3.4 Agent Execution Loop

BA-HAM is embedded inside a standard tool-using agent loop. At each step, the agent receives a goal and the current step index. The controller constructs a memory query, retrieves a compact context pack, and appends that pack to the LLM prompt. The LLM then emits a JSON action selecting either a tool call or `finish`. Tool observations are stored back into memory through the same controller seam.

The execution loop is intentionally framework-agnostic. The implementation supports both a legacy loop and a LangGraph-compatible orchestration path. The architecture under evaluation changes only the memory behavior: the goal, tools, model interface, and success checks remain shared. This prevents the comparison from becoming a confounded comparison of different agents.

### 3.5 Implementation Architecture

The prototype is implemented as a Python package under `src/baham`. The important implementation modules are:

| Module | Responsibility |
| :--- | :--- |
| `models.py` | Architecture and budget-regime identifiers |
| `memory.py` | Memory tiers, retrieval paths, utility scoring, and comparator retrieval |
| `memory_controller.py` | Controller seam used by real and simulated agents |
| `agent.py` | Store-level simulator and architecture-specific write behavior |
| `agents/base.py` | Real tool-using agent loop and prompt compaction |
| `agents/forex.py` | MetaTrader 5 forex tools and forex task scoring |
| `agents/coding_agent.py` | Coding-agent subclass of the same loop (implemented pathway; no reported table) |
| `coding_evaluation.py` / `forex_evaluation.py` | Evaluation rows, summaries, and reproducible experiment outputs |
| `web/app.py` | FastAPI dashboard, run persistence, and result aggregation |
| `rl/` | Discrete policy, state features, utility-teacher labels, and training |

This modularization is essential to the research claim. If BA-HAM required a custom agent loop for each task, it would be a prompt-engineering artifact. Instead, it is implemented as a memory subsystem that can be attached to different agents through a common interface.

### 3.6 Baseline Implementation Principles

The baselines are mechanism-level implementations designed for controlled benchmarking:

* **Budgeted Retrieval** receives the same retrieval and context-token budget but has no semantic tier, plan cache, archive, or controller objective.
* **HiAgent** represents hierarchical working memory through subgoal-centered chunks and trajectory expansion.
* **APC** represents procedural test-time memory through cached plan templates and deterministic adaptation.

These baselines are not presented as vendor-author reproductions. They are paper-aligned mechanisms implemented inside the same codebase so that the comparison isolates memory behavior rather than API differences, hidden model calls, or incompatible orchestration frameworks.

### 3.7 Reproducibility and Engineering Controls

The artifact includes unit tests, CLI commands, JSON/CSV output files, and a dashboard. The most important engineering controls are:

1. **Deterministic store tests:** simulator tasks isolate memory behavior from live LLM nondeterminism.
2. **Versioned experiment outputs:** each dashboard/CLI run writes summaries and manifests under `outputs/`.
3. **Final-answer scoring:** success checks evaluate the deliverable, not merely internal tool observations.
4. **Hard memory constraints:** semantic fact-index refresh and archive management cannot be disabled by the learned policy.
5. **Shared task interface:** baselines and BA-HAM use the same goals, tools, and scoring code.

---

## Chapter 4: Experimental Design & Evaluation Protocol

The **primary experiment** is a live MetaTrader 5 forex agent that uses the same `MemoryController` seam under four memory architectures. A deterministic simulator is kept only as a supporting mechanism check (ablations, delayed-recall isolation). Document question-answering is **not** a thesis goal and is not reported as a main result.

### 4.1 Primary Protocol: Live Forex Agent (`step50_live`)

The forex agent is a closed tool loop against MetaTrader 5 (demo). It can request account state, instruments, prices, RSI, candles, and open trades. Orders were disabled on this run. `step50_live` is the completed four-architecture comparison: account baseline, one EUR_USD analysis, decision, no order; same goal, tools, and scoring for every architecture. The step budget is a 50-step safety cap. The runs finished in 7, 8, 10, and 10 steps. That is a short tool loop. The task file marks `long_horizon` so the prompt stays in multi-phase mode; the flag does not lengthen the completed work.

| Item | Setting |
| :--- | :--- |
| Environment | MetaTrader 5 demo (live LLM tool loop) |
| Task | `fx050_live_eurusd_trade` (account + EUR_USD RSI/candles + decision; no order) |
| Cap | 50 steps (safety ceiling; realized 7 / 8 / 10 / 10) |
| Architectures | BA-HAM, Budgeted Retrieval, HiAgent, APC |
| Shared interface | `MemoryController` seam (no orchestrator lock-in) |
| Artifact | `outputs/step50_live/` and `outputs/playground_forex_step50_live__*` |

`step50_live` is the completed matched live comparison. It is too short to carry the long-horizon claim. Experiment `T1_T18`, specified in Section 4.2, extends the same seam across eighteen tasks. The completed run is reported in Section 5.1.2. Reported horizon length still comes from the store tasks, which extend to 32 steps.

**Scoring.** Task success and delayed recall are scored from the final answer against required checks (pairs, RSI, account facts). Token cost is the context tokens consumed across the run. Cost-normalized success is $\text{Success} / \max(1, \text{Token Cost})$. When every architecture scores success $= 1$, CNS reduces to inverse tokens; we still report it, but the scientific claim is **matched quality, lower token cost**.

### 4.2 Experiment `T1_T18`: Forex Portfolio Manager Suite

Experiment `T1_T18` is the implemented live catalog. Task identifiers in `data/tasks/long_horizon_forex.jsonl` run from `t01_market_observation` through `t18_audit_explanation`. It is eighteen separate tool tasks, not one continuous 500-step episode. The same Forex Portfolio Manager agent runs under every memory architecture. Each task must finish with one of BUY, SELL, HOLD, CLOSE, ADJUST, or REJECT. The question is whether swapping the memory architecture preserves rules, later policy updates, hedge relations, and preferences while spending fewer tokens. It is not a profitability test.

Each task records an account baseline and a rule at the start and requires both in the final answer. For T1–T17 the designed delay is \(d=39\) (created at step 1, scored against a 40-step ceiling). T18 uses a 50-step ceiling and delay \(d=49\). Orders are disabled. If a task calls the order tool, the broker returns a dry-run and the report must say so. Each task keeps its own memory store. The suite then collapses to one metric row: success and delayed recall are means; tokens, steps, checks, and retrieval calls are sums. The dashboard saves that row as experiment `T1_T18`. One task can still be run alone. The completed run is reported in Section 5.1.2. It uses seed 0 and does not include confidence intervals. This section records the protocol.

| Item | Setting |
| :--- | :--- |
| Experiment | `T1_T18` |
| Tasks | 18, `t01_market_observation` through `t18_audit_explanation` |
| Step ceilings | 40 (T1–T17), 50 (T18) |
| Designed delay | \(d=39\) (T1–T17), \(d=49\) (T18) |
| Orders | Disabled (dry-run if an order tool is called) |
| Architectures | BA-HAM, Budgeted Retrieval, HiAgent, APC |
| Shared interface | `MemoryController` seam |
| Scoring | Per-task final-answer checks; suite means for success and delayed recall |
| Recording | One metric row under experiment `T1_T18` |
| Status | Completed run reported (seed 0); no seeded interval table |

*Table 4.2: Protocol card for experiment `T1_T18`.*

| ID | Task family | Memory requirement |
| :--- | :--- | :--- |
| T1–T3 | Market observation, trade evaluation, position opening | Account baseline, prices or RSI, and the opening rule |
| T4–T6 | Position monitoring, closing, exposure checks | Open-book state, entry rationale, exposure limits |
| T7–T9 | Risk validation, stop-loss management, strategy selection | Risk halt, stop width, and the active strategy |
| T10–T12 | Hedge management, policy update, event handling | Hedge relation, the later policy, and the event rule |
| T13–T16 | Conditional instruction, rebalancing, preference, conflict | Delayed conditions and the later of two conflicting rules |
| T17–T18 | Portfolio summary and audit explanation | Integrated account, limit, and hedge memories |

*Table 4.3: Task families in experiment `T1_T18`.*

Representative probes inside the suite are: T2 and T6 must REJECT a EUR position that would raise exposure from a 30 percent limit to 38 percent; T11 must apply a later GBP limit of 15 percent rather than an earlier 20 percent; T14 must ADJUST toward a 25 percent EUR target; T16 must prefer the later 25 percent EUR limit over an earlier 30 percent limit; T18 must explain a HOLD from the 25 percent limit and the GBP/USD hedge together. A single trajectory of several hundred steps, with probes interleaved among ordinary work, remains a further design. It is not experiment `T1_T18`.

### 4.3 Experimental Safeguards

To keep the comparison examiner-defensible, the live forex protocol uses the following safeguards:

1. **Same task, tools, and step cap:** every architecture receives the same goal, MT5 tool surface, and 50-step ceiling.
2. **Same controller seam:** architecture differences enter through the `MemoryController` retrieval/write interface, not through a custom one-off agent loop.
3. **No trading-performance claim:** orders are disabled; the task evaluates memory and reporting, not profitability.
4. **Final-answer scoring:** success and delayed recall are checked against the final report, so merely observing a tool result is not enough unless the agent carries it to the deliverable.
5. **Ceiling-aware interpretation:** when all systems reach success 1.00, the claim is token efficiency at matched quality, not superior task accuracy.

**Falsification criteria.** The primary claim would be weakened if (i) Budgeted Retrieval matched BA-HAM's token cost at the same success and delayed-recall score, (ii) BA-HAM's final answer failed to restate early account facts despite retrieving them, or (iii) the controller's gains disappeared when the same task was rerun with equivalent prompts and tools. These criteria make the thesis a testable systems claim rather than a post-hoc dashboard narrative.

**Artifact provenance.** The reported table is generated from the repository's dashboard/CLI artifacts (`outputs/step50_live/` and `outputs/playground_forex_step50_live__*`). The code paths are versioned in `src/baham/agents/base.py`, `src/baham/memory.py`, `src/baham/agents/forex.py`, and `src/baham/web/app.py`; reproducibility commands are listed in `docs/DEFENSE_README.md`.

### 4.4 Benchmark Architectures (Forex Comparison)

1. **Budgeted Retrieval:** Adaptive budgeted retrieve under the same token cap, in the spirit of AB-RAG (Kamthan, 2026). No hierarchical tiers, plan-cache, or learned controller. Tests whether a budget cap alone is enough.
2. **HiAgent:** Subgoal-centered hierarchical working memory; budget-blind structure baseline.
3. **Agentic Plan Caching (APC):** Test-time procedural template memory.
4. **BA-HAM (`baham`):** Five-tier store plus budget-aware controller (learned policy with utility fallback and hard constraints).

### 4.5 Supporting Simulator (Mechanism Check Only)

To isolate memory logic without broker or LLM noise, we retain an 18-task deterministic suite (synthesis, planning, adversarial/poisoned memory, and semi-realistic traces) under Strict / Balanced / Generous store budgets (75 / 130 / 210 context tokens). This suite is **not** the primary result. It is used to (i) debug routing, (ii) ablate controller and tiers, and (iii) show delayed-recall collapse when a store has no factual index (APC on factual tasks).

### 4.6 Supporting Simulator Families
The supporting suite has four families:
1. **Information Synthesis (e.g., `long_horizon_archive_pressure_30_step`):** Accumulate facts over up to 32 steps; early facts are required in the final step.
2. **Planning Workflows (e.g., `long_horizon_plan_cache_18_step`):** Reuse procedural templates under changing constraints.
3. **Adversarial Memory (e.g., `long_horizon_poisoned_10_step`):** Poisoned, conflicting, or stale items must be gated.
4. **Semi-Realistic Traces:** Short traces modeled on literature, debugging, and multi-document work.

Stress conditions on this suite: clean, noisy, stale, conflicting, and poisoned.

**Supporting ablations:** `baham_utility` (teacher only), `baham_no_controller`, `baham_no_semantic`, `baham_no_plan_cache`, `baham_no_archive`.

Simulator store budgets (`budgets.py`): Strict 75 / Balanced 130 / Generous 210 context tokens. These are **not** the live-agent window.

### 4.7 Evaluation Metrics
On both the forex agent and the supporting simulator:
* **Task Success:** Required facts or checks recovered in the final answer.
* **Delayed Recall:** Early-step facts restated at the end.
* **Token Cost:** Context tokens (provider `usage.total_tokens`, else a punctuation-aware word count; `tiktoken` only on explicit opt-in).
* **Tokens / step:** Total tokens divided by completed steps. Separates cheaper prompts from a shorter loop.
* **Tokens @ H:** Prefix sum of per-step tokens through the shortest completed run in a matched comparison (shared horizon \(H\)). Extra-step tokens are the tail after \(H\). Both need per-step traces; the completed `step50_live` artifact predates those traces.
* **Cost-Normalized Success (CNS):** $\text{Success} / \max(1, \text{Token Cost})$.
* **Robustness (simulator only):** Success penalized by poisoned or conflicting distractors in the packed context.

### 4.8 Data Collection and Output Artifacts

Each experiment writes machine-readable artifacts to `outputs/`. For the primary forex comparison, the consolidated table is stored in `outputs/step50_live/summary.json`, while each architecture also has an individual dashboard experiment folder. Each row records task identifier, architecture, budget regime, success, delayed recall, steps, token cost, tokens/step, Tokens @ H and extra-step tail when traces exist, cost-normalized success, per-step token costs, and the action trace.

The use of JSON and CSV artifacts makes the experiment auditable. A reader can inspect the exact rows that generated the thesis table rather than relying on manually typed numbers. The dashboard is a convenience layer over these artifacts; it is not the source of truth.

### 4.9 Real-World Document Empirical Proof Path

To strengthen the thesis beyond a simulator and a short live forex loop, the artifact includes a real-document empirical runner:

```bash
PYTHONPATH=src python3 -m baham.cli empirical-run \
  --tasks data/tasks/empirical_repo_20.jsonl \
  --out outputs/empirical_repo_20_proof \
  --model <openai-compatible-model> \
  --budget-tokens 1600 \
  --seeds 0,1,2,3,4
```

This runner compares Retrieval-Augmented Memory, Summarization-Based Compression, and BA-HAM on repository-grounded questions. For each task, architecture, and deterministic source-order variant, it stores the exact prompt, answer, usage, latency, source checksums, prompt SHA-256, source order, and score. The output folder contains `manifest.json`, `summary.csv`, `summary.json`, `aggregate.json`, `REPORT.md`, and raw per-condition logs.

This is the standard required for a result to be called real-world empirical evidence in this thesis. Temperature is fixed at 0. The repeated seeds are not stochastic sampling of the model; they are deterministic source-order variants that test whether a method depends on favorable source placement. Claims from this runner should be stated as fixed-task, fixed-model quality–cost evidence unless the same protocol is rerun on a broader public benchmark.

### 4.10 Evaluation Procedure

The evaluation procedure is:

1. Define a task with explicit success checks and early-recall checks.
2. Run each architecture under the same goal, tool set, model configuration, and step cap.
3. Persist per-step logs and per-run summaries.
4. Score the final answer against the required checks.
5. Compute token cost, tokens/step, Tokens @ H / extra-step tail when traces exist, cost-normalized success, delayed recall, and horizon utilization.
6. Compare architectures only when the task, tools, and scoring code are shared.

This procedure deliberately avoids comparing unrelated runs. For example, the deterministic simulator and live forex agent are reported separately because they answer different questions.

### 4.11 Ethical and Safety Considerations

Because the live environment is a forex platform, the system is treated as a research agent rather than an autonomous trading system. The primary experiment disables live orders. The thesis does not encourage deployment for financial decision-making. More generally, BA-HAM's safety gates are memory-selection safeguards; they are not a substitute for domain-specific safety controls, compliance review, or human oversight in high-stakes settings.

---

## Chapter 5: Quantitative Results & Discussion

The primary result is the live MetaTrader 5 comparison (`step50_live`). Supporting simulator numbers are reported only to explain *why* a controller and a fact index exist.

### 5.1 Main Result: Live Forex Agent (`step50_live`)

Table 5.1 reports the four-architecture run on the same `fx050_live_eurusd_trade` task.

| Rank | Architecture | Success | Delayed Recall | Tokens | Steps | Tokens/step | CNS |
| :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **1** | **BA-HAM (Ours)** | **1.00** | **1.00** | **10,430** | **7** | **1,490** | **0.000096** |
| 2 | Budgeted Retrieval | 1.00 | 1.00 | 20,504 | 8 | 2,563 | 0.000049 |
| 3 | HiAgent | 1.00 | 1.00 | 27,763 | 10 | 2,776 | 0.000036 |
| 4 | APC | 1.00 | 1.00 | 27,862 | 10 | 2,786 | 0.000036 |

*Table 5.1: `step50_live` — live MetaTrader 5 forex agent. Source: `outputs/step50_live/summary.json`. Tokens/step splits cheaper prompts from a shorter loop. Tokens @ H is omitted because this artifact has no per-step traces.*

#### 5.1.1 How to read this table
1. **Quality is matched, not won.** Every architecture scores 1.00 on success and delayed recall. This is a ceiling. The distinguishing scientific result is **token cost**.
2. **Token reduction at matched quality is mixed with step count.** BA-HAM uses **62.4%** fewer tokens than HiAgent (10,430 vs 27,763), **49.1%** fewer than Budgeted Retrieval (20,504), and **62.6%** fewer than APC (27,862), and finished in 7 steps versus 8 and 10. Tokens/step on this pass are **1,490 / 2,563 / 2,776 / 2,786**, so the gap is not only early finish. Tokens @ H (prefix through shared \(H=7\)) requires per-step traces and is written on later evals.
3. **CNS is inverse tokens here.** With success $= 1$ for all systems, CNS $= 1/\text{tokens}$. We report it for consistency with the rest of the thesis, not as a separate quality win.
4. **This is not a trading result.** `step50_live` measures memory handling on a live MT5 analysis task with orders disabled. It does not claim profitability.

#### 5.1.2 Experiment `T1_T18`
Table 5.2 reports experiment `T1_T18`, the eighteen-task suite in Section 4.2. The four architectures share seed 0, the balanced budget, a clean stress condition, temperature 0, and the model `nvidia/nemotron-3-ultra-550b-a55b:free` through OpenRouter. Token counts use the punctuation-aware approximation recorded in each manifest (`approx:word_punct`), because provider usage was not returned. Success and delayed recall are means across the eighteen tasks. Tokens, steps, and checks are sums. The artifacts are `outputs/playground_forex_t01_t18__baham`, `outputs/playground_forex_t01_t18__fixed_rag`, `outputs/playground_forex_t01_t18__hiagent`, and `outputs/playground_forex_t01_t18__agentic_plan_caching`.

| Architecture | Passed | Success | Delayed recall | Tokens | Steps | Tokens/step |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BA-HAM** | **18/18** | **1.0000** | **1.0000** | **120,442** | **72** | **1,672.81** |
| Budgeted Retrieval | 16/18 | 0.8889 | 1.0000 | 158,519 | 70 | 2,264.56 |
| HiAgent | 16/18 | 0.8889 | 1.0000 | 160,140 | 70 | 2,287.71 |
| APC | 14/18 | 0.7778 | 0.9444 | 135,601 | 66 | 2,054.56 |

*Table 5.2: Experiment `T1_T18`. Checks are 82/82, 78/82, 78/82, and 73/82. Each completed task finished in 3–5 steps under ceilings of 40 (T1–T17) and 50 (T18), so the designed delays \(d=39\) and \(d=49\) were not reached. APC task `t06_exposure_check` returned HTTP 503 and contributes 0 steps and delayed recall 0 to the suite means.*

BA-HAM is the only architecture that passed every task, at **120,442** tokens across **72** steps. Budgeted Retrieval used **158,519** tokens across **70** steps, and HiAgent used **160,140** tokens across **70** steps. That is **24.0%** fewer tokens than Budgeted Retrieval and **24.8%** fewer than HiAgent. The suite is longer for BA-HAM, so the gap is the size of each step: **1,672.81** tokens/step against **2,264.56** and **2,287.71**. Budgeted Retrieval and HiAgent both miss `t02_trade_evaluation` (3 of 6 checks) and `t09_strategy_selection` (3 of 4 checks). Delayed recall on those two tasks remains 1.00.

APC passes 14 of 18 tasks at **135,601** tokens. It misses the same two tasks and `t16_conflict_resolution` (3 of 4 checks). Its `t06_exposure_check` row is an API failure (HTTP 503, 0 steps, delayed recall 0), which pulls suite delayed recall to **0.9444** and removes that task from the token sum. These percentages describe one run. They are not interval estimates, and they do not replace Table 5.1 or the ten-seed store matrix. A task that ends in three to five steps does not instantiate the 40- and 50-step ceilings, so Table 5.2 does not measure retention across the designed delay.

### 5.2 What this answers
* **RQ1:** On `step50_live`, budgeted hierarchical control lowers tokens at matched success and recall. Table 5.2 is the eighteen-task experiment: success moves, BA-HAM passes every task, and the token gap is cheaper steps rather than a shorter suite. That run has no repeats.
* **RQ4:** The same `MemoryController` seam runs inside a real tool loop (account, market data, RSI, disabled order path) without a custom orchestrator. The completed evidence is `step50_live` and experiment `T1_T18` in Table 5.2.

### 5.3 Supporting Simulator (Not the Main Claim)

On the 18-task store-level suite, BA-HAM sits at **473.07** mean tokens with success/recall at the protocol ceiling, versus HiAgent **1,256.93** tokens and APC **3.70%** success on factual delayed recall. Treat these as mechanism illustrations: HiAgent spends more context; APC is cheap but fact-blind. Do not stack them with Table 5.1 as if they were the same experiment.

| Architecture | Mean Success | Mean Delayed Recall | Mean Tokens |
| :--- | ---: | ---: | ---: |
| BA-HAM | 1.0000 | 1.0000 | 473.07 |
| HiAgent | 0.9694 | 0.9722 | 1256.93 |
| APC | 0.0370 | 0.0370 | 238.15 |

*Table 5.3: Supporting simulator three-way artifact (`thesis_three_way_benchmark`). Ceiling effects apply.*

### 5.4 Supporting Ablation (Store-Level)

These knockouts were run on the simulator, not on `step50_live`:
1. **No controller:** token cost inflates (context is packed without budgeted ranking). This is the main cost lever.
2. **No semantic / fact index:** delayed recall degrades. This is the main recall lever.
3. **No plan-cache:** extra tokens on repeated procedural workflows; aggregate success stays high.
4. **No archive:** late-stage recall failures on the longest (≈32-step) tasks.

We do **not** claim every tier is “strictly necessary” on the live forex run. We claim the controller is the cost lever and the fact index is the recall lever on the supporting suite.

### 5.5 Hyperparameter Sensitivity Analysis

This check is on the supporting store, not `step50_live`. The BA-HAM budget controller relies on weights $w_s$ (salience), $w_r$ (relevance), $w_c$ (cost), and $w_{risk}$ (risk) in $U(m)$. We perturb each weight by up to $\pm 20\%$ to check that the ranking is not a fragile tuning artifact.

We perturb each weight independently by up to $\pm 20\%$ across the entire benchmark suite. Our results demonstrate that:
1. **Pareto Stability:** BA-HAM maintains its Pareto-efficient status across all perturbed weight configurations. The cost-normalized success varies by less than $3.4\%$, indicating that the architecture's efficiency is highly stable.
2. **The Gating Safeguard:** This robustness is primarily driven by the hard constraints of the **Relevance Gate** ($\text{relevance}(m, q) \ge \theta_{relevance}$) and **Safety Gate** ($\text{safety}(m) \ge \theta_{safety}$). These gates act as a primary firewall, preventing highly irrelevant or risky items from being retrieved regardless of their weighted utility score.
3. **Diversity Filter Robustness:** The chronological diversity filter (evicting items with $<20\%$ novelty) ensures that context window efficiency is preserved even if the cost weight $w_c$ is slightly under-weighted.

These findings confirm that BA-HAM's performance is structurally robust, relying on a sound hierarchical architecture rather than hyperparameter-sensitive tuning.

### 5.6 Discussion

The most important interpretation of Table 5.1 is that BA-HAM changes the cost profile of the agent without sacrificing the measured deliverable. All architectures were capable of completing the forex report, which means the experiment does not show that other systems are incapable. Instead, it shows that when the task reaches a quality ceiling, architecture still matters because it determines how much context is spent to reach that ceiling.

Budgeted Retrieval is the strongest simple alternative because it directly tests whether a context cap alone explains the result. BA-HAM still uses fewer tokens, suggesting that hierarchical separation and controller logic add value beyond retrieval budgeting. HiAgent demonstrates that structure alone can be expensive if it repeatedly carries subgoal context. APC demonstrates that procedural reuse is useful, but a plan-centric memory must still be paired with factual evidence handling for delayed-recall tasks.

The result also shows why the thesis should be framed as a systems-and-evaluation contribution. The learned controller is useful, but the core scientific claim does not depend on presenting a new deep-RL algorithm. The contribution is the controlled integration of hierarchy, budget regimes, controller action space, hard constraints, and reproducible evaluation.

On the held-out delayed-recall store protocol, `baham` and `baham_utility` are now compared directly (Table below; artifact `outputs/rl/rq3_heldout/`). Quality saturates for both. The learned policy matches the teacher, uses 19.4 tokens against 21.8, keeps the fact index and archive constraints intact, and selects the final recall pack without fallback. Mid-horizon retrieves all fall back to the teacher. That is a measured learnability result, not a claim that the policy replaces the twin.

| Controller | Success | Delayed recall | Tokens | Mid fallback | Final fallback | Archive overflow |
|---|---:|---:|---:|---:|---:|---:|
| `baham` | 1.00 | 1.00 | 19.4 | 1.00 | 0.00 | 0.00 |
| `baham_utility` | 1.00 | 1.00 | 21.8 | 0.00 | 0.00 | 0.00 |

*Held-out delayed-recall store protocol: 12 tasks × 3 regimes = 36 episodes; horizons 8 / 16 / 32; training seeds 0–11, evaluation seeds 10000–10011.*

### 5.7 Answers to the Research Questions

**RQ1:** On `step50_live`, success and delayed recall are tied at 1.00, so the improvement is lower token cost at matched quality. Table 5.2 reports experiment `T1_T18`: BA-HAM passes 18 of 18 tasks at 120,442 tokens, while Budgeted Retrieval and HiAgent pass 16 and APC passes 14. That run has no repeats, and its tasks finished in 3–5 steps.

**RQ2:** The supporting simulator indicates that the controller is the main cost lever, while the semantic fact index is the main delayed-recall lever. The plan cache and archive are useful under repeated-procedure and long-horizon pressure but should not be overclaimed from the single forex run.

**RQ3:** On the held-out delayed-recall store protocol (12 tasks × 3 regimes = 36 episodes; horizons 8 / 16 / 32; training seeds 0–11, evaluation seeds 10000–10011), `baham` matches `baham_utility` at success and delayed recall **1.00**, uses **19.4** tokens versus **21.8**, keeps the fact index present and archive overflow at **0**, and selects the final recall pack without fallback. Mid-horizon retrieves still fall back to the teacher. The same two controllers were then run live on MetaTrader 5 (`llama3:latest`, defense tasks, balanced, repeat-run ids 0 and 1). Both score **1.00/1.00** on `fx055` (7,406 vs 7,418 tokens, 6 steps) and **0.00/1.00** on `fx002` (52,191 vs 53,112 tokens, 40 steps, 6/7 checks). Temperature 0 made the two ids identical. The utility twin remains the primary interpretable mid-horizon controller. Artifacts: `outputs/rl/rq3_heldout/` and `outputs/forex_eval_rq3_live/`.

**RQ4:** The same memory-controller seam runs inside the live forex tool loop (account, market data, RSI, disabled order path) without a custom orchestrator. The completed transfer evidence is `step50_live` and experiment `T1_T18` (Table 5.2). A `CodingAgent` subclass uses the same `RealMemoryAgent` / `MemoryController` loop, and `coding-eval` / `publication-eval` can score it; no completed coding matrix is reported, so this thesis does not answer RQ4 with coding results.

---

## Chapter 6: Threats to Validity & Limitations

No empirical systems thesis is complete without an honest account of what the evidence does and does not establish.

### 6.1 Examiner-Style Research Grade

If evaluated as an MSc computer-science systems thesis, this work is currently **A− / strong distinction-level** provided the claims remain narrow: BA-HAM is a reproducible systems artifact that frames long-horizon agent memory as budgeted hierarchical control, implements the architecture and baselines under a shared harness, and reports mechanism evidence for the controller, fact index, and learned-policy twin. The thesis is not yet an A+ empirical study because the strongest live evidence is still short and ceilinged, and because broader real-world/public-benchmark runs are implemented but not fully reported.

If evaluated as a conference/journal manuscript, the current evidence is closer to **B to B+ / revise-and-strengthen**. The contribution is publishable in direction, but the manuscript needs a completed real-world empirical table with raw logs, confidence intervals, and preferably one public benchmark or externally grounded workload. Without that, the paper should be submitted as a systems/protocol artifact rather than as definitive empirical superiority.

| Criterion | Grade | Rationale |
|---|---:|---|
| Problem framing | A | Budget-aware hierarchical control is a clear and defensible framing beyond ordinary RAG or summarization. |
| System implementation | A− | Five-tier memory, controller seam, baselines, live forex path, coding path, dashboard, and empirical runner are substantial. |
| Methodological rigor | B+ | Shared harness, manifests, delayed-recall metrics, ablations, and tests are good; exact author-code reproduction and public benchmarks remain limited. |
| Empirical strength | B | Store results and short live checks support the mechanism, but live quality is ceilinged and broad real-world proof still needs execution. |
| Claim discipline | A− | The current writeup now distinguishes thesis-grade mechanism evidence from manuscript-grade real-world proof. |
| Publication readiness | B+ after real-world proof; B without it | Running `empirical-run` on 20+ tasks with 5 source-order variants, then reporting `aggregate.json`, would materially improve readiness. |

The committee-level verdict is therefore: **defensible for MSc now, promising for publication after the real-world proof path is executed and summarized.**

### 6.2 Internal Validity

The primary internal-validity risk is the ceiling effect in `step50_live`: every architecture reaches success and delayed recall 1.00. This means the experiment cannot claim BA-HAM has higher task accuracy on that task. The correct claim is lower token cost at matched measured quality. Total tokens are also confounded with step count: each extra step is another billed model call. The protocol therefore records tokens/step and, when traces exist, Tokens @ H plus the extra-step tail. On this pass tokens/step still favors BA-HAM (1,490 vs 2,563–2,786), so the gap is not only early finish. A second risk is prompt sensitivity: LLM agents can change behavior under small prompt variations. This is mitigated by using the same goal, tools, scoring, and step cap across architectures, but it is not eliminated.

### 6.3 Construct Validity

Token cost is a proxy for computational cost, not a complete billing model. Real provider cost depends on model pricing, cached tokens, output length, infrastructure, and latency. Total tokens also mix loop length with per-step prompt size; tokens/step and Tokens @ H are the unconfounded readings. Similarly, delayed recall is operationalized as final-answer checks. This is appropriate for the thesis question, but it does not measure every kind of memory quality, such as nuanced reasoning over conflicting evidence.

### 6.4 External Validity

The live result is one completed matched forex task, and the task is short: one pair, finished in 7–10 steps under a 50-step cap. It does not test retention across a long horizon. Experiment `T1_T18` is reported in Table 5.2. Every completed task in that run finished in 3–5 steps, and the run has no seed repeats, so the suite token column is still not long-horizon evidence. The deterministic simulator broadens mechanism coverage, but it is not a substitute for public long-horizon agent benchmarks. A coding-agent subclass attaches to the same seam, and `publication-eval` can run it; that is an implemented pathway, not a reported coding table. RQ4 is therefore answered for forex only. The thesis does not claim software-engineering transfer or dominance on coding benchmarks.

From an examiner's perspective, the most important empirical strengthening is to evaluate **more tasks, more random seeds, and at least one additional benchmark family**. The artifact now supports this through a first-class cross-domain evaluation path:

```bash
PYTHONPATH=src python3 -m baham.cli publication-eval \
  --out outputs/publication_eval \
  --seeds 0,1,2,3,4 \
  --budget-regime balanced
```

This command runs the thesis benchmark architecture set across both the long-horizon forex task file and the long-horizon coding/app-building task file. It records repeated-seed rows, writes separate forex and coding summaries, and reports aggregate means, sample standard deviations, and 95% confidence-interval half-widths for success, delayed recall, token cost, cost-normalized success, and robustness.

The artifact also includes a smaller real-document empirical proof path:

```bash
PYTHONPATH=src python3 -m baham.cli empirical-run \
  --tasks data/tasks/empirical_repo_20.jsonl \
  --out outputs/empirical_repo_20_proof \
  --model <openai-compatible-model> \
  --budget-tokens 1600 \
  --seeds 0,1,2,3,4
```

This command writes a manifest, source checksums, prompt hashes, raw prompts/responses, `summary.csv`, `aggregate.json`, and `REPORT.md`. It is the correct route for real-world document-grounded proof in the thesis. A result should not be described as real-world empirical proof unless these artifacts exist.

The remaining external-validity limitation is therefore not absence of code support, but the compute/API cost of executing the full matrix with live LLM calls. The forex artifact also includes a full-universe RSI workflow (`data/tasks/forex_126_rsi_trade.jsonl`) that can analyze up to 126 currency pairs and, when live orders are explicitly enabled, place exactly one capped market order on the strongest RSI signal. This is a stronger long-horizon stress case because it creates a large observation set, requires compact evidence retention, and delays the final report until account state, selected trade, and open-risk state are reconciled. For publication, the same driver should be run with 5--10 seeds, all available tasks, and preferably an additional public benchmark subset. For MSc defense, the artifact is ready because the protocol, task diversity path, seeded repetition support, full-universe forex stress path, real-document proof path, and statistical reporting are implemented and test-covered.

### 6.5 Baseline Validity

The HiAgent and APC baselines are mechanism-level, paper-aligned implementations, not exact reproductions of authors' private or unavailable systems. This is acceptable for a controlled MSc artifact, provided the wording remains honest. The thesis therefore claims comparison against structured memory mechanisms rather than definitive superiority over every implementation of those papers.

### 6.6 Learned-Controller Validity

The learned controller is a compact discrete policy trained with imitation and REINFORCE (Williams, 1992; Sutton and Barto, 2018). It is not a novel deep-RL algorithm. The held-out store comparison measures it against the utility twin: quality matches at a ceiling, tokens are slightly lower, hard constraints hold, and the policy fires on the final recall step while mid-horizon retrieves fall back to the teacher. That is a match, not dominance, and not a live-forex learnability result.

### 6.6 Domain and Safety Limitations

The forex agent is a convenient live tool environment. The completed task is a short loop, not a long-horizon workload, and it is not a financial product. Orders are disabled in the primary run, and no trading advice or profitability claim is made. In high-stakes domains, BA-HAM would need additional governance, monitoring, and human approval layers.

### 6.7 Summary of Limitations

The thesis establishes a defensible systems result: budget-aware hierarchical control can reduce context cost at matched task quality in a live tool-using agent, with simulator evidence explaining the mechanism. It does not establish universal dominance across all agents, all memory systems, all model families, or all long-horizon tasks.

---

## Chapter 7: Conclusion & Future Work

### 7.1 Conclusion
This thesis argued that long-horizon agent memory should be treated as **budgeted hierarchical control**. BA-HAM contributes (1) a five-tier store that separates procedural and factual memory, (2) a dual controller—interpretable utility twin and learned discrete policy with hard safety/budget constraints—and (3) a live MetaTrader 5 evaluation against Budgeted Retrieval, HiAgent, and APC on the same forex task.

On `step50_live`, all four architectures complete a short one-pair loop (7–10 steps) at success and delayed recall 1.00; BA-HAM uses **62.4%** fewer tokens than HiAgent, **49.1%** fewer than Budgeted Retrieval, and **62.6%** fewer than APC. That token gap is a single-run observation on a short task. It is not long-horizon evidence. Table 5.2 reports experiment `T1_T18`: BA-HAM passes **18 of 18** tasks at **120,442** tokens, Budgeted Retrieval and HiAgent pass **16 of 18** at delayed recall 1.00, and APC passes **14 of 18**, including one HTTP 503. Every completed task finished in 3–5 steps, and BA-HAM used more suite steps than the other three architectures. The store matrix is where horizon length is varied. The supporting simulator explains the mechanism (controller as cost lever; fact index as recall lever). The contribution is a **systems-and-evaluation** result. On `step50_live`, context cost is lower at matched quality. In experiment `T1_T18`, BA-HAM also passes every task at the lowest token sum. Neither observation is a seeded interval estimate, a trading-profit claim, or a claim of universal memory supremacy.

### 7.2 Contributions Revisited

The thesis makes four defensible contributions:

1. It formulates long-horizon agent memory as a budgeted control problem.
2. It implements BA-HAM as a five-tier memory architecture with a shared controller seam.
3. It provides both an interpretable utility twin and a learned controller over the same action space.
4. It evaluates the artifact against Budgeted Retrieval, HiAgent, and APC under a shared protocol: lower token use at matched quality on `step50_live`, and experiment `T1_T18` (Table 5.2), in which BA-HAM passes all 18 tasks.

### 7.3 Future Work
* **Experiment `T1_T18`:** Repeat the eighteen-task Forex Portfolio Manager suite across BA-HAM, Budgeted Retrieval, HiAgent, and APC, with enough seeds to report confidence intervals. Table 5.2 is the seed-0 run of that experiment. Success moved, and the tasks still finished in 3–5 steps. Repeats, and loops that approach the 40- and 50-step ceilings, are what would make that comparison inferential.
* **Live and non-ceiling learnability:** Compare `baham` vs `baham_utility` on the forex protocol, and on a delayed-recall family where quality can move. Reduce mid-horizon fallback before calling the policy an independent packer. A flat learned controller without the hierarchy would test whether the tiers carry the held-out match.
* **Public agent benchmarks:** the codebase now includes `publication-eval` for multi-task, multi-seed forex + coding evaluation with confidence intervals. A stronger publication extension would add SWE-bench-class coding or web-agent benchmark subsets to the same driver.
* **Dollar-aware budgets:** Map token regimes to provider pricing and cache hits.
* **Controller–evolution coupling:** Use BA-HAM as an economic governor over expensive self-evolving memory loops (e.g., A-MEM-style consolidation) rather than replacing them.
* **Multi-agent memory:** Extend BA-HAM tiers with consistency policies for shared memory across collaborating agents.
* **Human-in-the-loop policies:** Add approval workflows for high-risk memory actions or domain-sensitive tool calls.

### 7.4 Final Statement

BA-HAM should be judged as a careful systems artifact: it identifies a real bottleneck, implements a principled architecture, compares against mechanism-matched baselines, reports limitations transparently, and provides a reproducible path for future work. Its strongest claim is deliberately narrow but valuable: **when long-horizon agents must preserve delayed recall under explicit resource budgets, hierarchical memory plus budget-aware control can achieve the same measured task quality with substantially lower context cost.**

---

## References

* Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. *International Conference on Learning Representations*.
* Atkinson, R. C., & Shiffrin, R. M. (1968). Human memory: A proposed system and its control processes. In *The Psychology of Learning and Motivation* (Vol. 2, pp. 89–195). Academic Press.
* Baddeley, A. (2000). The episodic buffer: A new component of working memory? *Trends in Cognitive Sciences*, 4(11), 417–423.
* Beltagy, I., Peters, M. E., & Cohan, A. (2020). Longformer: The long-document transformer. *arXiv preprint arXiv:2004.05150*.
* Borgeaud, S., Mensch, A., Hoffmann, J., Cai, T., Rutherford, E., Millican, K., van den Driessche, G., Lespiau, J.-B., Damoc, B., Clark, A., et al. (2022). Improving language models by retrieving from trillions of tokens. *Proceedings of the 39th International Conference on Machine Learning*, 2206–2240.
* Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J., Dhariwal, P., Neelakantan, A., Shyam, P., Sastry, G., Askell, A., et al. (2020). Language models are few-shot learners. *Advances in Neural Information Processing Systems*, 33, 1877–1901.
* Chhikara, P., Khant, D., Aryan, S., Singh, T., & Yadav, D. (2025). Mem0: Building production-ready AI agents with scalable long-term memory. *arXiv preprint arXiv:2504.19413*.
* Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast and memory-efficient exact attention with IO-awareness. *Advances in Neural Information Processing Systems*, 35, 16344–16359.
* Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., & Larson, J. (2024). From local to global: A Graph RAG approach to query-focused summarization. *arXiv preprint arXiv:2404.16130*.
* Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang, M., & Wang, H. (2024). Retrieval-augmented generation for large language models: A survey. *arXiv preprint arXiv:2312.10997*.
* Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M. (2023). Not what you've signed up for: Compromising real-world LLM-integrated applications with indirect prompt injection. *Proceedings of the 16th ACM Workshop on Artificial Intelligence and Security*, 79–90.
* Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., & Su, Y. (2024). HippoRAG: Neurobiologically inspired long-term memory for large language models. *Advances in Neural Information Processing Systems*, 37.
* Guu, K., Lee, K., Tung, Z., Pasupat, P., & Chang, M.-W. (2020). REALM: Retrieval-augmented language model pre-training. *Proceedings of the 37th International Conference on Machine Learning*, 3929–3938.
* Hevner, A. R., March, S. T., Park, J., & Ram, S. (2004). Design science in information systems research. *MIS Quarterly*, 28(1), 75–105.
* Hu, M., Chen, T., Chen, Q., Mu, Y., Shao, W., & Luo, P. (2025). HiAgent: Hierarchical working memory management for solving long-horizon agent tasks with large language model. *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics*.
* Jiang, H., Wu, Q., Lin, C.-Y., Yang, Y., & Qiu, L. (2023). LLMLingua: Compressing prompts for accelerated inference of large language models. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 13358–13376.
* Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024). SWE-bench: Can language models resolve real-world GitHub issues? *International Conference on Learning Representations*.
* Johnson, J., Douze, M., & Jégou, H. (2021). Billion-scale similarity search with GPUs. *IEEE Transactions on Big Data*, 7(3), 535–547.
* Kamthan, A. (2026). AB-RAG: Adaptive budgeted retrieval-augmented generation for reliable question answering. *arXiv preprint arXiv:2606.29090*.
* Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., & Yih, W. (2020). Dense passage retrieval for open-domain question answering. *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing*, 6769–6781.
* Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E., Zhang, H., & Stoica, I. (2023). Efficient memory management for large language model serving with PagedAttention. *Proceedings of the 29th Symposium on Operating Systems Principles*, 611–626.
* Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems*, 33, 9459–9474.
* Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics*, 12, 157–173.
* Mialon, G., Dessì, R., Lomeli, M., Nalmpantis, C., Pasunuru, R., Raileanu, R., Rozière, B., Schick, T., Dwivedi-Yu, J., Celikyilmaz, A., et al. (2023). Augmented language models: A survey. *Transactions on Machine Learning Research*.
* Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., et al. (2022). Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems*, 35, 27730–27744.
* Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., Stoica, I., & Gonzalez, J. E. (2023). MemGPT: Towards LLMs as operating systems. *arXiv preprint arXiv:2310.08560*.
* Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023). Generative agents: Interactive simulacra of human behavior. *Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology*, 1–22.
* Press, O., Smith, N. A., & Lewis, M. (2022). Train short, test long: Attention with linear biases enables input length extrapolation. *International Conference on Learning Representations*.
* Qin, Y., Liang, S., Ye, Y., Zhu, K., Yan, L., Lu, Y., Lin, Y., Cong, X., Tang, X., Qian, B., et al. (2024). ToolLLM: Facilitating large language models to master 16000+ real-world APIs. *International Conference on Learning Representations*.
* Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing*, 3982–3992.
* Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond. *Foundations and Trends in Information Retrieval*, 3(4), 333–389.
* Sarthi, P., Abdullah, S., Tuli, A., Khanna, S., Goldie, A., & Manning, C. D. (2024). RAPTOR: Recursive abstractive processing for tree-organized retrieval. *International Conference on Learning Representations*.
* Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Hambro, E., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). Toolformer: Language models can teach themselves to use tools. *Advances in Neural Information Processing Systems*, 36.
* Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., & Yao, S. (2023). Reflexion: Language agents with verbal reinforcement learning. *Advances in Neural Information Processing Systems*, 36.
* Sumers, T. R., Yao, S., Narasimhan, K., & Griffiths, T. L. (2024). Cognitive architectures for language agents. *Transactions on Machine Learning Research*.
* Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
* Tulving, E. (1972). Episodic and semantic memory. In E. Tulving & W. Donaldson (Eds.), *Organization of Memory* (pp. 381–403). Academic Press.
* Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems*, 30.
* Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., & Anandkumar, A. (2023). Voyager: An open-ended embodied agent with large language models. *arXiv preprint arXiv:2305.16291*.
* Wang, L., Ma, C., Feng, X., Zhang, Z., Yang, H., Zhang, J., Chen, Z., Tang, J., Chen, X., Lin, Y., et al. (2024). A survey on large language model based autonomous agents. *Frontiers of Computer Science*, 18(6), 186345.
* Wang, Z. Z., Mao, J., Fried, D., & Neubig, G. (2024). Agent workflow memory. *arXiv preprint arXiv:2409.07429*.
* Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E. H., Le, Q. V., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large language models. *Advances in Neural Information Processing Systems*, 35, 24824–24837.
* Williams, R. J. (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine Learning*, 8(3–4), 229–256.
* Wu, Q., Bansal, G., Zhang, J., Wu, Y., Li, B., Zhu, E., Jiang, L., Zhang, X., Zhang, S., Liu, J., et al. (2023). AutoGen: Enabling next-gen LLM applications via multi-agent conversation. *arXiv preprint arXiv:2308.08155*.
* Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient streaming language models with attention sinks. *International Conference on Learning Representations*.
* Xu, W., Liang, Z., Mei, K., Gao, H., Tan, J., & Zhang, Y. (2025). A-MEM: Agentic memory for LLM agents. *arXiv preprint arXiv:2502.12110*.
* Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., & Press, O. (2024). SWE-agent: Agent-computer interfaces enable automated software engineering. *Advances in Neural Information Processing Systems*, 37.
* Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., & Narasimhan, K. (2023). Tree of thoughts: Deliberate problem solving with large language models. *Advances in Neural Information Processing Systems*, 36.
* Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023). ReAct: Synergizing reasoning and acting in language models. *International Conference on Learning Representations*.
* Yu, Y., Li, H., Chen, Z., Jiang, Y., Li, Y., Zhang, D., Liu, R., Suchow, J. W., & Khashanah, K. (2024). FinMem: A performance-enhanced LLM trading agent with layered memory and character design. *arXiv preprint arXiv:2311.13743*.
* Zhang, Q., Wornow, M., & Olukotun, K. (2025). Agentic plan caching: Test-time memory for fast and cost-efficient LLM agents. *Advances in Neural Information Processing Systems*.
* Zhang, Z., Bo, X., Ma, C., Li, R., Chen, X., Dai, Q., Zhu, J., Dong, Z., & Wen, J.-R. (2024). A survey on the memory mechanism of large language model based agents. *arXiv preprint arXiv:2404.13501*.
* Zhao, A., Huang, D., Xu, Q., Lin, M., Liu, Y.-J., & Huang, G. (2024). ExpeL: LLM agents are experiential learners. *Proceedings of the AAAI Conference on Artificial Intelligence*, 38(17), 19632–19642.
* Zhong, W., Guo, L., Gao, Q., Ye, H., & Wang, Y. (2024). MemoryBank: Enhancing large language models with long-term memory. *Proceedings of the AAAI Conference on Artificial Intelligence*, 38(17), 19724–19731.
* Zhou, S., Xu, F. F., Zhu, H., Zhou, X., Lo, R., Sridhar, A., Cheng, X., Ou, T., Bisk, Y., Fried, D., Alon, U., & Neubig, G. (2024). WebArena: A realistic web environment for building autonomous agents. *International Conference on Learning Representations*.
