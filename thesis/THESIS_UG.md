# UNIVERSITY OF GHANA

## COLLEGE OF BASIC AND APPLIED SCIENCES

**BUDGET-AWARE MEMORY ARCHITECTURE FOR LONG-HORIZON AGENTIC SYSTEMS**

BY

**ALEXANDER ADADE**

(ID: 22424693)

A THESIS SUBMITTED TO THE SCHOOL OF GRADUATE STUDIES IN PARTIAL FULFILLMENT OF
THE AWARD OF DEGREE OF MASTER OF SCIENCE IN COMPUTER SCIENCE

DEPARTMENT OF COMPUTER SCIENCE

OCTOBER, 2026

---

# DECLARATION

I hereby declare that this thesis is the result of my own original research
carried out in the Department of Computer Science, University of Ghana, under
supervision. It has not been presented in whole or in part for any other degree
in this or any other university. All sources of information have been duly
acknowledged.

**STUDENT**

Name: Alexander Adade

Signature: ............................................  Date: ....................

**SUPERVISOR**

Name: Prof. Isaac Wiafe

Signature: ............................................  Date: ....................

**CO-SUPERVISOR**

Name: ............................................

Signature: ............................................  Date: ....................

---

# ABSTRACT

**Context:** Tool-using language-model agents must carry task-critical facts across many steps without replaying every observation. Flat transcripts are costly and summaries lose exact values, yet the token budget is rarely treated as an explicit control signal.

**Aim:** To design and evaluate BA-HAM, a budget-aware hierarchical memory, and to test whether it uses substantially fewer tokens than established memories while keeping agent success.

**Method:** BA-HAM bounds the agent's context to the task, the latest tool result and a memory pack, and carries task-critical facts in a budgeted fact index within a five-tier store. Pre-registered agent runs on forex reporting tasks compared it with Budgeted Retrieval, HiAgent and APC under an identical agent loop on two models (Llama-3.3-70B, Qwen3-235B), with the baselines implemented to their papers after an audit found earlier versions unfaithful. A deterministic store protocol (180 instances, 10 seeds) isolates memory selection from model noise.

**Result:** In every comparison and on both models, BA-HAM used fewer tokens than every baseline: 36 to 40 per cent fewer than HiAgent, 81 to 85 per cent fewer than APC and about 5 per cent fewer than Budgeted Retrieval. It recalled both probed facts in every episode, more often than Budgeted Retrieval and APC. Its success was comparable to theirs, but non-inferiority within 0.10 held in only four of six confirmatory tests and none of three secondary ones. Without its memory, the same windowed agent failed almost every task. Simplified reimplementations of the baselines overstated BA-HAM's saving against two and understated it against the third. On the store, the original advantage depended on labels the benchmark supplied; a registered label-free repair matched Budgeted Retrieval's success with a smaller final pack.

**Conclusion:** Budget-aware memory reliably saves tokens with perfect recall of the probed facts at comparable success, and the fidelity of baseline implementations changes such conclusions.

**Keywords:** hierarchical agent memory; budget-aware retrieval; delayed
recall; language-model agents; tool-using agents

---

# DEDICATION

To my family, for their patience and support throughout this programme.

---

# ACKNOWLEDGEMENT

I am grateful to my supervisor, Prof. Isaac Wiafe, for his guidance, his
critical reading of successive drafts, and his insistence that every claim in
this work be matched to the evidence that supports it.

I thank the faculty and staff of the Department of Computer Science,
University of Ghana, for their instruction and for the research environment in
which this study was carried out, and the School of Graduate Studies for its
administrative support.

Finally, I thank my family and friends for their encouragement and forbearance
over the course of this research.

---

# TABLE OF CONTENTS

*(Auto-generated on conversion to Word. Headings use built-in Heading 1/2/3
styles so that the field updates correctly.)*

---

# LIST OF FIGURES

*(Populated as figures are inserted.)*

---

# LIST OF TABLES

*(Populated as tables are inserted.)*

---

# LIST OF ABBREVIATIONS

| Abbreviation | Expansion |
|---|---|
| APC | Agentic Plan Caching |
| API | Application Programming Interface |
| ASR | Agent Success Rate |
| BA-HAM | Budget-Aware Hierarchical Agent Memory |
| BA-HAM-LF | Label-free BA-HAM configuration |
| BM25 | Best Matching 25 (a lexical ranking function) |
| BR | Budgeted Retrieval |
| BR-atomic | Budgeted Retrieval over atomic segments |
| CNS | Cost-Normalised Success |
| D1, D2 | Registered fidelity hypotheses (Section 4.4) |
| DR(d) | Delayed Recall at memory distance *d* |
| DSR | Design Science Research |
| FP8 | 8-bit floating-point number format |
| H1, H2, H3 | Registered cost, success and steering hypotheses |
| JSON | JavaScript Object Notation |
| LLM | Large Language Model |
| P1, P2 | Registered label-free tests (Section 4.7.2) |
| RAG | Retrieval-Augmented Generation |
| RPyC | Remote Python Call (a Python remote-procedure-call library) |
| RQ | Research question |
| RR | Robustness Retention |
| RSI | Relative Strength Index |
| T1–T18 | The eighteen live forex tasks |
| TR | Token Reduction |
| UTC | Coordinated Universal Time |
| W1, W2 | Registered window-only hypotheses (Section 4.2.5) |
---

# CHAPTER ONE

# INTRODUCTION

## 1.1 Background and Motivation

A language-model agent operates as a closed loop: it observes, retrieves prior experience, plans, calls a tool and incorporates the result before acting again (Yao, Zhao, et al., 2023). A short loop fits within the context window, so memory scarcely matters. When the horizon lengthens to dozens or hundreds of dependent steps, as in repository-scale software maintenance (Jimenez et al., 2024; J. Yang et al., 2024), multi-document synthesis, web navigation (Zhou et al., 2024) and continuous monitoring workflows, what the agent carries forward becomes the binding constraint on the quality and cost of its behaviour.

Three properties of transformer-based models make naive retention untenable. First, self-attention cost grows quadratically with sequence length (Vaswani et al., 2017), so replaying the whole history makes each step dearer than the last. Sparse attention (Beltagy et al., 2020), kernel-level optimisation (Dao et al., 2022), attention-sink streaming (Xiao et al., 2024) and paged key-value management (Kwon et al., 2023) reduce constant factors and memory footprint, but they do not determine *which* information deserves a place in the prompt. Second, even where a long context is affordable, models underuse its middle, the lost-in-the-middle effect (Liu et al., 2024), so more history does not reliably mean more remembered. Third, provider cost and latency scale with the tokens submitted, so context occupancy is a direct operational expense.

Each established alternative relieves one pressure while introducing another. Retrieval-augmented generation bounds the prompt by fetching a few relevant passages on demand (Lewis et al., 2020), and a substantial literature refines what to fetch and when (Asai et al., 2024; Borgeaud et al., 2022; Gao et al., 2024; Guu et al., 2020; Jeong et al., 2024; Karpukhin et al., 2020). Retrieval is typically organised around semantic similarity and is comparatively weak on recency, provenance and explicit accounting of the context a decision may consume. Summarisation and prompt compression reduce cost directly (Jiang et al., 2023), but are lossy in precisely the dimension long-horizon tasks test: a summary keeping the gist of a balance but not its digits is useless to a later step that must restate the figure. Hierarchical and operating-system-inspired memories introduce structure and paging between tiers (Hu et al., 2025; Packer et al., 2023), procedural approaches cache and adapt successful plans to reduce planning overhead (Z. Z. Wang et al., 2025; Q. Zhang et al., 2025), and richer constructions build graphs over memory or allow notes to evolve (Edge et al., 2024; Gutiérrez et al., 2024; Sarthi et al., 2024; Xu et al., 2025). Across much of this work the *budget* remains implicit: structure and policy are specified, but the token allowance within which a policy operates is rarely treated as a first-class control signal with measurable consequences.

If context is a scarce, explicitly priced resource, decisions about what to retrieve, compact and archive are naturally a resource-management problem rather than a retrieval heuristic, and this thesis adopts that framing.

## 1.2 Statement of Problem

Long-horizon agent memory must balance three competing requirements, a tension that no single existing mechanism resolves:

1. Representational fidelity: exact, instance-specific facts, such as a
   numeric balance or an indicator value, must survive many intervening steps
   and be available verbatim when a later step requires them;
2. Resource efficiency: tokens, latency and monetary cost must remain
   bounded as the horizon grows; and
3. Robustness: stale, noisy, conflicting and adversarially injected items
   must be gated rather than retrieved, since untrusted content entering the
   prompt is an established attack surface (Greshake et al., 2023).

Flat transcripts favour fidelity at the expense of efficiency. Summaries and plan caches favour efficiency over fidelity, and a plan cache indexes procedures, not the instance-specific facts that delayed-recall tasks interrogate. Vector retrieval and operating-system-style memory attempt to balance fidelity and robustness at the price of extra reasoning on bookkeeping.

The gap lies not in hierarchical memory or retrieval, both of which exist, but in the absence of an explicit *control* formulation. The problem is to determine a policy that, given a query, a tiered memory store and a token budget, selects what to retrieve and what maintenance to perform so as to minimise expected token consumption subject to a floor on delayed recall. Three questions follow that the literature has not addressed jointly: whether such a budgeted policy can use fewer tokens than established memory architectures while holding delayed recall and task success; which architectural components are responsible for any observed benefit; and whether the policy can be learned over the same action space as an interpretable rule-based controller without sacrificing the hard guarantees that make the store safe to operate. Robustness belongs to the tension that the design must respect, but it is not one of these questions. The store's gating of stale and poisoned items is examined in Sections 3.3.2 and 4.7.1, and no robustness claim survives that test (Section 5.3).

## 1.3 Scope of the Study

This systems study in computer science is bounded in four respects.

The object of study is the memory-management layer of a tool-using agent; the language model, the planner and the tool implementations lie outside it. The model is fixed within any comparison, and architectural variation is confined to a single controller seam where retrieval and writing occur.

Two evaluation protocols are used. A deterministic store simulator isolates memory logic from broker and model sampling noise, permitting many seeds, regimes and horizons to be examined cheaply; because its author also built the system it evaluates, its dependence on its own formatting is tested directly rather than assumed absent. A live protocol exercises the same controller seam within a forex portfolio-reporting agent built on MetaTrader 5 tool interfaces, and four pre-registered live runs are reported. The comparisons against baselines re-implemented to their published specifications, run on a 70-billion-parameter model and replicated on a second model, are the principal test of the research questions and take precedence over the store protocol for any claim about practical value.

The live domain, a forex portfolio-management and reporting workflow, was chosen because it requires early facts (account balance, currency, open positions and indicator values) to be carried to a final report across many steps. Orders are disabled throughout the primary runs. No claim is made regarding trading profitability, market forecasting or investment skill; the study evaluates what is retained and retrieved, how much context is consumed and whether the final answer preserves the required information.

Graph-structured and self-evolving memory constructions, compatible with this controller but orthogonal to it, are reviewed but not evaluated. A coding-agent subclass of the same loop is implemented, but no coding results matrix is reported, so transfer to software engineering is not claimed. Multi-agent memory consistency and human-in-the-loop approval of high-risk tool calls are left to future work.

## 1.4 Research Objectives

### 1.4.1 Global Objective

To design, implement and empirically evaluate a budget-aware hierarchical
memory architecture for long-horizon language-model agents that reduces
context-token consumption while preserving delayed recall of task-critical
facts, and to establish which of its components account for the observed
behaviour.

### 1.4.2 Specific Objectives

1. To analyse prevailing agent-memory paradigms (flat context, retrieval
   augmentation, summarisation, operating-system-style paging, hierarchical
   working memory and plan caching) and to characterise the fidelity,
   efficiency and robustness trade-off that they jointly expose.
2. To formulate agent memory management as a constrained optimisation problem
   that minimises expected token consumption subject to a delayed-recall floor,
   and to design and implement a five-tier store with two controllers over one
   shared action space that are designed to satisfy it: an interpretable
   multi-objective utility policy, and a learned discrete policy trained by
   behaviour cloning and REINFORCE, with utility fallback and enforced hard
   constraints.
3. To evaluate the architecture fairly against Budgeted Retrieval, HiAgent
   hierarchical working memory and APC plan caching, using baselines implemented
   to the specifications of their papers, an identical agent loop and
   pre-registered hypotheses, with full-context, summary-only and no-memory
   reference conditions on the store protocol, and to measure how far the
   fidelity of the comparators changes the conclusions.
4. To quantify the quality–cost trade-off with paired interval estimates and to
   isolate the contribution of each component through registered ablations and
   a matched knockout.
5. To determine whether the learned controller matches the interpretable
   teacher on held-out instances of its delayed-recall task family (unseen
   seeds) without violating the hard index and
   archive constraints.
6. To demonstrate the same controller seam in a live tool-using agent, and to
   document a reproduction path recording model, temperature, tokenizer, seeds
   and protocol provenance.

### 1.4.3 Research Questions

The objectives are pursued through four research questions, which are answered in Section 4.12. RQ1 to RQ3 correspond, in order, to the three questions of Section 1.2, and RQ4 asks whether the result carries over from the simulator to a working agent.

- RQ1 (Control). Does budget-aware memory use fewer tokens than retrieval-augmented, hierarchical and plan-caching memories implemented as their papers describe them, while maintaining delayed recall and task success, with success required to lie within a pre-registered non-inferiority margin of 0.10?
- RQ2 (Mechanism). Which components of the architecture account for its cost and recall: the bounded context window, the memory that reaches the model inside it, the controller, the plan cache or the archive?
- RQ3 (Learnability). Can a learned policy occupy the operating point of the interpretable utility controller on held-out instances of its task family without violating the hard constraints?
- RQ4 (Transfer). Does the same controller seam support a real tool-using agent beyond the deterministic store simulator?

Table 1.1 maps each objective to the research question it serves, to the registered tests that bear on it and to the sections that report the evidence.

**Table 1.1.** Objectives, research questions, registered tests and evidence.

| Objective | Research question | Registered tests | Evidence |
|---|---|---|---|
| 1. Analyse memory paradigms and their trade-off | Context for RQ1–RQ4 | None | Chapter Two |
| 2. Formulate the constrained problem; design the store and its two controllers | RQ1–RQ3 | None | Sections 3.4, 3.5.1, 3.5.2 and 3.5.3 |
| 3. Evaluate fairly against paper-faithful baselines; measure the effect of fidelity | RQ1 | H1, H2 (confirmatory in the first, second and fourth runs; secondary in the third); H3 (first run); D1, D2 (third run); P1, P2 (store) | Sections 4.2 to 4.4 and 4.7.2; Appendix A.1 |
| 4. Quantify the trade-off; isolate components | RQ1, RQ2 | Window ablation (second run); W1, W2 (third and fourth runs) | Sections 4.2.3, 4.2.5, 4.5, 4.6 and 4.8 |
| 5. Test the learned controller on held-out instances | RQ3 | None (held-out evaluation) | Section 4.9 |
| 6. Demonstrate the seam in a live agent; document reproduction | RQ4 | None | Sections 3.6 and 4.2; Appendices A.1, A.3 and B |

## 1.5 Research Contribution

The thesis makes four contributions. The first is registered evidence that budget-aware memory saves tokens with perfect recall of the probed facts at comparable success. In three registered comparisons on two models, BA-HAM used fewer tokens than HiAgent (36 to 40 per cent), APC (81 to 85 per cent) and Budgeted Retrieval (about 5 per cent), all implemented to their papers, and recalled both probed facts (the account balance and its currency) in every episode. Its success was comparable: non-inferiority within 0.10 held in four of six confirmatory tests and in none of three pre-specified secondary tests. Against HiAgent and APC the registered ablation attributes the saving to the bounded context window; against Budgeted Retrieval, which is also windowed, the small saving comes mostly from fewer steps. Window-only controls show that the window depends on a compact memory (a budgeted fact index and an action ledger), without which the windowed agent failed almost every task on both models.

The second is a method for fair comparison, with evidence of why it is needed: baselines implemented to their papers' specifications, an agent loop shown by test to treat every architecture identically, and scoring of the model's own answer. It was adopted after the study audited its own earlier comparators, found them unfaithful and repeated the registered test. Likewise, on the store protocol the study tested its own benchmark, found that the original result depended on labels and cue words supplied by the benchmark, and registered and tested a repair on a held-out format. Both episodes are documented because benchmarks and comparators in this field are often written alongside the systems they evaluate. A dedicated registered run measured the effect: with simplified reimplementations in place of the paper-faithful baselines, BA-HAM's measured token saving changed against every baseline (it was inflated about fifteen-fold against Budgeted Retrieval and twofold against HiAgent, and understated against APC), and its success gap against Budgeted Retrieval also changed significantly.

The third is a control formulation with an architecture designed to satisfy it. Long-horizon memory management is formulated (Section 3.5.1) as minimising expected token consumption subject to a delayed-recall constraint, making the token allowance an explicit control signal. BA-HAM does not solve this optimisation exactly: it is a heuristic policy built from a bounded context window, a budgeted fact index and a single controller seam at which every competing memory can be substituted, and whether it meets the constraint is tested empirically. Its plan cache and compressed archive are implemented and tested but showed no measurable contribution on the tasks studied, so they are presented as provisions, not part of the demonstrated result.

The fourth is a dual controller with enforced guarantees: an interpretable utility policy and a learned linear-softmax policy share one action space, with illegal actions masked, a deterministic fallback and hard constraints that no sampled action can disable. On held-out store tasks the learned policy matched its teacher, establishing that the action space is learnable; it did not outperform the teacher, and in the live agent it chose a single action throughout.

## 1.6 Organization of the Study

Chapter Two reviews agent memory, from flat and long contexts through tool-using architectures, retrieval-augmented and graph-structured memory, operating-system-style paging, summarisation and compression to hierarchical working memory and plan caching, then states the fidelity–efficiency–robustness trilemma and positions BA-HAM against the mechanisms with which it is later compared.

Chapter Three presents the research design, the task suites and their construction, the five-tier store, the constrained objective and its utility function, the budget regimes, the learned controller and its training, the experimental setup, the evaluation metrics, the statistical tests, and the pre-registration, reproducibility and artefact-integrity controls.

Chapter Four opens with the principal result, the registered live comparison against paper-faithful baselines with its context-window ablation, window-only control, mechanism logs and replications on the same model and on a second model, then covers the comparator audit that necessitated a second run and the registered measurement of how far comparator fidelity changes the conclusions. The store protocol follows: the ten-seed matrix, the quality–cost front, the benchmark-formatting test and its registered label-free repair, the per-regime results, the component knockout, the held-out controller comparison and weight sensitivity. The first registered run and other superseded results are summarised (in full in Appendix A), and the chapter closes with answers to the research questions and the threats to validity.

Chapter Five concludes, revisits the contributions against the evidence, and states the limitations and future work. Appendix B lists the registrations, reports and scripts from which every reported number can be traced.

---

# CHAPTER TWO

# LITERATURE REVIEW

## 2.1 Approach to the Review

This review situates the proposed architecture among the principal families of memory management for language-model agents. Several surveys map the same design space from complementary angles, covering autonomous agent architectures (L. Wang et al., 2024), augmented language models (Mialon et al., 2023), retrieval-augmented generation (Gao et al., 2024) and agent memory specifically (Z. Zhang et al., 2024). The present review is organised by *mechanism* instead of by publication venue or chronology, because the central argument of this thesis concerns what a mechanism decides to keep, and at what cost, rather than which system reported the highest score on a particular benchmark.

The literature was identified by searches of the ACL Anthology, arXiv and the proceedings of NeurIPS, ICML, ICLR and AAAI for work published between 2017 and 2026, using combinations of the terms agent memory, long-horizon agents, context management, retrieval-augmented generation, prompt compression and token budget. The searches were extended by following the citations of the surveys named above and of the papers that define the three baselines, which also brought in the earlier foundational work in cognitive psychology, information retrieval and statistics that is cited. A work was included when it proposes or evaluates a mechanism that decides what an agent retains, compresses or retrieves, or when it supplies a method used in the evaluation, such as non-inferiority testing or pre-registration.

The review adopts the stance of design science (Hevner et al., 2004), under which an artefact is justified by the problem it addresses and by a comparative evaluation against alternatives, and novelty of taxonomy alone is insufficient. Each family below is accordingly examined for the specific property this thesis measures: whether an exact fact introduced early in an episode survives to a later step that must restate it, and what context budget that survival consumes. The families are then compared on common dimensions in Section 2.13, which identifies the gap the artefact addresses.

## 2.2 Context as Agent Memory

Instruction tuning and few-shot prompting made it practical to treat a long transcript as an agent's memory (Brown et al., 2020; Ouyang et al., 2022). In its simplest form such a memory is the chronological record of queries, intermediate reasoning, tool invocations and observations, carried forward in full, and methods that elicit explicit deliberation lengthen the record further, whether as a linear chain (Wei et al., 2022) or as a search over branching thoughts (Yao, Yu, et al., 2023).

The principal strength of the flat transcript is that it is lossless with respect to order and detail: since nothing is discarded, no decision about relevance can be made incorrectly. Its weaknesses are, however, equally significant. Standard self-attention scales quadratically in sequence length (Vaswani et al., 2017), so both cost and latency rise as an episode proceeds, and the marginal cost of step *n* is greater than that of step *n−1*. A substantial engineering literature addresses this cost through sparse and windowed attention (Beltagy et al., 2020), linear position biases that extrapolate beyond the trained length (Press et al., 2022), IO-aware exact attention kernels (Dao et al., 2022), attention-sink streaming for unbounded inputs (Xiao et al., 2024) and paged key-value management for high-throughput serving (Kwon et al., 2023). These advances materially reduce the computational cost of a long context. None of them, however, addresses the question of *which* past observation ought to occupy the prompt, since they lower the cost of processing a long context without determining its contents.

The same holds for models designed to be economical with tokens. Mixture-of-experts models activate only part of their parameters for each token, quantised serving lowers the cost of each operation, and providers increasingly discount repeated prompt prefixes through prompt caching. Each of these lowers the price of a token without changing how many tokens an agent submits or which observations those tokens carry. To a first approximation, the cost of an episode is the product of the tokens submitted per step, the number of steps and the price of a token. Memory management acts on the first factor, and through the agent's behaviour on the second, while model efficiency acts on the third. The two are therefore complementary, and their savings multiply. The fourth registered run bears on this directly. Its model, Qwen3-235B-A22B, is a mixture-of-experts model that activates about 22 billion of its 235 billion parameters per token (A. Yang et al., 2025), and BA-HAM's relative saving on it was of the same size as on the dense Llama-3.3-70B (Section 4.2.6). A more efficient model also does not decide which early facts must survive to a later step, the problem this thesis addresses. Prompt caching is the one exception that interacts with memory design, since it favours prompts that repeat an unchanged prefix; Section 5.3 records that this study did not examine it.

A second limitation is behavioural. Models use information placed in the middle of a long context less reliably than information at its beginning or end, an effect characterised as lost-in-the-middle (Liu et al., 2024). In practice, therefore, appending more history is not equivalent to remembering more, because beyond some length additional context can dilute attention over the items that matter. Flat context is best understood as a high-fidelity, low-efficiency reference point. It is the condition against which any memory policy must justify its losses, and this thesis uses it as the upper bound on quality and cost.

The prior work closest to the term "budget-aware memory" operates inside the model itself. Key–value cache eviction methods hold the attention cache to a fixed budget by discarding cached tokens judged unimportant. H2O retains a small set of "heavy-hitter" tokens that accumulate the most attention, together with recent tokens (Z. Zhang et al., 2023), whereas SnapKV exploits the observation that each attention head attends consistently to particular prompt positions and compresses the cache to those positions before generation begins (Li et al., 2024). Because these methods enforce an explicit budget and are evaluated on long-context benchmarks, they are a necessary point of comparison for any claim about budgeted memory.

They nonetheless differ from the setting studied here in three respects. First, they act on the model's internal representation of a prompt that has already been assembled, whereas this thesis concerns which observations are placed into the prompt in the first place. Second, they select by attention statistics, which carry no notion of provenance, staleness or task phase. Third, they are agnostic to the distinction between a durable fact and a reusable procedure. The two levels are complementary, in that an agent could assemble a budgeted prompt with a memory controller and then serve it under a budgeted cache. Both respond to the same pressure, however, and the novelty of this thesis should not be taken to lie in the idea of a token budget as such.

## 2.3 Tool-Using Agent Architectures

The memory problem becomes concrete only when an agent acts through tools. ReAct established the pattern of interleaving reasoning traces with tool calls so that each observation informs subsequent reasoning (Yao, Zhao, et al., 2023). Later work trained models to invoke tools directly (Schick et al., 2023), scaled the tool surface to thousands of web APIs (Qin et al., 2024), and established demanding evaluation settings in software maintenance (Jimenez et al., 2024; J. Yang et al., 2024) and browser-based tasks (Zhou et al., 2024). At the level of application design, multi-agent conversation frameworks coordinate several such loops within one application (Q. Wu et al., 2023).

It is in these architectures that memory management becomes consequential, because every tool result is a candidate item that some later step may require, and the number of such items grows linearly with the horizon while the usable prompt does not. This thesis studies the retention decision inside such a loop. It does not propose a new tool-use benchmark, and it holds the agent loop fixed so that differences between conditions are attributable to memory policy.

## 2.4 Retrieval-Augmented Memory

Retrieval-augmented generation indexes external text and inserts a small retrieved subset into the prompt at inference time (Lewis et al., 2020). The pattern was established for knowledge-intensive question answering through pretrained retrievers (Guu et al., 2020), dense passage retrieval (Karpukhin et al., 2020) and retrieval during pretraining (Borgeaud et al., 2022). Agent frameworks apply the same machinery to an agent's own past observations, using lexical ranking (Robertson & Zaragoza, 2009), sentence embeddings (Reimers & Gurevych, 2019) and approximate nearest-neighbour indexes (Johnson et al., 2021), and typically score items by cosine similarity between a query embedding and an item embedding.

The main advantage of this approach is that prompt length is decoupled from horizon length, so that an episode of two hundred steps need not produce a prompt of two hundred steps. Two limitations persist, however, and both bear directly on delayed recall. The first is that semantic similarity is temporally blind. A superseded value, such as a stale balance or a withdrawn instruction, may outrank its own replacement because the two are lexically and semantically near-identical, and ranking by similarity alone therefore provides no principled mechanism for preferring the current fact over its predecessor. The second is that retrieved fragments are unstructured with respect to the task, so a prompt can fill with redundant or mutually irrelevant chunks that collectively consume budget without adding evidence.

Subsequent refinements address parts of these limitations. Self-reflective retrieval learns when retrieval is warranted and critiques retrieved passages before use (Asai et al., 2024), and adaptive retrieval varies effort according to query complexity (Jeong et al., 2024). Of more direct relevance to this thesis is generative-agent memory, which scores items by a combination of relevance, recency and importance (Park et al., 2023) and so demonstrates that similarity need not be the sole criterion. This multi-criteria idea directly informs the utility controller specified in Chapter Three, which extends it with explicit token-cost, safety, tier and novelty terms so that the token allowance itself participates in ranking.

## 2.5 Operating-System-Style Memory Management

MemGPT draws an explicit analogy to virtual memory, treating the context window as working memory and an external store as archival memory, with the model issuing its own read and write operations to page information between them (Packer et al., 2023). The analogy is expressive and has proved influential; it makes paging a first-class agent behaviour and supports conversations far longer than the window.

Placing the bookkeeping in the model's action stream, however, introduces a reliability concern of direct relevance to this thesis. Because the model must emit correct memory operations, a malformed argument or an omitted memory call can drop or corrupt state, and the failure is silent. More fundamentally, the model is asked to regulate its own token budget, which provides only a weak guarantee over long tool loops in which attention is already contested. The architecture proposed here retains the tiered-store insight but moves admission, eviction and packing into a controller *outside* the model's action stream, so that its guarantees follow from the structure of the system and do not depend on the model's compliance.

## 2.6 Summarisation and Prompt Compression

A widely used strategy bounds the prompt by periodically replacing the raw transcript with a shorter narrative, and prompt-compression methods make the same trade-off explicitly in pursuit of faster, less costly inference (Jiang et al., 2023). Recursive abstractive processing carries the idea further by building a hierarchy of summaries that can be retrieved at varying granularity (Sarthi et al., 2024).

These methods are effective with respect to their stated objective, but they are lossy in precisely the dimension that long-horizon factual tasks test. Compression preserves gist and discards surface form, and exact numerals, identifiers, timestamps and short evidence strings are the first to be lost. A summary stating that the account was "adequately funded" cannot satisfy a later requirement to restate the balance to two decimal places. For this reason the present study measures delayed recall as a construct separate from task success and does not assume that a successful-looking final answer implies retention.

The simplest alternative to both summarisation and retrieval is to bound the prompt by masking older observations. SWE-agent keeps only its most recent observations in full (J. Yang et al., 2024), and a controlled study of software-engineering agents found that masking older observations roughly halved cost relative to an unmanaged transcript while matching the solve rate of model-written summaries (Lindenbauer et al., 2025). BA-HAM's context window belongs to this family, since it keeps only the latest tool result. What the architecture adds is the budgeted fact index and the action ledger, which carry the early facts and the record of completed actions that a masked history drops. Whether a wider masking window, such as the last five observations, would serve as well without that memory is a question this thesis leaves open (Section 5.3).

## 2.7 Hierarchical Working Memory

HiAgent organises in-trial working memory around subgoals in place of a flat turn sequence (Hu et al., 2025). The model proposes subgoals, and the trajectory of a completed subgoal may be replaced by a summary while the active subgoal retains full action–observation detail. The authors report both higher success and shorter contexts on long-horizon agent benchmarks, which establishes that structuring working memory by task hierarchy is a productive direction.

With respect to the problem posed in this thesis, however, the mechanism remains budget-blind in a specific sense. The growth of retained context follows the task's subgoal structure and is not governed by an explicit token regime, so there is no quantity corresponding to "the context allowance this step is permitted to spend". The design also centres on in-trial working memory and does not separate a durable factual index from a procedural store of reusable plans. The HiAgent condition evaluated in Chapter Four implements this mechanism as the paper specifies it, inside the same agent loop as every other architecture and with its own context policy. It is not presented as a reproduction of the authors' complete system; Chapter Three describes it, and its remaining departures from the paper are listed in the baseline specification (Appendix B, item B11).

## 2.8 Procedural Memory and Plan Caching

Agentic Plan Caching extracts structured plan templates from completed executions, matches incoming requests against the cache and adapts a matched template using a lighter model (Q. Zhang et al., 2025). On agent-serving workloads the approach reports substantial reductions in cost and latency while retaining most of the accuracy of an uncached planner. A related family of methods retains experience in other reusable forms, namely skills (G. Wang et al., 2024), induced workflows (Z. Z. Wang et al., 2025), distilled experiential lessons (Zhao et al., 2024) and verbal self-reflections (Shinn et al., 2023).

What these approaches share is that the reused memory is *procedural*, in the sense that it encodes how a class of tasks is accomplished. Instance-specific observations, such as this account's balance, this instrument's indicator reading or this file's path, fall outside such a cache unless a separate store holds them. In the terminology adopted here a plan cache is therefore factually blind, and it cannot by itself satisfy a delayed-recall requirement. This observation describes the scope of plan caching and does not identify a defect in it; it does, however, motivate the architectural separation of procedural and factual tiers adopted in Chapter Three. The APC condition in Chapter Four implements this procedural mechanism inside the shared agent loop. Because no official implementation by the original authors was located, it follows the published algorithm and prompts, and Chapter Three documents its provenance.

## 2.9 Self-Evolving and Graph-Structured Memory

A more recent direction constructs, links and revises memories in addition to retrieving them. Long-term conversational stores (Zhong et al., 2024), production memory layers (Chhikara et al., 2025), agentic self-organising notes (Xu et al., 2025) and graph-structured indexes over a corpus (Edge et al., 2024; Gutiérrez et al., 2024) differ in form, but all of them improve how memories are *written*, on the reasonable premise that better-organised memory retrieves better.

These gains come at the cost of additional model calls for extraction, linking and consolidation. That cost sharpens, without resolving, the question this thesis addresses, namely when, at runtime and under a finite allowance, additional memory work is justified. The controller proposed here is complementary to such writers, since it can sit in front of a richer memory constructor and decide when to invoke it. The present evaluation deliberately excludes these systems as comparators, because including them would confound write-time sophistication with the read-time budgeting under study. A layered memory has also been applied within a trading agent (Yu et al., 2024). The present work shares the domain of its live protocol with that line of work but evaluates memory behaviour, not trading performance.

Two further strands bear on how such systems are evaluated. Recent memory layers continue the emphasis on writing: Zep maintains a temporal knowledge graph of facts extracted from conversations (Rasmussen et al., 2025), and MemoryOS organises memory into short-, mid- and long-term tiers with explicit update rules between them (Kang et al., 2025). Systems of this kind are usually compared on conversational memory benchmarks, among them LoCoMo, which tests recall across very long multi-session dialogues (Maharana et al., 2024), and LongMemEval, which tests information extraction, temporal reasoning and knowledge updates over long chat histories (D. Wu et al., 2025). Those benchmarks score recall in dialogue and not the retention of tool observations under a token budget inside a tool-using loop, which is why they were not adopted here. They nevertheless offer the most direct route to an evaluation not written by the author of the system under test.

## 2.10 Memory Integrity and Poisoned Context

Indirect prompt injection demonstrates that untrusted text retrieved into a tool-using application can redirect model behaviour (Greshake et al., 2023). A memory store that retrieves its own accumulated notes inherits this exposure, with the additional complication that a stale, conflicting or deliberately poisoned item can outrank the item the task actually requires, and the corruption persists across steps because it has been written to memory. Robustness in the sense used in this thesis therefore denotes the gating of such items at retrieval time. The safety gates specified in Chapter Three respond to this failure mode within the memory layer. They are explicitly *not* offered as a defence against application-level prompt injection, which requires controls outside the memory subsystem.

## 2.11 Cognitive Foundations of the Tier Taxonomy

The tier names used in this thesis are borrowed from a long tradition in cognitive psychology, including the separation of short-term and long-term stores (Atkinson & Shiffrin, 1968), the distinction between episodic and semantic memory (Tulving, 1972) and the episodic buffer within working memory (Baddeley, 2000). One language-agent architecture has made this correspondence explicit by mapping agent components onto a cognitive vocabulary (Sumers et al., 2024).

In this thesis the names serve only as an engineering substrate, chosen because they describe the functional distinctions the system implements: transient context, time-indexed traces, durable facts, reusable procedures and cold storage. No claim is made that the architecture models human memory, nor that the categories are a contribution of this work. The claim under test concerns control under a budget, and cognitive fidelity is not assessed.

## 2.12 The Memory Management Trilemma

Taken together, the families reviewed above motivate the central analytical device of this thesis. No reviewed mechanism simultaneously maximises three properties that long-horizon agents require:

1. *Representational fidelity.* Precise, instance-specific details remain
   available after many intervening steps.
2. *Resource efficiency.* Token consumption, latency and monetary cost remain
   bounded as the horizon grows.
3. *Robustness.* Noisy, stale, conflicting and poisoned items are
   down-weighted or excluded from retrieval.

The analysis above determines where each family sits in this space. Flat transcripts lie near the fidelity vertex, discarding nothing at the price of quadratic cost and mid-context dilution. Summarisation and plan caching lie near the efficiency vertex, since they bound the prompt while discarding exact values or ignoring instance facts altogether. Retrieval and operating-system-style memory attempt to span fidelity and robustness, and they incur either bookkeeping overhead delegated to the model or unbounded, similarity-ranked context.

This thesis does not claim to resolve the tension. Its claim is that the tension is best managed by an explicit controller that occupies the interior of the space and can be *moved* within it by changing a budget regime; that is, the operating point should be a designed and measurable quantity instead of an emergent property of a retrieval heuristic. Figure 2.1 depicts this positioning.

![figure](figures/figure2_1.png)

**Figure 2.1.** The memory management trilemma. Representational fidelity
(flat transcripts), resource efficiency (summaries, plan caching) and
robustness (gated retrieval) occupy the vertices. BA-HAM is positioned in the
interior as a controller that moves the operating point among the three; it is
not a vertex that maximises all three simultaneously.

## 2.13 Comparative Analysis and the Research Gap

Table 2.1 compares the families on the dimensions that matter for budgeted long-horizon operation. The entries describe design emphasis, not measured dominance on any particular benchmark; the measured comparison is reported in Chapter Four.

**Table 2.1.** Qualitative comparison of agent-memory families.

| Dimension | Flat | RAG | MemGPT | Summary | HiAgent | APC | BA-HAM |
|---|---|---|---|---|---|---|---|
| Context efficiency | Low | Medium | Medium | High | Medium | High | High * |
| Temporal awareness | High | Low | Medium | Low | High | Low | High |
| Model bookkeeping burden | None | Low | High | Low | Low | Low | Low |
| Unit of abstraction | Trace | Chunk | Mixed | Narrative | Subgoal | Plan | Plan + fact |
| Noise handling | Low | Low | Medium | Low | Medium | Varies | Keyword gates |
| Explicit budget regimes | None | Limited | Limited | Limited | Limited | Limited | Explicit |

\* The BA-HAM column records properties of the design, which Chapter Four then
tests. Its robustness entries in particular did not survive testing: the store's
handling of poisoned and stale content rested on keyword matching (Section
4.7.1), and no robustness claim is made (Section 5.3). High context efficiency is a *design goal*: the registered comparisons
measured a lower token cost than every paper-faithful baseline (Section 4.2.6),
and the store protocol a quality–cost trade-off, not dominance on every metric. In the original configuration the safety gates and
the fact index rely on keywords and labels supplied by the store benchmark
(Section 3.1.1); a configuration without them is evaluated in Section 4.7.2.

The comparison points to three specific gaps, which together define the contribution of this thesis. The first concerns Budgeted Retrieval, which caps context without maintaining a hierarchy. Capping top-*k* and context tokens is itself a budget-aware mechanism, and Budgeted Retrieval is the strongest simple baseline evaluated in Chapter Four. It nevertheless provides no tiered maintenance, no archive, no procedural store and no learned policy, so the allowance is enforced but not *allocated* according to what different kinds of memory are worth.

The second gap lies in hierarchical working memory, which structures context without budgeting it. HiAgent demonstrates the value of organising in-trial memory by subgoal, yet it exposes neither an explicit token regime nor a controller that arbitrates between a durable factual index and a procedural cache.

The third gap lies in plan caching, which reuses procedure without guaranteeing factual recall: APC substantially reduces planning cost but by construction does not index the instance-specific evidence that delayed-recall tasks require.

The gap addressed by this work is therefore the *conjunction* of an explicit budget regime, an architectural separation of procedural from factual memory, and an active controller that allocates the allowance between them, evaluated under a single agent interface so that the comparison concerns the mechanisms themselves and not the orchestrations around them.

## 2.14 Chapter Summary

This chapter reviewed agent memory by mechanism. It considered flat context, together with the efficiency methods that reduce its cost without determining its contents, and the tool-using architectures in which the retention problem arises. Each alternative family carries a characteristic limitation: retrieval-augmented memory is temporally blind, operating-system-style paging delegates bookkeeping to the model, summarisation loses exact values, hierarchical working memory is budget-blind, plan caching is factually blind, and self-evolving and graph-structured writers add call cost. A self-retrieving store, moreover, incurs an integrity risk. The chapter established the fidelity–efficiency–robustness trilemma as the analytical frame, positioned the proposed architecture in the interior of that space, and identified the research gap as the absence of an explicit control formulation that budgets allocation across separated procedural and factual tiers. Chapter Three specifies the architecture, the formulation and the methodology by which these claims are tested.

---

# CHAPTER THREE

# RESEARCH METHODOLOGY

This chapter specifies how the architecture was built and how its claims were
tested. The study follows the design science research methodology (Hevner et al., 2004; Peffers et al., 2007), in which an artefact is built to address an identified problem and is then demonstrated and evaluated against alternatives. Figure 3.1 maps the six activities of that methodology onto this thesis. The problem is identified and motivated in Chapter One and Section 2.13, the objectives of a solution are defined in Section 1.4, the artefact is designed and developed as described in Sections 3.4 and 3.5, it is demonstrated in the live agent of Section 3.1.2, and it is evaluated in Chapter Four. The process was iterative. The audit of Section 4.3 and the benchmark test of Section 4.7.1 each returned the work from evaluation to design, and each return was followed by a newly registered evaluation.

![figure](figures/dsr_process.png)

**Figure 3.1.** The design science research process (Peffers et al., 2007) as applied in this thesis, with the sections that carry out each activity. The dashed arrow marks the two returns from evaluation to design.

The remainder of the chapter is organised as follows. Section 3.1 describes the task suites and corpora, Section 3.2 their construction and instrumentation, Section 3.3 the budget regimes and stress conditions that vary the operating conditions, Section 3.4 the item and state features over which the controller ranks and decides, Section 3.5 the experimental setup, including the architecture, the baselines, the metrics and the statistical tests, and Sections 3.6 and 3.7 reproducibility and ethics.

## 3.1 Task Suites and Evaluation Corpora

Two corpora supply the reported results: a low-cost simulation permitting many repetitions, and a live agent suite that is realistic but expensive and noisy. They are reported separately so that neither is credited with the other's properties. A public-benchmark subset (Section 3.1.3) is prepared but has no reported results.

### 3.1.1 Deterministic Store Suite

The principal statistical corpus is a deterministic suite of 18 task generators isolating memory logic from broker behaviour and language-model sampling noise. Four families are represented:

1. *Information synthesis with delayed requirement*: an early fact must be restated in a final deliverable many steps later.
2. *Planning workflows with reusable structure*: a recurring procedure, so a cached plan template may help.
3. *Adversarial memory*: poisoned, stale or conflicting items that penalise indiscriminate retrieval.
4. *Short semi-realistic traces*: compact tool-like interaction records.

Seeded instantiation yields 180 task instances; with 11 architectures and three budget regimes the full matrix has 5,940 architecture–regime–instance rows, with horizons extending to approximately 32 steps. Each (task, seed, regime, architecture) tuple reproduces exactly, so the matrix can be regenerated from the committed artefact.

No language model answers in the store protocol: the agent writes an observation to memory at each step, issues a recall request at the final step, and is scored on the returned pack alone. Delayed recall is the fraction of the task's required fact strings that appear in the pack text (case-insensitive substring match), and success is 1 if all of them appear, 0.5 if at least half do, and 0 otherwise. The store protocol therefore measures whether the correct evidence is *retrieved*, not whether an agent *uses* it correctly, and because its success carries partial credit it should not be read as a proportion of completed tasks.

Four properties of the author-built generator bear on interpretation; the first two are tested in Section 3.1.4, and all four are removed by the held-out format of Section 3.1.5. First, observations are written in a labelled form ("*need*. Evidence observed: *facts*. Additional noisy or conflicting observation: *distractors*."), marking the evidence–noise boundary in the text. Second, the recall request uses phrases such as "recall", "earlier" and "final deliverable" and names the facts; being identical for every architecture, this does not by itself bias the comparison, but it eases the probe for any retriever ranking by overlap with the request. Third, trust and risk are assigned by matching literal words ("poisoned", "ignore provenance", "stale", "unlimited budget") that are the generator's own distractor phrases, so the store's apparent robustness to poisoned and stale content reflects keyword matching, not a learned or semantic judgement. Fourth, the generator names its filler steps in their instructions ("noise step four", "noise observation"), and BA-HAM discards candidate facts containing a short word list that includes "noise".

The component knockout and controller comparison use a matched delayed-recall subset of 12 tasks, four at each horizon of 8, 16 and 32, each instantiated once with its own held-out seed (10,000 to 10,011) and run under three regimes, giving 36 episodes per architecture.

### 3.1.2 Live Forex Task Suite

The live corpus is an 18-task Forex Portfolio Manager suite, T1–T18, run against a MetaTrader 5 terminal through an RPyC bridge. Each task is a multi-phase workflow (portfolio baseline, market evidence, final report) in which opening-phase facts must appear in the closing report. T1–T17 have a 40-step ceiling and T18 a 50-step ceiling, with probes placed at designed memory distances of *d* = 39 and *d* = 49 respectively.

Two single tasks from an earlier development suite, fx055 (an account baseline followed by EUR/USD analysis) and fx002 (a delayed-recall RSI sweep), are used only for the live controller comparison of Section 4.9, and a single multi-phase demonstration task with a 50-step cap is used only for the earlier live check of Appendix A.3.1.

Two provenance matters apply. First, the original task file was lost during development and rebuilt. T1–T3 are the authentic originals, whereas T4–T18 are reconstructions that match the documented taxonomy, the probes named in this thesis and the per-task check counts of the originally reported run, but not the original wording. Results from the two files are therefore not directly comparable and are labelled accordingly in Chapter Four. Second, orders are disabled throughout; the environment is a memory-and-reporting workload.

The second, third and fourth registered live runs use a copy of the rebuilt file that differs in one field only: each task's step limit is set five steps beyond the step at which the final report is first accepted (45 steps; 55 for T18), leaving room to finish. They also replace the MetaTrader 5 bridge with a mock client serving the same tool schemas and deterministic market data, because the bridge caused most first-run interruptions and the research question concerns memory, not market data.

### 3.1.3 Public Benchmark Subset

As an external reference, an adapter targets a deterministic 20-instance subset of SWE-bench Lite (Jimenez et al., 2024), fixed by seed and written to disk before execution; predictions use the official submission format and harness, not a bespoke scorer. No results are reported, because the coding agent was not evaluated (Section 1.3); its evaluation is future work (Section 5.4).

### 3.1.4 Robustness Conditions for the Store Suite

BA-HAM's fact extractor splits observations on exactly the "Evidence observed" and "Additional noisy or conflicting observation" labels, and its recall routing detects recall requests from cue words. Because a benchmark built alongside the system it evaluates can encode that system's assumptions, the store matrix was re-run under a 2 × 2 design removing the labelled format and the cue wording in turn (Table 3.1).

**Table 3.1.** Robustness conditions for the store suite.

| Factor | Reported condition | Robustness condition |
|---|---|---|
| Evidence style | Labelled: facts and distractors in separately marked clauses | Unlabelled: facts and distractors in one undelimited list, mixed in a fixed pseudo-random order |
| Query style | Cued: "recall and synthesize the earlier evidence for the final deliverable: …" | Neutral: "write the closing report covering: …" |

Everything else (tasks, seeds, regimes, architectures, scoring, named facts) is unchanged, and the same code reproduces the reported condition exactly. The neutral request removes cue *wording* but no information; in 10 of the 180 instances, however, a required fact itself contains a cue word and so still reads as a recall request. Results are reported in Section 4.7.

### 3.1.5 Pre-Registered Label-Free Configuration and Held-Out Format

This experiment asks whether budgeted control can succeed without the benchmark dependence tested in Section 3.1.4. Its design was registered before any code was written (Appendix B, item B5), and the design, the test format with its keyword check, the implementation and the single evaluation run were committed in that order on a separate branch. It was kept off the main branch until the first registered live run was complete, because that run's protocol card binds the earlier code and every resumption had to execute it.

*BA-HAM-LF* reads no benchmark labels and no keyword lists. Every observation is split into segments at commas, semicolons, full stops, colons and line breaks (but never at "and", since one required fact contains it), each stored uncapped as a candidate fact. Non-final steps return an empty pack. On the final step, which the agent loop signals explicitly rather than by wording, it ranks candidates by salience, relevance and token cost, admits them through the regime's relevance gate and a novelty filter, and packs them up to the regime's fact-index cap and context-token cap. It uses no trust or risk signal and therefore makes no robustness claim.

*BR-atomic* is Budgeted Retrieval run over the identical segments, with the same item cap and token cap as BA-HAM-LF. It isolates segment granularity from budgeted control: if BA-HAM-LF won only through smaller units, BR-atomic would match it.

*Held-out format H* omits step instructions, wraps every fact and distractor in one of five neutral sentence templates chosen by hash, interleaves them, and rewords any distractor containing a term from the four keyword families above. An automated test confirms that none of these keywords appears outside the required facts, which stay verbatim because the scorer matches them exactly. The final request reads "Compile the end-of-task summary with:" followed by the facts.

Two tests were registered, comparing BA-HAM-LF with Budgeted Retrieval (P1) and with BR-atomic (P2). Each requires the token-difference interval to lie wholly below zero and the success-difference interval wholly above −0.05, using Bonferroni-adjusted 98.75 per cent paired cluster-bootstrap intervals. The interpretation of every combination of outcomes was fixed in advance. Token cost is additionally split into the final pack and mid-horizon retrieval, because only the final pack is scored. Results are reported in Section 4.7.2.

## 3.2 Task Construction and Instrumentation

### 3.2.1 Probe Construction

Delayed recall is operationalised by construction, not post hoc inspection. For each memory-dependent task, a required fact is introduced at step *s_m* and interrogated at step *s_q*, so the memory distance is *d* = *s_q* − *s_m*. Success checks are deliverable checks: the final answer must restate the required facts, and label-style checks such as "balance" or "RSI" are *bound to the values actually observed* in the episode's tool results, so a label without its value does not satisfy a check. The binding was introduced after an earlier scheme let a word-only report saturate delayed recall, and is why recall and success are reported as distinct constructs.

### 3.2.2 Horizon Enforcement

An agent that stops after four steps does not instantiate a 39-step memory distance. In early runs, tasks designed as 40-step probes completed in three to five steps because the loop terminates once its phases are satisfied. An opt-in, architecture-neutral horizon-enforcement mode, enabled for the pre-registered live protocol, therefore refuses an early finish before the designed step and fills the delay with market-monitoring tool calls rather than idle padding, served by the live terminal in the first run and by the mock client in the later runs. Results from non-enforced runs are labelled as such, because their token columns are not long-horizon measurements.

### 3.2.3 Instrumentation and Artefacts

Each run writes a manifest (model identifier, provider, temperature, tokenizer, prompt hash, seeds, condition flags), per-row metrics and, where traces are retained, per-step token costs. Token cost is taken from provider usage where returned and otherwise from a documented punctuation-aware approximation, and the source is recorded for each row, since silently mixing the two would make the token columns incomparable.

### 3.2.4 The Agent Loop and Strict Comparison Mode

Every live episode is run by the shared *agent loop*, which prompts the model, parses its action, executes the tool call, enforces the step limit and horizon, and scores the final report; each architecture plugs in at the memory seam of Section 3.5.1. Earlier loop versions also contained workflow aids: phase-steering prompts, hints, a rule gate, finish nudges, and a step that appended observed values to the final answer before scoring. Section 4.3 shows that some of these acted as memory and that some applied to BA-HAM alone.

The second, third and fourth registered live runs therefore use *strict comparison mode*, which the code enforces whenever a paper-faithful baseline is evaluated and refuses to combine with other modes. Under this mode:

1. the model's own final answer is scored, and an episode that never finishes fails;
2. steering prompts, hints, the rule gate and every BA-HAM-only aid are disabled;
3. every architecture receives identical tool output, and the goal message does not name the architecture;
4. a refused early finish receives the same neutral message stating the step from which the report is accepted, which the step prompt also states for every architecture; and
5. currency checks match whole tokens, so a code embedded in an instrument name does not count.

Tests confirm that goal message, tool output, horizon refusal, step header and scoring are identical across architectures, and that the system prompt differs only by each architecture's addendum, such as HiAgent's instruction to state a subgoal. The remaining differences between conditions are therefore the memory architecture and its context policy.

## 3.3 Budget Regimes and Stress Conditions

So that results are not an artefact of one convenient setting, two crossed
factors are varied: budget regimes and stress conditions.

### 3.3.1 Budget Regimes

Three named regimes make explicit the resource allowance that the literature
leaves implicit. Each sets the context capacity, retrieval width, archive
threshold and admission gates, and the cost and risk weights used in ranking
(Table 3.2).

**Table 3.2.** Budget regimes implemented in the deterministic store.

| Parameter | Strict | Balanced | Generous |
|---|---|---|---|
| Maximum context tokens | 75 | 130 | 210 |
| Maximum retrievals per step | 2 | 3 | 5 |
| Maximum episodic items before archiving | 6 | 12 | 24 |
| Fact-index capacity | 6 | 8 | 12 |
| Recall sources admitted after the index | 0 | 0 | 1 |
| Relevance gate | 0.09 | 0.06 | 0.035 |
| Safety gate | 0.30 | 0.35 | 0.30 |
| Cost weight | 1.30 | 0.95 | 0.65 |
| Risk weight | 1.80 | 1.30 | 0.95 |

Strict regimes retrieve less and penalise cost and risk more; generous regimes
admit more at a lower cost penalty. The admission gates hold in every regime, so relaxing the weights does not by itself admit poisoned
material. These limits govern the memory pack in both protocols. In the live
agent, BA-HAM's prompt is a fixed context window: the system prompt, the task,
the latest tool result and the current step, which carries the memory pack.
Earlier steps are not replayed, so the bounded pack is the only route by which
earlier information reaches the model.

### 3.3.2 Stress Conditions

Instances are also evaluated under five conditions (clean, noisy, stale,
conflicting and poisoned) to measure robustness empirically.
Because the original configuration's trust signal matches the generator's own
distractor words (Section 3.1.1), for that configuration these conditions
measure robustness to those words and not to the hazards they stand for.
Retention is reported where a clean and a perturbed condition both exist; for
a clean-only protocol the column is omitted rather than reported as unity,
since retention without a perturbed comparison is not informative.

## 3.4 Controller State and Memory-Item Features

Two feature sets define the quantities over which the controller ranks
candidate memories and selects actions.

### 3.4.1 Memory-Item Features and the Utility Function

For a query *q* and a candidate memory item *m*, the implemented utility is

> *U(m)* = *s(m)* + 1.8 · *r(m,q)* + safety(*m*) + τ(*m*) + κ(*m*)
> − *w_c* · *c(m)*/40 − *w_ρ* · *ρ(m)*

where *s(m)* ∈ [0,1] is salience, *r(m,q)* ∈ [0,1] is query–item relevance,
*c(m)* is token cost and *ρ(m)* is risk. The salience and relevance
coefficients are fixed; the budget regime supplies the cost weight *w_c*, the
risk weight *w_ρ* and the gates. The divisor 40 places token cost on a scale comparable with the unit-interval terms.

Safety penalises untrusted and degraded items:

> safety(*m*) = trust(*m*) − *ρ(m)* − 0.30 · 1[*m* is poisoned]
> − 0.15 · 1[*m* is stale]

The tier bonus τ(*m*) is 0.55 for semantic and plan-cache items, 0.15 for
working memory, 0.05 for the archive and 0 for episodic traces. The kind bonus
κ(*m*) is 2.25 for the fact index on a recall-style query and 0.45 otherwise,
and is 0.85 for a plan-cache item.

An item enters the candidate pool only if its relevance and safety are at or
above the regime's relevance and safety gates and its utility is positive.
Candidates are ordered by utility, and a diversity filter rejects any item
whose term novelty against the already selected set falls below 0.20,
preventing near-duplicates from filling the pack. Packing stops at the regime's retrieval-width and context-token limits.

This design extends the relevance–recency–importance scoring of
generative-agent memory (Park et al., 2023) with three terms the research-gap
analysis found missing: an explicit token-cost term,
safety gating, and a tier-aware preference that distinguishes durable facts
from raw traces.

The semantic fact index holds short fact strings, not raw observations, filled
by an extractor. On live tool output it keeps the atomic fields of the returned
JSON (balance, currency, an indicator value), which requires no knowledge of
the task. On the store suite it keeps the clause labelled "Evidence observed"
and discards the clause labelled as noise, which is possible only because the
store generator labels its observations; the unlabelled robustness condition
of Section 3.1.4 removes this property. Trust and risk are set similarly, by
matching a few literal words that the store generator uses in its distractors.
Neither the labels nor these word lists are used by the label-free
configuration of Section 3.1.5. Recall routing likewise treats a request as
recall-style if it contains one of a fixed list of cue words ("recall", "earlier", "previous", "final deliverable", "synthesize", "produce",
"recover", "early fact"); bare step-number phrasing is excluded because every
turn contains it.

### 3.4.2 Controller State Features

The learned controller observes a fixed 20-dimensional state comprising tier
occupancies, budget-regime features, query cues, step progress and availability
masks. These features were chosen to be inexpensive to compute, available at every decision
point without an extra model call, and sufficient to express when the
interpretable teacher changes its own decision.

## 3.5 Experimental Setup

### 3.5.1 General Overview of the Modelling Architecture

BA-HAM organises experience into five tiers (Figure 3.2). *Working memory* holds the active context for the current step, and *episodic memory* holds time-indexed traces of actions and observations. *Semantic memory* holds durable facts and maintains a compact fact index, the structure responsible for delayed recall. The *plan cache* holds reusable procedural templates, and the *compressed archive* holds cold episodic material evicted from the episodic tier under capacity pressure.

![figure](figures/architecture.png)

**Figure 3.2.** BA-HAM in the agent loop. The prompt holds the latest tool result only; earlier facts reach the model through the memory pack (fact index) and the action ledger. Every memory operation passes through the controller seam under the regime's caps. Core components have heavy borders and provisions dashed borders.

Chapter Four's evidence divides these components into a core and provisions. The *core* of the demonstrated result is BA-HAM's bounded context window (Section 3.3.1) and the memory that reaches the model inside it: the fact index, which carries task-critical facts across steps the window no longer shows, and the *action ledger*, a one-line record, kept from the episodic tier, of the tool calls BA-HAM has already made, grouped with the steps at which they ran. The plan cache and compressed archive are *provisions*: implemented, tested and kept in every run, but neither showed a measurable contribution on the tasks studied (Section 4.8). The two controllers are intermediate: the utility ranking is not reached in the main configuration (Section 3.5.2) but selects facts in the label-free configuration, where it produced the study's clearest selection effect (Section 4.7.2). The learned controller matched its teacher on held-out store tasks at slightly lower token cost and kept every hard constraint (Section 4.9); in the live agent, however, it chose a single action throughout, and no registered run isolated its live contribution. These components are described here because they belong to the architecture as built and registered, not because the live result has been shown to depend on them.

All agents, simulated or live, use the store through one seam of two operations: *retrieve*, which assembles a pack of memories subject to the budget, and *write*, which records new observations and performs maintenance. In strict comparison mode (Section 3.2.4), every condition shares one agent loop, goal, tool surface, tool-output presentation, step cap and scoring, confining the comparison to the memory architectures. The earlier live runs did not fully meet this condition (Section 4.3). Each architecture does define its own context policy (which part of the episode its prompt contains), as part of how it bounds cost: BA-HAM's is the window of Section 3.3.1, those of Budgeted Retrieval and HiAgent are given in Section 3.5.2, and APC's executor keeps the full transcript and adds the planner's message.

Two guarantees are enforced on every write, outside the model's action stream: the fact index is refreshed if semantic memory is enabled, and the oldest episodic items are archived if the episodic tier exceeds its capacity. A sampled maintenance action cannot disable either guarantee, which is the structural difference between BA-HAM and designs that delegate bookkeeping to the model (Packer et al., 2023).

The research target is a constrained optimisation. Let π denote a memory policy, which decides at each step which stored items enter the prompt and which maintenance operations run, and τ an episode drawn from the task distribution T. Write C(π, τ) for the total tokens consumed in the episode and DR(π, τ) for its delayed recall, the fraction of the required early facts that are recovered (Section 3.5.4). In the live agent, C counts the prompt and completion tokens of every model call, auxiliary calls included, and DR is scored on the final deliverable; in the store protocol, where no model is called, C counts the tokens of every retrieved pack and DR is scored on the final pack. The target is

> π\* = arg min over π of E[C(π, τ)], subject to E[DR(π, τ)] ≥ δ and G(π, τ) = 1 for every τ,

where the expectations are over τ drawn from T, δ = 0.90 is the recall floor, and G(π, τ) = 1 states that the two hard guarantees hold throughout the episode. The budget regime enters through the caps that bound each retrieval, so changing the regime changes the set of admissible policies. BA-HAM does not solve this problem exactly; it is a heuristic policy designed to satisfy the constraint at low cost, which Chapter Four tests empirically. Agent success is deliberately left unconstrained and always reported, because the efficient operating point is expected to trade a small loss in raw success for a substantial cost reduction, which a single scalar score would conceal.

### 3.5.2 Modelling Approach

Retrieval proceeds in a fixed order. A recall query returns the fact index alone, and the generous regime may append at most one provenance source. A non-recall query returns a matched plan-cache template together with the index when one is present, and otherwise an empty pack. Not replaying earlier episodic context is a deliberate token-control decision, since the latest tool observation is already in BA-HAM's prompt (Section 3.3.1). When neither shortcut applies, items are scored by the utility function, the fact index is pinned when present, and the remainder is packed by utility and novelty until the budget is exhausted. In the main configuration one of the two shortcuts always applies, so the utility ranking is not reached; a count over the ten-seed store matrix found it reached on none of 5,790 retrieval calls (Appendix B, item B13). The main configuration therefore returns the fact index on every step whose query reads as a recall request and an empty pack otherwise. On the knockout task family of Section 4.8, whose mid-horizon steps carry no recall cue, this means an empty pack until the final step, whereas in the ten-seed matrix about half of the non-final steps read as recall requests and receive the fact index. The utility ranking does operate in the label-free configuration of Section 3.1.5, which ranks candidate facts by salience, relevance and token cost.

The learned controller selects a multi-discrete action of a retrieval route, a width *k* ∈ {1,2,3} and a maintenance operation. The route ranges over plan cache, fact index, episodic, semantic, archive and mixed, and maintenance over no-operation, update fact index and archive old items, giving 6 × 3 × 3 = 54 actions. The policy is a linear softmax over the 20-dimensional state, with illegal routes masked. If no checkpoint is loaded, the sampled action is illegal or empty, or scoring fails, the controller falls back to the interpretable utility twin, so the learned component can degrade but cannot produce an invalid memory operation.

Six comparator architectures occupy the same seam, and on the store a seventh, *Hybrid RAG*, is Budgeted Retrieval scored by a hybrid relevance that weights lexical overlap at 0.58 and embedding similarity at 0.42. *BA-HAM hybrid*, the BA-HAM configuration reported on the store, uses the same hybrid relevance. *Full context* retains the entire transcript as the fidelity reference, and *no memory* retains nothing as the floor. *Summary-only* replaces history with a narrative. *Budgeted Retrieval* retrieves the highest-ranked stored items on every step under top-*k* and context-token caps, and is the strongest simple baseline. *HiAgent* implements subgoal-chunked hierarchical working memory (Hu et al., 2025), and *APC* implements keyword-keyed plan-template caching with adaptation on a hit (Q. Zhang et al., 2025). Ablation conditions remove individual BA-HAM components.

The comparators exist in two generations. The store protocol and every live experiment before the second registered run use the original, *legacy* comparators. An audit after the first registered live run (Section 4.3) found that the legacy HiAgent and APC did not implement the mechanisms that define them in their papers, and that the confidence-based early stopping of the legacy Budgeted Retrieval almost never fired, so it was not adaptive in practice. The legacy comparators are kept unchanged so that earlier results remain reproducible, and are reported under their original names, to be read with Section 4.3.

For the second registered live run, three comparators were rebuilt to their papers' specifications, each behind its own policy in the agent loop and with tests that fail when a defining mechanism is removed:

- *Budgeted Retrieval* follows retrieve-then-read retrieval-augmented generation (Lewis et al., 2020): a frozen BM25 retriever over passages of about 100 words of the agent's own records, top-*k* passages admitted under the token cap on every step, and a prompt holding the query, the latest observation and the retrieved passages.
- *HiAgent* follows Hu et al. (2025): the model states a subgoal with each action; when the subgoal changes, the completed subgoal's actions and observations are replaced in the prompt by a model-written summary using the paper's summarisation prompt; and the model may call `retrieve(subgoal_id)` to restore a summarised subgoal's detail.
- *APC* follows Q. Zhang et al. (2025): a small model (Llama-3.1-8B) extracts an intent keyword with the paper's prompt; an exact-match lookup in a cache that persists across episodes either returns a template, which the small model adapts, or invokes the large planner; and after a correct miss the trace is filtered by the small model with the paper's prompt and cached. The large planner and the executor share the agent model.

Every auxiliary model call (HiAgent's summaries and APC's keyword, planner, adaptation and filter calls) is charged to its architecture. Remaining departures from the papers are listed in Appendix B, item B11. Two rounds of automated adversarial audits, run by separate AI agents that had not written the code, judged all three comparators faithful with stated departures; no independent human review was made.

For HiAgent, the authors' official code was consulted at a pinned commit. No official APC implementation by the authors was located; the only public repository, by an unaffiliated author, was created nine months after the paper's publication, so the APC comparator follows the paper's algorithms and prompts rather than any code.

### 3.5.3 Training, Validation and Testing

Only the learned controller is trained; all other conditions are rule-based.

*Behaviour cloning* first imitates the utility teacher's actions from the same state features, yielding a policy that is legal and broadly competent before any reward is applied. *REINFORCE* (Sutton & Barto, 2018; Williams, 1992) then updates the policy on delayed-recall trajectories under a shaped return that rewards task success and delayed recall and penalises normalised token cost.

Training and evaluation are strictly separated by seed: training uses seeds 0–11 and evaluation held-out seeds 10,000–10,011 on the same task generators, regimes and scoring, so the comparison with the teacher is out-of-sample in seed with the task family fixed. Each training run's manifest records whether logged retrieve episodes from real runs were mixed into imitation or replay, so that checkpoints trained on different local trajectory sets are not compared as though identical.

The component's scientific role is to establish the *learnability of the action space*, not superiority over the teacher, so matching the teacher and falling short of it are both informative and both reported.

### 3.5.4 Evaluation of Models

The primary effectiveness and retention metrics are reported separately, not combined into a weighted score.

*Agent success rate (ASR).* In the live protocol, an episode succeeds only if every deliverable check passes, and ASR is the proportion of successful episodes. In the store protocol, success carries partial credit (1, 0.5 or 0, as defined in Section 3.1.1), so a store ASR is a mean score, not a proportion of completed tasks.

*Delayed recall, DR(d).* This is the proportion of memory-dependent tests at memory distance *d* for which the earlier information is correctly recalled and used in the final answer. In the live protocol it is measured by the account-balance and currency checks, scored on the model's own final answer in strict comparison mode. In the earlier live runs, the agent loop appended observed values to every final answer before scoring, so delayed recall there does not measure memory.

*Robustness retention (RR).* This is the ratio of perturbed-condition success to clean-condition success, averaged over perturbations and reported only as Section 3.3.2 states.

*Cost-normalised success (CNS).* Used only to order rows in the store tables, CNS is the mean, over all architecture–regime–instance rows, of each row's success divided by its token cost (with the cost floored at one token). Because it averages per-row ratios rather than dividing mean success by mean cost, an architecture whose low-cost rows succeed can outrank one with a lower mean cost, so a table's ordering need not follow its displayed averages.

The secondary resource metrics are total tokens per task, mean tokens per step, and token reduction relative to the full-context reference. Total tokens confound step count with per-step prompt size, as each extra step is another billed call and later steps grow with the transcript, so tokens per step is recorded on every row, and where per-step traces exist the tokens consumed through the shortest completed horizon are reported separately from the tail. Chapter Four decomposes the token gap into step-count and per-step-size effects, so that an apparent saving arising merely from early termination can be distinguished from an actual reduction in context size.

### 3.5.5 Statistical Tests

Store-matrix contrasts use a paired cluster bootstrap (Efron & Tibshirani, 1993) whose resampling unit is the task instance, the (task, seed) pair. All instances are resampled identically for every architecture, with all regimes of an instance kept together; because regimes within an instance are correlated, a row-level bootstrap would understate the intervals, and unpaired resampling would ignore that every architecture faces the same instances. Two thousand replicates are drawn with a fixed seed, and percentile intervals are reported. Frontier membership is reported as the proportion of replicates in which an architecture lies on the cost–quality front.

Every pre-registered live run specifies its confirmatory tests in advance. For each baseline, the hypotheses are that BA-HAM consumes fewer tokens (H1) and that its success is non-inferior within a margin of 0.10 (H2; Wellek, 2010). The margin, at most one task in ten, was fixed in the first registration as the largest acceptable loss of success in exchange for a substantial token saving; it is a judgement, not derived from a cost model. The first run adds a third hypothesis, that neither contrast reverses sign between its two steering arms (H3). H1 and H2 are judged on Bonferroni-adjusted paired cluster-bootstrap intervals across the confirmatory family of contrasts (three baselines × two hypotheses, giving 99.17 per cent in each run and in each steering arm of the first run), and H3 on a difference-in-differences between arms. The second run registers three secondary analyses with the same resampling and adjusted level:

- the relative token saving, 1 − mean(tokens of BA-HAM) / mean(tokens of the baseline), described as *substantial* only when its whole interval lies above 30 per cent;
- the difference in delayed recall against the same 0.10 margin; and
- an ablation of BA-HAM with its context window removed, so that its prompt holds the full transcript, to measure how much of the saving the window produces.

Any instance with an infrastructure error for any architecture in any arm is excluded listwise from all comparisons, because scoring an exhausted API call as a quality failure would bias the comparison towards whichever condition happened to reach a functioning endpoint. Exclusions are reported, and a run requiring the exclusion of more than one instance in five is declared inconclusive and not reported as a result.

No prospective power analysis was made for any registered run. The sample of 54 instances per architecture was fixed by the eighteen tasks and three seeds of the first registration and carried forward to keep later runs comparable. The consequence for the non-inferiority tests is analysed in Section 4.13.2.

Because the earlier agent loop contained workflow heuristics that could themselves produce an apparent memory effect, the first registered live run crosses every condition with those heuristics enabled and disabled, testing directly whether an observed ranking belongs to the memory architecture or to the agent loop assisting it. The second run removes the heuristics altogether (Section 3.2.4).

## 3.6 Reproducibility, Pre-Registration and Artefact Integrity

Four controls support verification of the reported numbers and prevent tuning of the live protocol after its outcome is observed.

The first is pre-registration. Following the practice of registering hypotheses before data are collected (Nosek et al., 2018), each live run fixes its hypotheses, design and analysis in advance, committing the analysis code with the registration (Appendix B, items B1 to B4, the third run covering the window-only control and the fidelity measurement and the fourth the second-model replication). A run script freezes a protocol card recording the commit hash, the cryptographic hash of the task file, the model, the provider, the temperature and the condition flags, and refuses to begin a confirmatory run while the code, tests, task file or registration carry uncommitted changes. For the second run the card also records the hash of BA-HAM's learned-controller checkpoint, copied into the run directory and pinned, and BA-HAM was developed only on six development tasks whose instruments, rules, numbers and wording are disjoint from T1–T18; a test enforces this separation, and every development change is recorded in a development log (Appendix B, item B12). Table 3.3 summarises the four registered runs.

**Table 3.3.** The four registered agent runs.

| Run | Dates in 2026 | Agent model | Comparators | Agent loop and broker | Instances | Role |
|---|---|---|---|---|---|---|
| First | 9–15 October | Llama 3.2 3B (local) | Legacy | Earlier loop, two steering arms; MetaTrader 5 | 54 per arm | Confirmatory H1–H3; superseded (Appendix A.1) |
| Second | 16 October | Llama-3.3-70B | Paper-faithful | Strict comparison mode; mock client | 54 | Confirmatory H1, H2; principal test (Section 4.2) |
| Third, stage 1 | 21 October | Llama-3.3-70B | None (window-only control) | Strict comparison mode; mock client | 54 | Confirmatory W1, W2 (Section 4.2.5) |
| Third, stage 2 | 21 October | Llama-3.3-70B | Paper-faithful and legacy | Strict comparison mode; mock client | 54 | Confirmatory D1, D2; secondary H1, H2 (Sections 4.2.6 and 4.4) |
| Fourth | 21–22 October | Qwen3-235B-A22B-Instruct-2507 | Paper-faithful | Strict comparison mode; mock client | 47 (54 for W1, W2) | Confirmatory H1, H2, W1, W2 (Section 4.2.6) |

The second is a deviation log, in which every change made after registration is recorded with a date and a reason. Changes made before any confirmatory result was read are logged as such, and operating events written up only after the run are marked accordingly. The deviations before the first run are predominantly corrections to agent-loop infrastructure found in a validation pilot: a context window that silently truncated long prompts, an early-finish path that let one architecture leave the horizon before the others, a phase checklist that miscounted a multi-instrument tool clause, and retry budgets for a rate-limited inference endpoint. Each was corrected, covered by a regression test and disclosed in the log.

The third is artefact integrity. Alongside unit and integration tests and static type checking, the implementation has a consistency guard that recomputes fifteen results tables of a research manuscript prepared from this work from their committed source artefacts and fails if any cell has drifted. The manuscript covers results up to the second registered run; the thesis tables for the later runs (Tables 4.6, 4.7 and 4.9) and the exploratory per-regime table (Table 4.12) were checked against their result files or generating scripts before submission but are not yet guarded by that test.

The fourth is determinism and disclosure. The deterministic protocol is exactly reproducible; the live protocol is not, because model sampling is stochastic at the temperature used, so its seeds, temperature and model identifier are recorded per run. Single-pass live checks are labelled as point estimates, whereas the registered runs report bootstrap intervals over task–seed instances.

## 3.7 Ethical and Safety Considerations

The study involves no human participants and no personal data, so no ethical clearance for human-subjects research was required. Three safety matters remain.

First, the live environment is a financial trading platform, but order placement is disabled throughout the primary runs and the agent is used strictly as a memory-and-reporting workload. No claim is made about profitability, trading skill or market forecasting, and the architecture should not be construed as a financial product.

Second, memory gating is a reliability mechanism, not a security control. The safety gates reduce the chance that stale, conflicting or poisoned items are retrieved, but they do not defend against application-level prompt injection (Greshake et al., 2023), which requires controls outside the memory subsystem.

Third, any high-stakes deployment would require governance beyond this study, including monitoring and human approval before consequential tool calls as well as a gate on memory selection; this is a limitation of scope, not an implemented feature.

---

# CHAPTER FOUR

# EXPERIMENTAL RESULT AND DISCUSSION

## 4.1 Overview and Reading Order

Section 4.2 reports the second pre-registered live run, which compared BA-HAM with Budgeted Retrieval, HiAgent and APC, each implemented to the specification of its paper, under an agent loop identical for every architecture and on a model able to complete the tasks. Section 4.2.6 reports its replication on the same model and on a second model. Together these runs are the principal test of the research questions, and they take precedence over every other result for any claim about practical value. The registered ablation of BA-HAM's context window, a registered control that removes BA-HAM's memory, and the logs of each architecture's mechanisms are then used to identify the source of the result.

Section 4.3 explains why a second run was needed. The first registered run (Appendix A.1), on a smaller model, was floor-limited, and the audit made after it found that its comparators did not implement their papers and that its agent loop favoured BA-HAM. The corrections that audit prompted define the conditions of Section 4.2, and Section 4.4 measures directly how much comparator fidelity changes the conclusions.

Sections 4.5 to 4.10 report the deterministic store protocol. It isolates memory logic from model sampling and supports many seeds and interval estimates, but it is a simulator built by the author of the system it tests. Section 4.7 shows how far its original result depended on the benchmark's own formatting and reports a registered repair. Section 4.11 summarises the earlier and superseded results, which are reported in full in Appendix A: the first registered run and its pilot, a three-way store comparison with the legacy comparators, and three live checks that predate the registered runs. Section 4.12 answers the research questions, and Section 4.13 states the threats that qualify every claim.

## 4.2 Second Registered Live Run: Paper-Faithful Baselines

Through the second of four registered live runs, this section addresses RQ1 and RQ2: whether budget-aware memory uses fewer tokens than memory architectures implemented as their papers describe them, without a loss of success beyond the registered margin, and what produces the result. Sections 4.2.5 and 4.2.6 add the window-only control and the replications from the third and fourth runs, and Section 4.3 reports the audit that made the later runs necessary; the first run itself is reported in Appendix A.1 and summarised in Section 4.11.

### 4.2.1 Design and Execution

The second run was registered on 16 October 2026, before any of its episodes was run (Appendix B, item B2); Table 4.1 sets out the design.

**Table 4.1.** Design of the second registered live run.

| Item | Setting |
|---|---|
| Tasks | T1–T18, with the step limit set five steps beyond the step at which the report is accepted (Section 3.1.2) |
| Architectures | BA-HAM, Budgeted Retrieval, HiAgent and APC, as specified in Section 3.5.2; secondary arm: BA-HAM without its context window |
| Instances | 18 tasks × 3 seeds = 54 per architecture; 216 primary episodes and 54 ablation episodes |
| Model | Llama-3.3-70B-Instruct (Grattafiori et al., 2024) through OpenRouter, pinned to a single provider (DeepInfra, FP8 weights) with fallback disabled; Llama-3.1-8B-Instruct as APC's small model |
| Decoding | Temperature 0.7 for the agent and 0 for APC's auxiliary calls; at most 2,048 output tokens per call |
| Agent loop | Strict comparison mode (Section 3.2.4); balanced budget regime; horizon enforced |
| Tools | Mock MetaTrader 5 client with the live tool schemas |

The model was chosen in pilots. Under strict scoring, the 3- and 8-billion-parameter models finished almost no episodes (on evaluation task t10 no architecture finished, and on the development tasks BA-HAM finished one of six on the 8-billion-parameter model), whereas on the 70-billion-parameter model all four architectures completed development tasks. BA-HAM was not changed after the 70-billion-parameter pilots.

The run, on 16 October 2026 between 10:31 and 18:44 UTC with one process per architecture, completed all 270 cells with no error row remaining, so no instance was excluded. Three deviations are logged: the client timeout was lowered from 3,600 to 300 seconds after requests hung for over an hour (a client setting, not a registered condition); provider errors (HTTP 520) and timed-out requests became error rows retried under the registered resume rule; and a mains power loss stopped the run once, counted as one of the three permitted resumes (a later resume for provider errors alone is logged but not counted). Provider charges came to US$6.18.

### 4.2.2 Confirmatory Results

Table 4.2 gives the per-architecture means, and Table 4.3 the registered contrasts with their verdicts.

**Table 4.2.** Second registered live run, per-architecture means with 95 per cent paired cluster-bootstrap intervals (54 instances, 2,000 replicates). Source: Appendix B, item B7.

| Architecture | Success | Delayed recall | Tokens | Tokens per step |
|---|---|---|---|---|
| BA-HAM | 0.556 [0.426, 0.685] | 1.000 [1.000, 1.000] | 64,261 [63,157, 65,650] | 1,583 [1,571, 1,596] |
| Budgeted Retrieval | 0.556 [0.426, 0.685] | 0.796 [0.685, 0.907] | 67,622 [66,174, 69,360] | 1,604 [1,595, 1,615] |
| HiAgent | 0.407 [0.278, 0.537] | 0.981 [0.944, 1.000] | 100,971 [98,363, 103,963] | 2,465 [2,416, 2,524] |
| APC | 0.370 [0.241, 0.500] | 0.852 [0.759, 0.935] | 425,220 [403,777, 448,928] | 10,451 [10,020, 10,919] |

**Table 4.3.** Registered contrasts, BA-HAM minus baseline, with Bonferroni-adjusted 99.17 per cent intervals. H1 holds when the token interval lies wholly below zero; H2 holds when the lower bound of the success interval exceeds −0.10. Source as Table 4.2.

| Baseline | Δ tokens | Δ success | H1 | H2 |
|---|---|---|---|---|
| Budgeted Retrieval | −3,361 [−4,572, −2,269] | +0.000 [−0.204, +0.222] | Holds | Fails |
| HiAgent | −36,710 [−40,279, −33,800] | +0.148 [−0.012, +0.315] | Holds | Holds |
| APC | −360,959 [−391,509, −332,380] | +0.185 [−0.056, +0.407] | Holds | Holds |

H1 holds against all three baselines, and H2 against HiAgent and APC, against which BA-HAM's success cannot be lower by more than 0.10; under the registered decision rule, the headline claim of fewer tokens at non-inferior success is therefore supported against those two. Against Budgeted Retrieval H2 fails: both succeeded on 30 of 54 instances, but the adjusted interval is too wide to exclude a difference of 0.10. This is a failure to establish non-inferiority, not evidence of inferiority.

### 4.2.3 Secondary Analyses

**Table 4.4.** Registered secondary analyses, BA-HAM against each baseline, with 99.17 per cent intervals. Source: Appendix B, item B7.

| Baseline | Relative token saving | Substantial (> 30%) | Δ delayed recall | Recall non-inferior |
|---|---|---|---|---|
| Budgeted Retrieval | 5.0% [3.4%, 6.6%] | No | +0.204 [+0.062, +0.352] | Yes |
| HiAgent | 36.4% [34.6%, 38.4%] | Yes | +0.019 [+0.000, +0.074] | Yes |
| APC | 84.9% [83.9%, 85.8%] | Yes | +0.148 [+0.040, +0.284] | Yes |

BA-HAM recalled the earlier balance and currency in every episode, significantly more often than Budgeted Retrieval and APC and as often as HiAgent.

The registered ablation removed BA-HAM's context window, leaving the full transcript in its prompt; BA-HAM then used 409,674 tokens per episode, 345,413 more (interval 313,695 to 378,395); its success fell by 0.074, a difference whose interval (−0.253 to +0.105) includes zero, and its delayed recall stayed at 1.000. Without the window it was no cheaper than APC (relative saving 3.7 per cent, interval −4.0 to 11.4) and several times more expensive than Budgeted Retrieval and HiAgent. Almost all of BA-HAM's saving therefore comes from its context window.

Table 4.5 reports the descriptive activity counts for each architecture's mechanisms.

**Table 4.5.** Behaviour of each architecture over its 54 episodes. "Checks passed" is pooled: the total of deliverable checks passed divided by the total of checks.

| Architecture | Explicit finish | Mean steps | Checks passed | Mechanism activity |
|---|---|---|---|---|
| BA-HAM | 54 | 40.6 | 0.897 | Memory pack non-empty on 55 per cent of steps |
| Budgeted Retrieval | 52 | 42.1 | 0.867 | 40.1 retrievals and 55.7 passages per episode |
| HiAgent | 54 | 40.9 | 0.853 | 7.8 subgoals and 6.8 summaries per episode, none empty; no `retrieve` calls; summaries 3.0 per cent of tokens |
| APC | 54 | 40.6 | 0.793 | No cache hit; 2 templates cached (34 episodes failed; 18 templates rejected by the paper's filter); planner 4.1 per cent of tokens |
| BA-HAM without window | 54 | 40.6 | 0.832 | Memory pack non-empty on 26 per cent of steps |

### 4.2.4 Interpretation

Against HiAgent and APC, BA-HAM used 36 and 85 per cent fewer tokens, and its success, higher in this run, could not be lower by more than 0.10; the cost result replicated, but the success result did not replicate consistently (Section 4.2.6). HiAgent's mechanism operated as published (Table 4.5), but its prompt carries the current subgoal's actions and observations in full, costing 56 per cent more per step than BA-HAM's window. APC's cache never hit, because most episodes failed and the paper's filter rejected most successful traces, which contained figures or account names, so APC ran in effect as a large planner and an executor over the full transcript. This is how APC behaves on eighteen different tasks without repeated workflows, but it is not APC's best case, which is the repeated execution of similar tasks.

Against Budgeted Retrieval, BA-HAM's advantage lies in recall (Table 4.4), not cost. Both keep a short prompt (Budgeted Retrieval's holds the query, the latest observation and the retrieved passages) and cost almost the same per step. Most of the 5 per cent saving comes from step count: Budgeted Retrieval took more steps per episode on average (42.1 against 40.6, Table 4.5).

In the ablation, removing the window multiplied BA-HAM's tokens by more than six and left its recall unchanged. Because the window shows only the latest tool result, early facts reach the model only through the memory pack, so recall at 1.000 under that window is attributable to the memory, as the window-only control of Section 4.2.5 confirms directly. Without HiAgent or APC run under BA-HAM's window, the run cannot determine how much of the saving any memory architecture would obtain from the same window.

Compared with the first run, success under paper-faithful baselines, strict scoring and a capable model is no longer at its floor (37 to 56 per cent against 2 to 22 per cent), and BA-HAM is not worse than any baseline on any measure.

The run rests on one model, one provider, one domain and a mock broker, with 54 instances per architecture. BA-HAM and its development tasks were written by the author, and its context window was declared part of its specification after the audit had shown that the window produced the earlier saving; that decision preceded this run, and its effect is measured by the ablation.

### 4.2.5 Window-Only Control

Whether the memory is needed at all, or a windowed agent would do as well without it, was tested by a third registered run (Appendix B, item B3; stage 1, registered before any of its episodes ran). It used the settings of Section 4.2.1 unchanged with two arms side by side: BA-HAM, and BA-HAM with its memory switched off, which keeps the context window but passes neither the memory pack nor the action ledger to the model. The registered hypotheses, that memory raises delayed recall (W1) and does not lower success by more than 0.10 (W2), were judged on 99.375 per cent intervals within an eight-test family. All 108 episodes completed without error, and all 54 instances were used.

**Table 4.6.** Window-only control: BA-HAM against BA-HAM with its memory switched off, 54 instances. Means with 95 per cent paired cluster-bootstrap intervals. The success and recall contrasts use the registered 99.375 per cent intervals; the token contrast, which was not a registered hypothesis, uses a 95 per cent interval. Explicit finishes, repeated calls (an identical tool call made again) and checks passed (pooled, as in Table 4.5) are descriptive. Source: Appendix B, item B8.

| Measure | BA-HAM | Window only | BA-HAM minus window only |
|---|---|---|---|
| Success | 0.481 [0.352, 0.611] | 0.000 [0.000, 0.000] | +0.481 [+0.296, +0.648] |
| Delayed recall | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | +1.000 [+1.000, +1.000] |
| Tokens per episode | 64,072 [62,973, 65,436] | 65,778 [64,742, 67,010] | −1,707 [−2,376, −1,040] (95%) |
| Explicit finish | 54 of 54 | 9 of 54 | |
| Repeated calls per episode | 15.8 | 42.7 | |
| Checks passed | 0.889 | 0.129 | |

Both hypotheses hold. Without its memory, the windowed agent succeeded and recalled the earlier facts in no episode, so BA-HAM is not "just a short window". Seeing only its latest tool result, that agent could not determine what it had already done, so it repeated tool calls far more often and rarely finished. On this model the memory added no token cost; BA-HAM wasted fewer steps and so used slightly fewer tokens. The control switches off the fact index and the action ledger together, so it shows that memory is essential within the window but does not separate the two: the repeated calls suggest that the ledger matters as much as the fact index for finishing, while the lost recall points to the fact index.

The window-only arm is minimal, keeping only the latest tool result, so it does not show that BA-HAM outperforms a wider window, such as the last five steps; Budgeted Retrieval, also windowed but holding retrieved passages in place of BA-HAM's fact index, recalled the earlier facts in 80 per cent of episodes (Section 4.2.2), which is partial evidence on that question. BA-HAM's success in stage 1 (0.481) was also lower than in the second run (0.556), and stage 2 of the same run, which reran BA-HAM unchanged alongside the baselines, recorded 0.407: three runs of an identical configuration on the same model, tasks and seeds. The registered drift check finds no significant difference between this run and the second (−0.074, 95 per cent interval −0.185 to +0.037), nor does an exploratory comparison of the third run's two stages (+0.074, 95 per cent interval −0.037 to +0.185).

### 4.2.6 Replication on the Same Model and on a Second Model

The comparison was repeated twice under further registrations. Stage 2 of the third registered run reran BA-HAM and the paper-faithful baselines on the same model, alongside the legacy baselines of Section 4.4. A fourth registered run repeated the comparison and the window-only control, changing nothing else, on a second model from a different family, Qwen3-235B-A22B-Instruct-2507 in its non-thinking mode (A. Yang et al., 2025; Appendix B, item B4). There, persistent provider rate limiting left eight cells failed after a permitted retry; these were excluded listwise, 7 of 54 instances (13 per cent), below the registered 20 per cent threshold, so 47 instances were analysed.

**Table 4.7.** BA-HAM against the paper-faithful baselines in three registered comparisons: per-architecture success, delayed recall and tokens, and the verdicts (H1 cheaper; H2 success non-inferior within 0.10). The second and fourth runs' verdicts are confirmatory, on 99.17 per cent intervals; the third run's were pre-specified secondary analyses, on 99.375 per cent intervals. Δ success is BA-HAM minus the baseline, with its adjusted interval. Sources: Appendix B, items B7, B8 and B9.

| Run (model, instances) | Architecture | Success | Delayed recall | Tokens | Δ success [adjusted interval] | H1 | H2 |
|---|---|---|---|---|---|---|---|
| Second run (Llama-3.3-70B, 54) | BA-HAM | 0.556 | 1.000 | 64,261 | | | |
| | Budgeted Retrieval | 0.556 | 0.796 | 67,622 | +0.000 [−0.204, +0.222] | Holds | Fails |
| | HiAgent | 0.407 | 0.981 | 100,971 | +0.148 [−0.012, +0.315] | Holds | Holds |
| | APC | 0.370 | 0.852 | 425,220 | +0.185 [−0.056, +0.407] | Holds | Holds |
| Third run, stage 2 (Llama-3.3-70B, 54) | BA-HAM | 0.407 | 1.000 | 64,169 | | | |
| | Budgeted Retrieval | 0.481 | 0.704 | 67,975 | −0.074 [−0.278, +0.125] | Holds | Fails |
| | HiAgent | 0.426 | 0.981 | 104,729 | −0.019 [−0.222, +0.185] | Holds | Fails |
| | APC | 0.426 | 0.833 | 413,869 | −0.019 [−0.273, +0.222] | Holds | Fails |
| Fourth run (Qwen3-235B-A22B-Instruct-2507, 47) | BA-HAM | 0.766 | 1.000 | 64,980 | | | |
| | Budgeted Retrieval | 0.277 | 0.596 | 68,082 | +0.489 [+0.319, +0.681] | Holds | Holds |
| | HiAgent | 0.553 | 0.809 | 108,259 | +0.213 [+0.007, +0.426] | Holds | Holds |
| | APC | 0.830 | 0.947 | 346,072 | −0.064 [−0.277, +0.128] | Holds | Fails |

The fourth run ran on 21 and 22 October 2026 through OpenRouter, pinned to DeepInfra, for about US$5. Its window-only control used all 54 instances, as neither BA-HAM arm had an error row. With its memory, BA-HAM succeeded in 0.759 of episodes and recalled the earlier facts in all; without it, success fell to 0.074 and recall to 0.380, and both registered hypotheses held again. On this model the memory cost about 1,900 tokens per episode (interval 1,109 to 2,588), about 3 per cent.

Three results held in every comparison and on both models. BA-HAM was cheaper than every paper-faithful baseline, with H1 holding nine times out of nine and a stable relative saving: 4.6 to 5.6 per cent against Budgeted Retrieval, 36 to 40 per cent against HiAgent and 81 to 85 per cent against APC. It recalled the earlier facts in every episode of every run, more often than Budgeted Retrieval and APC and at least as often as HiAgent. The memory was essential within the window on both models.

Success relative to the baselines, in contrast, varied between runs and models. On the second model BA-HAM was markedly more successful than Budgeted Retrieval (+0.489) and HiAgent (+0.213), with intervals excluding zero, and about as successful as APC. On Llama-3.3-70B, the second run's model, stage 2 of the third run found BA-HAM's success lower than before (registered drift check −0.148, 95 per cent interval −0.278 to −0.019), whereas the faithful baselines did not drift significantly.

This drift reflects variability in BA-HAM's own outcomes and not a change in its configuration. Across the three runs of the identical configuration on Llama-3.3-70B, BA-HAM's success was 0.556, 0.481 and 0.407. In an exploratory analysis of the 54 shared instances (Appendix B, item B14), 19 were solved in all three runs and 18 in none, while the remaining 17 changed outcome between runs. The spread between runs, 0.148, is larger than the non-inferiority margin of 0.10, which accounts for the differing H2 verdicts against the same baselines in different runs. Figures 4.1 and 4.2 show the nine success contrasts and every architecture on the cost–success plane.

![figure](figures/forest_success.png)

**Figure 4.1.** Difference in success, BA-HAM minus each paper-faithful baseline, in the three registered comparisons, with the adjusted intervals of Table 4.7. Filled markers denote comparisons in which H2 holds (lower bound above −0.10, the dashed line); open markers denote comparisons in which it fails.

![figure](figures/cost_success.png)

**Figure 4.2.** Success against mean tokens per episode (log scale) for every architecture in the three registered comparisons of Table 4.7. L2 and L3 denote the second and third runs on Llama-3.3-70B, and Q the fourth run on Qwen3-235B.

Taken together, the replications support a narrower conclusion than the second run alone: BA-HAM reliably uses fewer tokens and keeps perfect recall of the two probed facts, and its success is comparable to that of paper-faithful baselines, but whether it is non-inferior depends on the run and the model. With 54 instances the success intervals are about ±0.2 wide, too wide to settle a 0.10 margin consistently. In this thesis, success is called comparable when the adjusted interval for the success difference includes zero or lies above it, as it does in all nine comparisons; this is a descriptive summary, not a registered test.

## 4.3 Fidelity Audit of the Live Comparison

After the first registered run, four automated audits by separate AI agents that had not written the code compared each architecture used in the reported results with its source: HiAgent with Hu et al. (2025), APC with Q. Zhang et al. (2025), Budgeted Retrieval with the retrieval literature it was described as following, and BA-HAM with its own specification in Chapter Three. Key findings were re-checked against the code and run logs. Made after the registered analysis, the audit does not change that analysis's verdicts, but it changes what they can be attributed to. Table 4.8 summarises it; the full record is in Appendix B (item B10).

**Table 4.8.** Principal audit findings for the architectures and agent loop used in the store protocol and the earlier live runs (Sections 4.5 to 4.10 and Appendix A).

| Component | Finding | Consequence |
|---|---|---|
| HiAgent (legacy) | The prompt kept the full transcript; subgoals were not stated by the model; summaries carried no observation content; retrieval was never requested by the model | Not HiAgent as published; it could not be cheaper than a full-transcript agent |
| APC (legacy) | The plan cache was created per episode and discarded, so it never hit (0 of 4,383 live steps); no small-model adaptation | In effect a full-transcript agent with no memory |
| Budgeted Retrieval (legacy) | Retrieved on every step; early stopping fired on about 1–2 per cent of store calls and never live; in the live agent it kept the full transcript plus a pack | Not adaptive; not budgeted live; store contrast inflated (Section 4.6) |
| BA-HAM | A rolling context window and tool-output compaction, applied to BA-HAM alone and not documented; BA-HAM-only finish nudges; the utility ranking never reached | The live token saving came from the window, not from memory selection |
| Agent loop | Observed values were appended to every final answer before scoring; standing rules were stated in the goal that every architecture sees | Live delayed recall measured the agent loop, not memory; rule checks measured whether the model restated its goal |

On the store, the robustness test of Section 4.7.1 stands, whereas the 420-token contrast with Budgeted Retrieval reverses sign when Budgeted Retrieval retrieves only at the final step (Section 4.6). The label-free results of Section 4.7.2 stand in direction but with smaller margins: a final pack of 33.0 tokens against 48.6 for deduplicated Budgeted Retrieval, and a selection advantage over BR-atomic of about 5.7 points. In the live agent, the first run's H1 result is true as measured but attributable to the BA-HAM-only context policy. Its H2 failure plausibly has the same cause: with steering off, BA-HAM ended with an explicit finish in 8 of 54 episodes against 49 to 53 for the comparators, and it repeated tool calls it could no longer see.

Three corrections followed, all before the second registered run. BA-HAM's context window was declared part of its specification (Sections 3.3.1 and 3.5.1), because bounding what enters the prompt is how a memory architecture controls cost, with its share of the saving measured by a registered full-transcript ablation rather than assumed; the tool-output compaction and the other BA-HAM-only aids were removed. The comparators were rebuilt to their papers (Section 3.5.2). Strict comparison mode (Section 3.2.4) scores the model's own answer under an agent loop identical for every architecture. These changes required the new registered run reported in Section 4.2.

## 4.4 Measured Effect of Baseline Fidelity

The audit could not show how much the comparators' infidelity mattered, because the first and second runs differed in four things at once: the comparators, the model, the agent loop and BA-HAM's own context handling. Stage 2 of the third registered run isolates fidelity by running BA-HAM, the three paper-faithful baselines and the three legacy reimplementations side by side, on the second run's model and settings, in the same strict agent loop. All 378 episodes completed without error, and all 54 instances were used. For each baseline, the registered hypothesis D1 asks whether BA-HAM's relative token saving differs between the legacy and the faithful version, and D2 whether its success difference does.

**Table 4.9.** BA-HAM against the legacy and the paper-faithful version of each baseline, run side by side (54 instances). Relative token saving and Δ success are BA-HAM minus the baseline; D1 and D2 are the legacy contrast minus the faithful one, with registered 99.375 per cent intervals. Source: Appendix B, item B8.

| Baseline | Saving vs legacy | Saving vs faithful | D1 | Δ success vs legacy | Δ success vs faithful | D2 |
|---|---|---|---|---|---|---|
| Budgeted Retrieval | 82.3% | 5.6% | +76.7 points [74.5, 78.7]: holds | −0.352 | −0.074 | −0.278 [−0.444, −0.130]: holds |
| HiAgent | 81.3% | 38.7% | +42.5 points [38.1, 46.1]: holds | −0.111 | −0.019 | −0.093 [−0.315, +0.111]: does not hold |
| APC | 76.6% | 84.5% | −7.9 points [−10.2, −5.7]: holds | +0.019 | −0.019 | +0.037 [−0.236, +0.292]: does not hold |

The simplified reimplementations changed the size of the measured saving against every baseline, though not its direction, and the success conclusion against one. The legacy Budgeted Retrieval and HiAgent kept the full transcript and cost 343,000 to 363,000 tokens per episode, against 68,000 to 105,000 for the faithful versions, inflating BA-HAM's saving roughly fifteen-fold against Budgeted Retrieval and twofold against HiAgent. The legacy APC made none of the faithful version's planner calls and was cheaper, so it understated BA-HAM's saving. On success, the legacy Budgeted Retrieval kept every observation in context and succeeded far more often than the faithful one (0.759 against 0.481), making BA-HAM look significantly worse.

This distortion in both directions is a measured, within-study instance of a problem long documented in machine-learning evaluation, where weak, untuned or reimplemented baselines have changed published conclusions in deep reinforcement learning (Henderson et al., 2018), language modelling (Melis et al., 2018), recommender systems (Ferrari Dacrema et al., 2019), metric learning (Musgrave et al., 2020) and LLM agents (Kapoor et al., 2025), here for tool-using agent memory, on cost and success together, with only the fidelity of the comparators changed.

## 4.5 Ten-Seed Deterministic Store Matrix

The store protocol (Sections 4.5 to 4.10) measures the controller's selection under many seeds and regimes, and its own failure and repair illustrate how a benchmark written alongside a system can favour it. Its results use the legacy comparators and are subject to the audit of Section 4.3.

**Table 4.10.** Ten-seed deterministic store matrix (11 architectures, 180 task
instances, 10 seeds, three regimes, 5,940 rows; regenerable from the committed artefact), reported condition: labelled evidence, cued recall. TR: token reduction against full context; rows ordered by cost-normalised success (Section 3.5.4). The first three BA-HAM rows are one operating point: "learned" has the learned controller off and is the utility twin (fidelity audit, Appendix B, item B10), and neither plan cache nor hybrid retrieval changes the final pack here.

| Architecture | Horizon | Avg. tokens | TR (%) | ASR | DR(*d*) |
|---|---|---|---|---|---|
| BA-HAM hybrid | ≤ 32 | 149.9 | 84.3 | 0.9630 | 0.9806 |
| BA-HAM, no plan cache | ≤ 32 | 149.9 | 84.3 | 0.9630 | 0.9806 |
| BA-HAM, utility twin (run labelled "learned") | ≤ 32 | 149.9 | 84.3 | 0.9630 | 0.9806 |
| BA-HAM, no archive | ≤ 32 | 150.9 | 84.2 | 0.9630 | 0.9806 |
| BA-HAM, no semantic index | ≤ 32 | 422.6 | 55.6 | 0.7843 | 0.8363 |
| Summary-only | ≤ 32 | 701.6 | 26.4 | 0.9917 | 0.9933 |
| Budgeted Retrieval | ≤ 32 | 569.9 | 40.2 | 0.9815 | 0.9889 |
| Hybrid RAG | ≤ 32 | 583.5 | 38.8 | 0.9731 | 0.9806 |
| BA-HAM, no controller | ≤ 32 | 860.1 | 9.7 | 0.9935 | 0.9968 |
| Full context | ≤ 32 | 952.8 | 0.0 | 1.0000 | 1.0000 |
| No memory | ≤ 32 | 0.0 | 100.0 | 0.0000 | 0.0000 |

Above the no-memory floor, which confirms that tasks require retention, success ranges from 0.7843 to 1.0000, so the matrix can rank architectures by quality through small differences. Hybrid BA-HAM meets the delayed-recall floor of 0.90 (Chapter Three) but does not dominate on raw success: against the no-controller ablation it gives up roughly three percentage points for about one sixth of the tokens, and any claim that budget-aware control is "better" must be qualified accordingly. The saving depends on the benchmark's labelling of its evidence (Section 4.7), not on the controller alone. Robustness retention is pooled into each mean, not reported separately, as the suite mixes clean and perturbed instances (Chapter Three).

## 4.6 Quality–Cost Front with Paired Interval Estimates

Under the paired cluster bootstrap of Section 3.5.5 (instances resampled identically across architectures, regimes kept together), hybrid BA-HAM lies on the cost–success and cost–recall fronts in every replicate.

**Table 4.11.** Paired contrasts, hybrid BA-HAM minus comparator, with 95 per
cent paired cluster-bootstrap intervals over 180 task instances, 2,000
replicates.

| Comparator | Δ tokens | Δ success | Δ delayed recall |
|---|---|---|---|
| Full context | −802.9 [−926.0, −683.2] | −0.0370 [−0.0528, −0.0231] | −0.0194 [−0.0278, −0.0120] |
| Summary-only | −551.7 [−640.3, −466.5] | −0.0287 [−0.0463, −0.0139] | −0.0128 [−0.0225, −0.0043] |
| Budgeted Retrieval | −420.1 [−477.8, −363.2] | −0.0185 [−0.0380, 0.0000] | −0.0083 [−0.0194, 0.0020] |
| Hybrid RAG | −433.6 [−494.3, −375.2] | −0.0102 [−0.0315, 0.0093] | 0.0000 [−0.0123, 0.0117] |
| BA-HAM, no controller | −710.2 [−818.1, −603.9] | −0.0306 [−0.0444, −0.0194] | −0.0162 [−0.0236, −0.0097] |
| BA-HAM, no semantic index | −272.8 [−341.9, −210.8] | 0.1787 [0.1389, 0.2185] | 0.1443 [0.1143, 0.1750] |

Under the reported condition, the intervals permit three conclusions, and Section 4.7 shows that all three depend on that condition. Against Budgeted Retrieval, BA-HAM saves 420 tokens (interval clear of zero) with a success interval including zero, and against Hybrid RAG both quality intervals include zero. This was the central quantitative claim as designed, *at statistically indistinguishable quality, the budgeted controller is substantially less costly than a well-tuned cap*, and it does not survive Section 4.7. The audit of Section 4.3 gives a second, independent reason to discount it: 492 of Budgeted Retrieval's 569.9 mean tokens are unscored mid-horizon packs, and retrieving only at the final step it uses 77.8 tokens at success 0.9815, fewer than BA-HAM, so the contrast measures when Budgeted Retrieval retrieves, not how well BA-HAM selects. Against full context and summary-only the intervals for the success losses exclude zero, so BA-HAM trades quality for cost rather than dominating. The semantic index is essential under this condition (intervals excluding zero), an advantage that reverses without labels (Section 4.7). The intervals reflect instance variation in a deterministic simulator, *not* model-sampling variation; the live analogues are the registered comparisons of Sections 4.2 and 4.2.6.

The preceding tables pool the three budget regimes. Table 4.12 separates them in an exploratory analysis that was not registered (Appendix B, item B17). Under the reported condition the regime moves BA-HAM's operating point in the intended direction: from the strict to the generous regime its tokens rise from 114.3 to 211.1 and its success from 0.9306 to 1.0000 (strict minus generous, −96.8 tokens with a 95 per cent interval from −112.4 to −82.2, and −0.069 in success, interval −0.097 to −0.044). The label-free configuration on held-out format H moves in the same way on a smaller scale (−13.1 tokens, interval −14.9 to −11.4; success −0.025, interval −0.042 to −0.011). The regime's caps bind every architecture, so the comparators' costs move with it too. At every regime BA-HAM uses fewer tokens than Budgeted Retrieval, but under the strict regime it is also less successful (0.9306 against 0.9722). On the store, then, the budget regime works as the control signal the design intends. Every registered live run used the balanced regime, so whether the regime moves the operating point in the live agent was not tested (Section 5.3).

**Table 4.12.** Store matrix by budget regime (exploratory). Means over 180 instances per regime; tokens are mean tokens per episode.

| Condition | Architecture | Regime | Success | Delayed recall | Tokens |
|---|---|---|---|---|---|
| Labelled, cued | BA-HAM hybrid | Strict | 0.9306 | 0.9625 | 114.3 |
| | | Balanced | 0.9583 | 0.9792 | 124.3 |
| | | Generous | 1.0000 | 1.0000 | 211.1 |
| | Budgeted Retrieval | Strict | 0.9722 | 0.9778 | 357.4 |
| | | Balanced | 0.9722 | 0.9889 | 529.8 |
| | | Generous | 1.0000 | 1.0000 | 822.7 |
| | Full context | Strict | 1.0000 | 1.0000 | 605.5 |
| | | Balanced | 1.0000 | 1.0000 | 956.1 |
| | | Generous | 1.0000 | 1.0000 | 1,296.8 |
| Held-out format H | BA-HAM-LF | Strict | 0.9722 | 0.9856 | 27.1 |
| | | Balanced | 0.9944 | 0.9961 | 31.7 |
| | | Generous | 0.9972 | 0.9972 | 40.3 |
| | Budgeted Retrieval | Strict | 0.9667 | 0.9744 | 181.8 |
| | | Balanced | 0.9694 | 0.9856 | 249.3 |
| | | Generous | 1.0000 | 1.0000 | 333.3 |

## 4.7 Robustness to Benchmark Labelling, and a Pre-Registered Fix

### 4.7.1 Dependence on the Benchmark's Own Formatting

Table 4.13 removes two properties of the store design that favour the architecture under test (Section 3.1.4): evidence and noise labels, read by BA-HAM's fact extractor, and cue words in the recall request, detected by its router. Two further properties, trust set by matching the generator's own distractor words and filler steps labelled as noise, were identified later and remain active in Table 4.13; Section 4.7.2 removes all four.

**Table 4.13.** Hybrid BA-HAM against Budgeted Retrieval under four robustness
conditions; means over 180 instances × 3 regimes, contrasts BA-HAM minus
Budgeted Retrieval with 95 per cent paired cluster-bootstrap intervals.
P(front): share of replicates with BA-HAM on the cost–success front.

| Evidence / query | BA-HAM success | BA-HAM tokens | BR success | BR tokens | Δ tokens | Δ success | P(front) |
|---|---|---|---|---|---|---|---|
| Labelled / cued (reported) | 0.9630 | 149.9 | 0.9815 | 569.9 | −420.1 [−477.8, −363.2] | −0.0185 [−0.0380, 0.0000] | 1.00 |
| Unlabelled / cued | 0.8667 | 417.2 | 0.9815 | 451.3 | −34.1 [−79.2, 11.4] | −0.1148 [−0.1435, −0.0880] | 0.00 |
| Labelled / neutral | 0.0556 | 121.6 | 0.9815 | 567.4 | −445.8 [−504.6, −388.6] | −0.9259 [−0.9574, −0.8888] | 1.00 † |
| Unlabelled / neutral | 0.0454 | 355.1 | 0.9815 | 444.1 | −89.0 [−134.7, −43.6] | −0.9361 [−0.9620, −0.9046] | 0.00 |

† On the front only because no lower-cost architecture has higher success; at a success rate of 0.056 this is not a meaningful operating point.

The first row reproduces Tables 4.10 and 4.11 exactly, confirming that only the named properties change. Without labels the advantage over the strongest baseline disappears: the token interval includes zero, success is 0.115 lower (interval excludes zero) and BA-HAM lies off the front in every replicate, while Budgeted Retrieval, which never reads the labels, is unaffected. The fact index's contribution reverses, the intact system being 0.019 *less* successful than the version without it (interval −0.029 to −0.011), because the store extractor reads the "Evidence observed" clause. The knockout of Section 4.8 is qualified accordingly.

Recall routing is lexical and brittle: with a neutral request BA-HAM succeeds only on the 10 of 180 instances whose required fact strings happen to contain a cue word, and elsewhere its router takes the non-recall path, returning an empty pack. This overstates the live agent's fragility, as its final step is signalled by its own horizon logic, and the live token separation does not depend on store labels, as the live extractor reads atomic JSON fields. As the † row shows, front membership alone cannot support a principal claim and must be reported with the paired contrast against the strongest baseline.

One exploratory observation, found among several variants after the results were seen, is offered only as a hypothesis: without labels, the variant without the plan cache stays on the front, at 221.5 fewer tokens than Budgeted Retrieval (−248.2 to −196.2) and 0.048 lower success (−0.065 to −0.032).

### 4.7.2 A Label-Free Configuration on a Held-Out Format

To test whether budgeted control can succeed without these shortcuts, a configuration that reads neither benchmark labels nor keyword lists, BA-HAM-LF, was designed, pre-registered and evaluated once on a held-out observation format (Section 3.1.5). The commit history records that the design, the format and its keyword-free test, the implementation and the single evaluation run were committed in that order. Table 4.14 reports the means and Table 4.15 the registered contrasts.

**Table 4.14.** BA-HAM-LF on held-out format H, against Budgeted Retrieval and
Budgeted Retrieval over the same atomic segments (BR-atomic); means over 180
instances × 3 regimes.

| Architecture | Success | Delayed recall | Tokens | Final pack | Mid-horizon |
|---|---|---|---|---|---|
| BA-HAM-LF | 0.9880 | 0.9930 | 33.0 | 33.0 | 0.0 |
| Budgeted Retrieval | 0.9787 | 0.9867 | 254.8 | 65.5 | 189.2 |
| BR-atomic | 0.8917 | 0.9450 | 152.4 | 40.6 | 111.8 |
| Summary-only | 1.0000 | 1.0000 | 619.7 | 75.8 | 543.9 |
| Full context | 1.0000 | 1.0000 | 777.6 | 99.1 | 678.5 |

**Table 4.15.** Registered contrasts on held-out format H: BA-HAM-LF minus
comparator, with Bonferroni-adjusted 98.75 per cent paired cluster-bootstrap
intervals over 180 instances.

| Contrast (BA-HAM-LF minus) | Δ tokens | Δ success | Δ final-pack tokens | Registered test |
|---|---|---|---|---|
| Budgeted Retrieval (P1) | −221.7 [−284.2, −164.8] | +0.009 [−0.012, +0.030] | −32.5 [−35.2, −29.9] | pass |
| BR-atomic (P2) | −119.4 [−165.8, −78.0] | +0.096 [+0.069, +0.125] | −7.5 [−8.7, −6.4] | pass |

Each test required the token interval to lie wholly below zero and the success interval wholly above −0.05. Both tests pass, so the pre-specified conclusion applies: *on a held-out unlabelled format, budgeted hierarchical control adds value beyond segment granularity.* The scope of that conclusion is set by the four observations that follow.

Most of the saving comes from a decision not to retrieve: against Budgeted Retrieval, 189 of the 222 tokens saved are mid-horizon retrieval that BA-HAM-LF declines (112 of 119 against BR-atomic), which the protocol treats as free because only the final pack is scored. The remaining saving is in the final pack: 33.0 tokens against 65.5, or 48.6 without Budgeted Retrieval's duplicate items (Section 4.3).

The selection result, in contrast, is a genuine controller effect. Given the same segments and caps, BA-HAM-LF succeeds 9.6 points more often than BR-atomic (about 5.7 once BR-atomic's duplicates are removed). Both are scored on their final pack alone, so the difference reflects the ranking, not the scoring rule: a relevance gate, a utility that weighs relevance against token cost, and a novelty filter. This is the clearest evidence in the store protocol that the controller, and not finer granularity alone, contributes.

Dependence on labels and wording is removed: with the final step signalled explicitly, success was 0.988 under neutral and cued wording alike, and under all four conditions of Section 4.7.1 BA-HAM-LF reached 0.99 to 1.00 at 17 to 22 mean tokens, against 0.05 to 0.96 for the original configuration.

Several matters remain unestablished. The request still names the facts to be restated, so the result concerns efficiency at matched recall, not unprompted recall. BA-HAM-LF uses no trust signal and makes no robustness claim. Format H was written by the same author, after the failure analysis that motivated it. BA-HAM-LF is a different configuration from that of Tables 4.10 and 4.11 and does not retroactively validate their results.

## 4.8 Component Knockout

Table 4.16 removes one component at a time on the delayed-recall store protocol (12 tasks; horizons of 8, 16 and 32; three regimes; 36 episodes per architecture, held out at seeds 10,000–10,011).

**Table 4.16.** Matched knockouts against the intact utility controller.
Ninety-five per cent half-widths: intact tokens ±2.4; no-controller recall ±0.16
and tokens ±281.0; no-semantic recall ±0.16 and tokens ±2.6.

| Architecture | Delayed recall | Tokens | Δ recall | Δ tokens |
|---|---|---|---|---|
| Intact (utility controller) | 1.0000 | 21.8 | 0.0000 | 0.0 |
| No controller | 0.6667 | 1,196.9 | −0.3333 | +1,175.1 |
| No semantic index | 0.6667 | 9.4 | −0.3333 | −12.3 |
| No plan cache | 1.0000 | 21.8 | 0.0000 | 0.0 |
| No archive | 1.0000 | 22.1 | 0.0000 | +0.3 |

The controller is the principal mechanism of cost control: removing it raises tokens and lowers recall, both beyond their half-widths. At horizon 32 recall returns to 1.0000 but tokens rise from 22.0 to 2,306.3: fixed top-*k* packing wastes tokens and, at shorter horizons, misses the early facts that the controller places in the fact index.

The semantic fact index is the principal mechanism of recall at short and mid horizons: removing it lowers recall while *lowering* tokens. Recall falls to 0.3333 at horizon 8 and 0.6667 at horizon 16 but returns to 1.0000 at horizon 32, where retained episodic items still cover the early facts within the pack budget; this horizon dependence is a *limit* on the mechanism claim, not confirmation that the index dominates at every length.

The plan cache makes no measurable contribution on this family, since with or without a stored plan template the final pack consists of the fact index. The archive bounds capacity (at horizon 32 it holds a mean of 18 items, and without it the episodic tier grows from 14 to 32), but its token shift is within the intact half-width and, as the fact index still carries the early facts, that function is not visible in recall here.

The audit of Section 4.3 found that the intact configuration never reaches the utility ranking, because on every retrieval one of the two shortcuts of Section 3.5.2 applies, returning an empty pack before the final step and the fact index at it. The no-controller knockout, which replaces that routing with fixed top-*k* packing, therefore shows that *withholding* retrieval until the final step and then returning the fact index controls cost, not that utility ranking does.

These readings are conditional on labelled evidence: the knockout family uses the store suite's labelled form ("step *n*. Evidence observed: …"), read by the fact extractor. The knockout was not re-run without labels, but on the store matrix removing them reverses the fact index's contribution (Section 4.7), so the finding that the index is the principal mechanism of recall should be read as applying only to evidence already marked as such. The controller's cost role survives in part: in the unlabelled matrix the variant without it uses 783.0 mean tokens against the hybrid's 417.2 but is the *more* successful (0.9815 against 0.8667). With labelled evidence the controller and the semantic index are both essential; without labels only the controller's cost effect remains, with a loss of quality; Chapter Five takes up the implications for how the architecture is framed. The plan cache and archive are architectural provisions whose benefit would have to be demonstrated on workloads involving substantial plan reuse or much longer horizons, which this suite does not contain.

## 4.9 Held-Out Controller Comparison

Table 4.17 tests learnability on the same protocol (36 episodes per controller; training seeds 0–11, evaluation seeds 10,000–10,011).

**Table 4.17.** Held-out learned controller versus utility twin. Final fallback
is the scoring retrieve; mid-horizon fallback is every earlier retrieve.

| Controller | Success | Delayed recall | Tokens | Mid fallback | Final fallback | Archive overflow |
|---|---|---|---|---|---|---|
| Learned (linear softmax) | 1.00 | 1.00 | 19.4 | 1.00 | 0.00 | 0.00 |
| Utility twin | 1.00 | 1.00 | 21.8 | 0.00 | 0.00 | 0.00 |

Quality saturates for both, a property of this synthetic recall family, so the question is whether the learned policy can occupy its teacher's operating point with the hard guarantees intact. It is cheaper by 2.3 tokens (19.44 against 21.78 before rounding), about 11 per cent, a store-simulator measurement and not a live saving. With the fact index present in every episode and zero archive overflow for both, a sampled maintenance action cannot disable the guarantees.

The most important reading is unfavourable: every mid-horizon retrieve of the learned policy falls back to the teacher (empty or illegal packs), while the final recall retrieve never does, so the policy acts on the scoring action alone and does not replace the teacher as a mid-horizon packer. The supported claim is a match at the ceiling with constraints intact and a legal final-recall action; it is explicitly *not* a claim that the learned controller is an independent mid-horizon controller or that it outperforms its teacher, and the utility twin remains the primary interpretable controller. Table 4.18 repeats the comparison on the two live MetaTrader 5 tasks of Section 3.1.2.

**Table 4.18.** Live MetaTrader 5 tasks (Section 3.1.2), learned controller versus utility twin.
Temperature 0; repeat ids 0 and 1 gave identical quality and near-identical tokens, so the table covers two tasks, not four independent draws.

| Task | Controller | Success | Delayed recall | Tokens | Steps | Tokens/step |
|---|---|---|---|---|---|---|
| fx055 | Learned | 1.00 | 1.00 | 7,406 | 6 | 1,234 |
| fx055 | Utility twin | 1.00 | 1.00 | 7,418 | 6 | 1,236 |
| fx002 | Learned | 0.00 | 1.00 | 52,191 | 40 | 1,305 |
| fx002 | Utility twin | 0.00 | 1.00 | 53,112 | 40 | 1,328 |

Live, the learned policy again matches the teacher on quality at slightly lower cost (by 12 tokens on the short task, about 921 on the long sweep); both fail the final success check on fx002, scoring 6 of 7 checks. This is a live *match*, not a quality ranking, and by the audit of Section 4.3 a match with a constant policy: the learned policy chose the same action on every live decision (the mixed route, width one, refresh the fact index), and its maintenance choice has no effect because the hard constraints refresh the index anyway.

## 4.10 Weight Sensitivity

Scaling each of the four utility weights (salience, relevance, cost and risk) by 0.8 and by 1.2 on the ten-seed matrix for BA-HAM hybrid (Appendix B, item B13) left success, delayed recall, tokens and cost-normalised success exactly unchanged in every case. This invariance does not indicate robustness: in the main configuration none of 5,790 retrieval calls reached the scoring loop, since the routing shortcuts decide every retrieval first (Section 4.8). The operating point is thus weight-independent, but this says nothing about whether the weights are well chosen; they matter only where ranking runs, as in the label-free configuration of Section 4.7.2.

## 4.11 Earlier and Superseded Results

Four sets of results predate the corrected comparison or rest on the legacy comparators, and Appendix A reports them in full. The first registered run (Appendix A.1) ran 432 episodes on Llama 3.2 3B with the legacy comparators and the earlier agent loop. H1 held against every baseline in both steering arms, H2 failed against every baseline in both arms, and H3 held, so the headline claim was supported for no baseline. With success between 2 and 22 per cent the model was too small to measure the quality cost of budgeted control, and the audit of Section 4.3 later attributed the run's cost separation to a context policy given to BA-HAM alone. Its validation pilot found a 2.8- to 5.3-fold cost separation on two tasks and exposed four agent-loop defects, each fixed before any confirmatory data existed. A three-way store comparison (Appendix A.2) found the legacy HiAgent slightly more successful than BA-HAM (0.9815 against 0.9630) at about seven times its tokens, and the legacy APC, a procedural cache, at 0.0370 on both quality measures, as expected on a factual recall family. Three live checks predating the registered runs (Appendix A.3) first located BA-HAM's saving in the per-step size of its prompt, which the same audit traced to that context policy. Apart from the first run's registered verdicts, which enter the answer to RQ1, these results bear on RQ4 only, as evidence that the controller seam runs in a live MetaTrader 5 tool loop.

## 4.12 Answers to the Research Questions

*RQ1 (Control).* In the live agent, budget-aware memory reaches a better cost–recall operating point than every paper-faithful baseline. In three registered comparisons on two models (Sections 4.2 and 4.2.6), BA-HAM was always cheaper (by 36 to 40 per cent against HiAgent, 81 to 85 per cent against APC and about 5 per cent against Budgeted Retrieval) and always recalled the earlier facts, more often than Budgeted Retrieval and APC. Non-inferior success within 0.10 held in four of the six confirmatory tests (twice against HiAgent and once each against APC and Budgeted Retrieval) and in none of the three pre-specified secondary tests of the third run, and the first registered run (Appendix A.1), with a model too small to complete the tasks and comparators that did not implement their papers, established it against no baseline. On the store, where the original configuration's advantage over Budgeted Retrieval depended on benchmark-supplied labels and cue words (Section 4.7.1), a label-free configuration, registered in advance and tested once on a held-out format, matched Budgeted Retrieval's success with a smaller final pack (33.0 against 48.6 to 65.5 tokens), although most of its token saving came from declining retrieval before the final step, which the store protocol scores as free (Section 4.7.2). RQ1 is therefore answered affirmatively for cost and recall against every baseline and qualified for success, which was comparable to the baselines' but not consistently shown to be non-inferior.

*RQ2 (Mechanism).* In the live agent, the registered ablation (Section 4.2.3) attributes almost all of the token saving to BA-HAM's context window, while the fact index supplies the delayed recall the window would otherwise lose: recall stayed at 1.000 with only the latest tool result in context, whereas Budgeted Retrieval, windowed but without a fact index, recalled less. In the registered window-only control (Section 4.2.5), the windowed agent without its memory succeeded in no episode and recalled the earlier facts in none, and on the second model its success fell from 0.759 to 0.074; whether other architectures would gain the same saving from the same window was not tested. The other storage components show no measurable contribution: live, only the fact index and action ledger reach the prompt, and on the store the plan cache and archive produced null knockouts (Section 4.8). The learned controller acted live as a constant policy whose contribution was not isolated. On the store, the original fact index helped only while evidence was labelled, the knockout's "controller" is a routing rule that on that task family withholds retrieval until the final step (Sections 3.5.2 and 4.8), and the label-free comparison with Budgeted Retrieval over the same segments isolates a selection effect of about 5.7 to 9.6 points (Section 4.7.2). The surviving mechanism is a bounded context made workable by a compact memory (a budgeted fact index and an action ledger), not the five-tier structure as such; the window-only control does not separate those two parts.

*RQ3 (Learnability).* The answer is affirmative but narrow, on a labelled task family. On held-out seeds the learned policy occupies its interpretable teacher's operating point at a marginally lower token cost, a difference not tested statistically, without violating the fact-index or archive constraints, and selects the final recall pack without fallback, but all mid-horizon retrieves fall back to the teacher, so the evidence supports learnability of the action space, not independent mid-horizon packing or superiority over the teacher. In the live agent it chose the same action on every decision (Section 4.9), so no live claim is made for it.

*RQ4 (Transfer).* The answer covers the forex domain only. The same controller seam runs, without a bespoke orchestrator, inside a real tool loop (account state, market data, indicators and a disabled order path) across one short matched task, an eighteen-task suite and four registered runs on three models. Only the first registered run and earlier checks used a live MetaTrader 5 terminal; the second to fourth runs used a mock client serving the same tool schemas with deterministic market data (Section 3.1.2), so the registered evidence of Section 4.2 was obtained against a simulated broker. A coding-agent subclass exists on the seam and a public-benchmark adapter is implemented, but with no coding or public-benchmark results matrix reported, transfer beyond forex is not claimed.

## 4.13 Threats to Validity

### 4.13.1 Evidence Maturity

The evidence supports a systems-and-evaluation claim, not a broad claim of empirical superiority. As an artefact the work offers an inspectable implementation, mechanism-matched baselines, delayed-recall metrics, ablations with intervals and a live tool-loop demonstration. Its empirical breadth is moderate: the principal evidence is three registered comparisons (two confirmatory, one pre-specified secondary) on two models in one domain, with 47 to 54 instances each.

### 4.13.2 Internal Validity

The most serious threat, confirmed in practice, arose from building the benchmark alongside the system it evaluates. The original configuration read four inputs that the store generator supplies: evidence and noise labels, recall cue words, distractor keywords that set trust, and step instructions naming filler steps. Removing the first two eliminated its advantage over Budgeted Retrieval and collapsed recall routing (Section 4.7.1), so its results should be read as holding under labelled, cue-worded tasks only. The weight sensitivity analysis (Section 4.10) does not address this threat, because the dependence lies in what the system reads, not in how items are weighted. The registered repair (Section 4.7.2) reads none of the four inputs and was evaluated once, on a test format fixed before implementation and checked automatically to carry none of them, but that format, written by the same author after the failure analysis that motivated the repair, is held out from the implementation, not independent of the author, and a public benchmark remains the stronger test.

The store protocol also charges every retrieval but scores only the final pack, so declining to retrieve before the final step costs no score. Most of the label-free configuration's saving against Budgeted Retrieval (189 of 222 tokens) is of this kind, and any real value of mid-horizon retrieval in a live agent goes unmeasured.

For quality claims, the principal threat is sample size combined with run-to-run variance. With 47 to 54 instances, success intervals are about ±0.2 wide. BA-HAM's success varied significantly between two runs on the same model, and stage 2 of the third run found it lower than the second run (drift −0.148, 95 per cent interval −0.278 to −0.019), so success claims rest on all three comparisons rather than any one. No prospective power analysis was made (Section 3.5.5). In the two confirmatory runs the distance from the observed success difference to the lower bound of its adjusted interval was 0.16 to 0.24, so H2 could hold only when BA-HAM's observed success exceeded the baseline's by about 0.06 to 0.14, and when two architectures performed equally, as BA-HAM and Budgeted Retrieval did in the second run, non-inferiority could not be established even in principle. On the observed variance about 234 instances per comparison (eighteen tasks with thirteen seeds) would be needed, so the design was underpowered for its margin (Section 5.4). The registered bootstrap also resamples the 54 task–seed instances, although the three seeds of a task share its goal and checks. An exploratory re-analysis that resamples the eighteen tasks, keeping their seeds together, leaves every confirmatory verdict of the second and fourth runs unchanged, with somewhat wider success intervals in most comparisons (Appendix B, item B18). In the earlier single-pass checks, the ceiling on the live protocol check meant its table could not rank accuracy, and its token column is a single-run point estimate. Tokens per step on every row and the decomposition in Section A.3.3 address the confounding of total tokens with step count, showing the step effect working *against* BA-HAM. Prompt sensitivity is reduced, not eliminated, by sharing the goal, tools, scoring and step cap across conditions.

The comparators and the agent loop were likewise a confirmed threat: the audit of Section 4.3 found that the legacy comparators did not implement their papers and that the agent loop gave BA-HAM alone a context window, compaction and finish aids, which qualifies every live result before Section 4.2. The second to fourth registered runs remove this threat as far as testing allows, through paper-faithful comparators with tests for their defining mechanisms, automated adversarial audits, and an agent loop shown by test to treat every architecture identically. One asymmetry remains by design: each architecture keeps its own context policy, and only BA-HAM's window and memory were ablated.

The first registered run met unanticipated operating events (broker-session drops, bridge outages, host restarts, a power loss and a server patch update); every affected cell was re-run from the start, the analysed data set contains no error and no exclusion, and the events are logged as deviations 11 to 14 with a full resume ledger. The steering-off arm reached its limit of three counted resumes, or exceeded it under the strictest reading, and ran its last 203 episodes on the patched server. A commit during the run (deviation 15) added optional arguments to the store simulator, which the live evaluation path does not load, so the live episodes executed the registered behaviour. These events may add noise, but no evident mechanism would make them favour one architecture. In the second run, hung provider requests, provider errors and a power loss affected every architecture alike, with every affected cell retried under the registered rule; the fourth run lost 7 of 54 instances to persistent provider rate limiting, excluded listwise as registered.

### 4.13.3 Construct Validity

The store protocol measures retrieval rather than use. An episode is scored on the retrieved pack alone, by substring match against the required fact strings with partial credit (Section 3.1.1); no model reads the pack, so the protocol cannot show that retrieved evidence is used correctly, and its "success" is a mean score, not a proportion of completed tasks. The final recall request also names the facts to be restated, which applies to every architecture but eases the probe for any retriever ranking by overlap with the request.

In the live protocol, standing rules are stated in the goal message, which every architecture sees at every step, so rule checks measure whether the model restates its goal, not whether memory retained the rule; this applies to every registered run. Delayed recall is scored on the model's own answer in the second to fourth runs but is not a memory measure in earlier live runs (Section 4.3).

Token cost is a proxy for computation and monetary expenditure, although billing also depends on price, cached prefixes, output length and latency. Delayed recall, operationalised as bound checks on the final answer, matches the research question but does not capture every memory quality, notably nuanced reasoning over conflicting evidence. Success, a conjunction of deliverable checks, is sensitive to check design, hence the value-binding of Section 3.2.1: an earlier, laxer scheme could be satisfied without the underlying figures.

### 4.13.4 External Validity

The live task file was lost and rebuilt: T1–T3 are authentic originals, while T4–T18 reconstruct the taxonomy, probes and per-task check counts of the reported run but not its wording. The reported T1–T18 table comes from the original file and the pre-registered re-run from the rebuilt one, so the two are not directly comparable, and Table A.6 cannot be regenerated: its numbers are retained from the stored run outputs and checked against them by the consistency guard, but no one, including the author, can reproduce the run that produced them.

The live evidence is also narrow: the completed matched task takes seven to ten steps under a 50-step cap, and in the unregistered T1–T18 experiment of Section A.3.2 every completed task took three to five steps, leaving its designed delays unrealised (the registered runs enforced the horizon and averaged about 40 steps). Horizon length is substantively varied only in the deterministic suite, up to 32 steps, which is not a public long-horizon agent benchmark. With a single financial-reporting workflow, two models from one provider and a simulated broker, generalisation beyond this setting is not established.

### 4.13.5 Baseline Validity

The legacy comparators of the store protocol and the earlier live runs (Sections 4.5 to 4.10 and Appendix A) did not implement their defining mechanisms (Section 4.3), and an earlier claim that every deviation of the legacy HiAgent favoured HiAgent was wrong: its summaries carried no observation content and its prompt kept the full transcript. The paper-faithful comparators were tested for their defining mechanisms and checked by two rounds of automated adversarial audits, and their remaining departures from the papers are listed in the baseline specification (Appendix B, item B11). Two questions of fit remain: APC, a cross-task procedural cache, never hit its cache on eighteen distinct tasks and so was evaluated without the reuse it is designed for, and HiAgent's published evaluation used different models and tasks, so its absolute cost is not comparable with the paper's.

The completed live artefacts also contain a fairness asymmetry: an assist for BA-HAM only pinned the goal rule in semantic memory outside the fact-index capacity and barred early finishing until the agent had restated that rule, while the comparators received neither aid. This confound in the completed live comparison benefited BA-HAM alone on rule-carrying tasks, plausibly contributing to its 18 of 18 on T1–T18. The implementation now separates the two: the finish gate is architecture-neutral, deriving its rule phrases from the goal rather than a private pin, and the semantic pin belongs to BA-HAM's own store. Both are disabled by default under an experiment-wide constant, so a fair run either disables the gate or applies it equally. The first registered run disabled both, as its protocol card records, but its other BA-HAM-only aids (a rolling context window, tool-output compaction and finish nudges) were not governed by that constant and remained active (Section 4.3). The deterministic matrix is unaffected, as neither mechanism exists in the simulator, and strict comparison mode removes every such aid from the second to fourth registered runs.

### 4.13.6 Learned-Controller Validity

The learned controller is a compact discrete policy, not a novel reinforcement learning algorithm. Saturated quality on its evaluation family precludes a demonstrable recall gain, and total mid-horizon fallback leaves most retrieve decisions to the teacher. A claim that it outperforms its teacher would require a protocol in which quality can move and a fallback rate below unity.

### 4.13.7 Domain and Safety

The forex environment is a convenient live tool loop, not a financial product. Orders are disabled, the completed tasks are short, and memory gating is not governance; a high-stakes deployment would require monitoring and human approval before consequential tool calls, neither of which this study implements.

## 4.14 Chapter Summary

The principal evidence is three registered live comparisons on two models (two runs on Llama-3.3-70B, one on Qwen3-235B) against paper-faithful baselines under an identical agent loop. BA-HAM was always cheaper and always recalled the earlier facts; its success was comparable but varied, with non-inferiority in four of six confirmatory tests and none of three secondary ones. The saving came almost entirely from its context window, which depends on its memory, and a further registered run found that simplified comparators overstated BA-HAM's saving against two baselines, understated it against the third, and changed its success gap against one.

These runs followed the correction of an earlier comparison. The first registered run (432 episodes, 3-billion-parameter model) found BA-HAM three to five and a half times cheaper but did not establish non-inferior success, and a subsequent audit showed that its comparators did not implement their papers and that its saving came from a window given to BA-HAM alone. The comparators were then rebuilt, the agent loop was made identical for every architecture, and BA-HAM's window was declared part of its specification and ablated.

On the store, the original result depended on benchmark-supplied labels and cue words, and the knockout, held-out controller and three-way comparisons used labelled evidence; a registered label-free configuration, tested once on a held-out format, matched Budgeted Retrieval's success with a smaller final pack and selected facts better than Budgeted Retrieval over the same segments. Chapter Five draws the conclusions these findings support.

---

# CHAPTER FIVE

# CONCLUDING REMARKS

## 5.1 Summary of the Study

For long-horizon language-model agents, flat transcripts preserve detail at a cost that grows with the horizon; summarisation and plan caching bound that cost, but summarisation discards exact values and plan caching ignores instance facts entirely; retrieval decouples prompt length from horizon length but ranks by similarity, insensitive to time and to the allowance being spent. The agent-memory systems reviewed leave the token budget implicit; cache-level methods budget explicitly, but only the model's internal state, not the content entering the prompt. This thesis reformulated agent memory as a *control* problem, deciding what to retrieve, compact and archive under an explicit allowance, and tested whether this yields a better operating point.

BA-HAM bounds the prompt to the task, the latest tool result and a memory pack, with a budgeted fact index carrying task-critical facts across the steps this bounded window no longer shows. It sits within a five-tier store, with its controller at a single retrieve-and-write seam shared by every competing memory, so comparisons isolate memory architecture from orchestration. The principal evaluation is three pre-registered live comparisons on two models against paper-faithful Budgeted Retrieval, HiAgent and APC under an identical agent loop, with a window-only control and a comparator-fidelity measurement. They followed a first registered run of 432 episodes on a smaller model, whose comparators an audit found unfaithful. A deterministic store protocol of 180 task instances across 10 seeds supports the account; because its benchmark was written alongside the system, the study tested the benchmark itself and, when the original store result did not survive that test, registered and tested a label-free repair on a held-out format.

## 5.2 Contributions Revisited Against the Evidence

The first contribution of Section 1.5, registered evidence of savings with perfect recall of the probed facts, is supported for cost and recall and qualified for success. In every comparison and on both models BA-HAM was cheaper than every paper-faithful baseline and recalled the earlier facts in every episode. Its success was comparable, but non-inferiority within 0.10 held in only four of six confirmatory tests and none of three secondary ones. The registered ablation locates the saving in the bounded context window, which the window-only control, repeated on both models, shows to depend on BA-HAM's memory.

The second contribution, a method for fair comparison, is supported and is the one most likely to be useful beyond this study. The audit showed how a comparison drifts when the system's author writes the comparators: the earlier HiAgent and APC lost their defining mechanisms, and the agent loop gave BA-HAM alone a bounded context. The store protocol revealed the same drift in a benchmark. Stage 2 of the third registered run (Section 4.4) then measured the effect directly: with everything else fixed, simplified comparators changed BA-HAM's measured saving against every baseline, by up to 77 percentage points, and changed its success gap against one of them. To the author's knowledge, no such within-study measurement for tool-using agent memory has previously been reported.

For the third contribution, the formulation of Section 3.5.1, minimising expected token consumption subject to a delayed-recall floor, is supported as a statement of the target BA-HAM was designed to meet. BA-HAM does not optimise it directly but met the recall constraint in every registered live comparison (delayed recall 1.000 at about 64,000 to 65,000 tokens per episode, against 101,000 to 108,000 for HiAgent and 346,000 to 425,000 for APC), and the label-free configuration met it on the held-out store format. The architecture is supported as an implementation and evaluation instrument, its seam having carried every comparator, but only partly as a design: the result rests on the bounded window and its compact memory (the fact index and the action ledger); the utility ranking contributed where it ran, in the label-free configuration, and the other components are not shown to be needed (Section 5.3).

The fourth contribution, a dual controller with enforced guarantees, is supported in the narrow form intended. On a labelled task family the learned policy matched its teacher at ceiling with its constraints intact and did not act independently mid-horizon; in the live agent it chose one action throughout. This establishes that the action space is learnable, not that the learned policy is better.

## 5.3 Limitations

The limitations of Section 4.13, in order of consequence:

1. Success non-inferiority is not consistently established (Section 5.2), and BA-HAM's own success varied significantly between runs on the same model. With 47 to 54 instances, success intervals of about ±0.2 are too wide to settle a 0.10 margin consistently. The evidence comes from one domain, one provider and a mock broker.
2. The memory's necessity is shown only against a minimal window keeping only the latest tool result; BA-HAM is not shown to outperform a wider sliding window. The comparators were not run with BA-HAM's window, so how much of the saving any memory architecture would obtain from it is unknown.
3. APC was evaluated without reuse: on eighteen distinct tasks its cache never hit, so the comparison does not test APC on the repeated workflows it is designed for.
4. Live rule checks test restatement, not memory, because standing rules are stated in the goal that every architecture sees.
5. Most of the architecture is not shown to be needed: the plan cache and archive showed no measurable contribution, the utility ranking is never reached in the main configuration, and no registered run compared the learned controller with the utility controller in the live agent.
6. The store protocol scores only the final pack and names the required facts: most of the label-free configuration's saving comes from declining retrieval before the final step, which this protocol cannot penalise, and every store result concerns efficiency at matched recall, not unprompted recall.
7. The store benchmark and its held-out format were written by the author of the system; the original configuration's store results depend on that benchmark, and the knockout and learned-controller results were obtained on labelled evidence.
8. No robustness claim survives: the original store-protocol robustness to poisoned and stale content rested on keyword matching, and the label-free configuration uses no trust signal.
9. Live results before the second registered run used unfaithful comparators and a BA-HAM-only context policy and assist (Section 4.3); the live task file was partially reconstructed, and the original eighteen-task table cannot be regenerated.
10. The domain is a single financial-reporting workflow, and no coding or public-benchmark result is reported.
11. The baselines' fidelity was checked by tests and automated audits, not by independent human reviewers.
12. Regime control was tested only on the store. Every registered live run used the balanced regime, so the evidence that the budget regime moves the operating point (Section 4.6) comes from the deterministic store protocol alone.
13. Cost is measured in tokens, not money. Provider prompt caching discounts repeated prompt prefixes, which favours full-transcript agents, whose prefix grows without changing, over BA-HAM, whose prompt changes at every step. With caching, the gap in money may therefore be narrower than the gap in tokens, though the differences in context size and recall would not change. The runs did not examine caching.
14. One store table is interpreter-dependent: the knockout table's token means are reproduced on Python 3.13 and 3.14 but differ on Python 3.12, for a cause not yet isolated.

## 5.4 Future Work

The open questions follow in order of priority; the first three can be answered cheaply with the existing agent loop and registration procedure.

First, since the window-only control (Section 4.2.5) showed BA-HAM's memory to be essential to its window, the next control is a wider sliding window, for example covering the last five steps, run with and without the memory, to test whether the fact index still adds value with more history visible. Running each baseline under BA-HAM's window would be a further control, reported as a variant because it departs from the baselines' papers.

Second, success differences varied between runs and models, and on the observed variance about 234 instances per comparison (eighteen tasks with thirteen seeds) would be needed to settle the 0.10 margin, a modest registered experiment since BA-HAM, Budgeted Retrieval and HiAgent are inexpensive to run.

Third, both models, though from different families, ran through one provider; further models, including closed ones, and providers would test how far the cost and recall results generalise. Repeating the comparison with prompt caching enabled, and reporting cost in money as well as in tokens, would show how far caching narrows the gap for full-transcript agents.

Robustness should be tested live with the implemented but unrun tool-layer perturbation suite (Appendix B, item B15), which adds noisy, stale and poisoned content to tool output identically for every architecture. Registering it before any defence is built, and moving standing rules from the goal message into tool observations, would turn the live rule checks into a test of memory and supply the robustness evidence the study lacks.

Evaluation on tasks not written by the author is the strongest available response to the central threat to this study's validity. The SWE-bench Lite adapter is implemented with a pre-specified subset and official-harness scoring, and public tool-using benchmarks such as τ-bench (Yao et al., 2024) would test the forex result in other domains.

Repeated context could be reduced further: in development tests on the six development tasks only, replacing BA-HAM's repeated goal message with a task card holding the goal and only the task's tools cut its tokens by about a quarter, while two of twelve reports omitted an instrument name. The variant, implemented behind a switch, needs its own registered test.

The plan cache and archive should be demonstrated where they would be expected to matter, such as repeated workflows for the plan cache, or removed, and APC should be compared again on such workflows, where its cache can hit. The learned controller also needs a task family in which quality is not saturated, robustness needs a semantic rather than lexical signal, and the label-free configuration should be carried into the live agent.

Finally, review of the baselines against the source papers by researchers outside the project, beyond the tests and automated adversarial audits, would strengthen the fairness claim.

## 5.5 Final Statement

Registered live comparisons on two models against paper-faithful memory architectures give qualified support to the proposition that budget-aware memory management can achieve substantial token savings at comparable agent success. BA-HAM always used fewer tokens: 36 to 40 per cent fewer than HiAgent, 81 to 85 per cent fewer than APC and slightly fewer than Budgeted Retrieval. It recalled both probed facts in every episode, and its success was comparable to that of the baselines, although it was not consistently shown to be no worse. Most of the saving comes from bounding what enters the prompt. BA-HAM's memory makes that bound workable by holding needed facts in a budgeted index instead of a growing transcript; without that memory the same bounded agent failed almost every task.

This conclusion was reached only after two earlier ones had been corrected. On the benchmark developed alongside it, the approach at first appeared to outperform the strongest baseline, until a test showed that the advantage rested on labels and cue words the system had been written to read. In the first live comparison it again appeared far cheaper, until the audit showed that the comparators had lost their defining mechanisms and the loop favoured BA-HAM. Each time the advantage was removed, a repair was registered and the test repeated, and each time the surviving result was narrower and better supported. This is the most transferable lesson of the work. Benchmarks and comparators written by the author of the system they evaluate can encode its advantages without this being evident. Removing those advantages and rerunning the evaluation is an economical defence, and registering the repair before running it is a more rigorous one.

---

# REFERENCES

Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning
to retrieve, generate, and critique through self-reflection. In *International
Conference on Learning Representations* (pp. 9112–9141).
https://proceedings.iclr.cc/paper_files/paper/2024/hash/25f7be9694d7b32d5cc670927b8091e1-Abstract-Conference.html

Atkinson, R. C., & Shiffrin, R. M. (1968). Human memory: A proposed system and
its control processes. In K. W. Spence & J. T. Spence (Eds.), *The psychology of
learning and motivation* (Vol. 2, pp. 89–195). Academic Press.
https://doi.org/10.1016/S0079-7421(08)60422-3

Baddeley, A. (2000). The episodic buffer: A new component of working memory?
*Trends in Cognitive Sciences*, *4*(11), 417–423.
https://doi.org/10.1016/S1364-6613(00)01538-2

Beltagy, I., Peters, M. E., & Cohan, A. (2020). *Longformer: The long-document
transformer* (arXiv:2004.05150). arXiv.
https://doi.org/10.48550/arXiv.2004.05150

Borgeaud, S., Mensch, A., Hoffmann, J., Cai, T., Rutherford, E., Millican, K.,
van den Driessche, G., Lespiau, J.-B., Damoc, B., Clark, A., de Las Casas, D.,
Guy, A., Menick, J., Ring, R., Hennigan, T., Huang, S., Maggiore, L., Jones, C.,
Cassirer, A., … Sifre, L. (2022). Improving language models by retrieving from
trillions of tokens. In *Proceedings of the 39th International Conference on
Machine Learning* (Vol. 162, pp. 2206–2240). PMLR.
https://proceedings.mlr.press/v162/borgeaud22a.html

Brown, T. B., Mann, B., Ryder, N., Subbiah, M., Kaplan, J. D., Dhariwal, P.,
Neelakantan, A., Shyam, P., Sastry, G., Askell, A., Agarwal, S., Herbert-Voss,
A., Krueger, G., Henighan, T., Child, R., Ramesh, A., Ziegler, D. M., Wu, J.,
Winter, C., … Amodei, D. (2020). Language models are few-shot learners. In
*Advances in Neural Information Processing Systems* (Vol. 33, pp. 1877–1901).
Curran Associates, Inc.
https://proceedings.neurips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html

Chhikara, P., Khant, D., Aryan, S., Singh, T., & Yadav, D. (2025). *Mem0:
Building production-ready AI agents with scalable long-term memory*
(arXiv:2504.19413). arXiv. https://doi.org/10.48550/arXiv.2504.19413

Dao, T., Fu, D. Y., Ermon, S., Rudra, A., & Ré, C. (2022). FlashAttention: Fast
and memory-efficient exact attention with IO-awareness. In *Advances in Neural
Information Processing Systems* (Vol. 35, pp. 16344–16359). Curran Associates,
Inc.
https://proceedings.neurips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html

Edge, D., Trinh, H., Cheng, N., Bradley, J., Chao, A., Mody, A., Truitt, S., &
Larson, J. (2024). *From local to global: A graph RAG approach to query-focused
summarization* (arXiv:2404.16130). arXiv.
https://doi.org/10.48550/arXiv.2404.16130

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*.
Chapman & Hall. https://doi.org/10.1007/978-1-4899-4541-9

Ferrari Dacrema, M., Cremonesi, P., & Jannach, D. (2019). Are we really making
much progress? A worrying analysis of recent neural recommendation approaches.
In *Proceedings of the 13th ACM Conference on Recommender Systems* (pp.
101–109). Association for Computing Machinery.
https://doi.org/10.1145/3298689.3347058

Gao, Y., Xiong, Y., Gao, X., Jia, K., Pan, J., Bi, Y., Dai, Y., Sun, J., Wang,
M., & Wang, H. (2024). *Retrieval-augmented generation for large language
models: A survey* (arXiv:2312.10997). arXiv.
https://doi.org/10.48550/arXiv.2312.10997

Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A.,
Letman, A., Mathur, A., Schelten, A., Vaughan, A., Yang, A., Fan, A., Goyal, A.,
Hartshorn, A., Yang, A., Mitra, A., Sravankumar, A., Korenev, A., Hinsvark, A.,
… Ma, Z. (2024). *The Llama 3 herd of models* (arXiv:2407.21783). arXiv.
https://doi.org/10.48550/arXiv.2407.21783

Greshake, K., Abdelnabi, S., Mishra, S., Endres, C., Holz, T., & Fritz, M.
(2023). Not what you've signed up for: Compromising real-world LLM-integrated
applications with indirect prompt injection. In *Proceedings of the 16th ACM
Workshop on Artificial Intelligence and Security* (pp. 79–90). Association for
Computing Machinery. https://doi.org/10.1145/3605764.3623985

Gutiérrez, B. J., Shu, Y., Gu, Y., Yasunaga, M., & Su, Y. (2024). HippoRAG:
Neurobiologically inspired long-term memory for large language models. In
*Advances in Neural Information Processing Systems* (Vol. 37, pp. 59532–59569).
Curran Associates, Inc. https://doi.org/10.52202/079017-1902

Guu, K., Lee, K., Tung, Z., Pasupat, P., & Chang, M.-W. (2020). Retrieval
augmented language model pre-training. In *Proceedings of the 37th International
Conference on Machine Learning* (Vol. 119, pp. 3929–3938). PMLR.
https://proceedings.mlr.press/v119/guu20a.html

Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D.
(2018). Deep reinforcement learning that matters. *Proceedings of the AAAI
Conference on Artificial Intelligence*, *32*(1).
https://doi.org/10.1609/aaai.v32i1.11694

Hevner, A. R., March, S. T., Park, J., & Ram, S. (2004). Design science in
information systems research. *MIS Quarterly*, *28*(1), 75–105.
https://doi.org/10.2307/25148625

Hu, M., Chen, T., Chen, Q., Mu, Y., Shao, W., & Luo, P. (2025). HiAgent:
Hierarchical working memory management for solving long-horizon agent tasks with
large language model. In *Proceedings of the 63rd Annual Meeting of the
Association for Computational Linguistics (Volume 1: Long Papers)* (pp.
32779–32798). Association for Computational Linguistics.
https://doi.org/10.18653/v1/2025.acl-long.1575

Jeong, S., Baek, J., Cho, S., Hwang, S. J., & Park, J. C. (2024). Adaptive-RAG:
Learning to adapt retrieval-augmented large language models through question
complexity. In *Proceedings of the 2024 Conference of the North American Chapter
of the Association for Computational Linguistics: Human Language Technologies
(Volume 1: Long Papers)* (pp. 7036–7050). Association for Computational
Linguistics. https://doi.org/10.18653/v1/2024.naacl-long.389

Jiang, H., Wu, Q., Lin, C.-Y., Yang, Y., & Qiu, L. (2023). LLMLingua:
Compressing prompts for accelerated inference of large language models. In
*Proceedings of the 2023 Conference on Empirical Methods in Natural Language
Processing* (pp. 13358–13376). Association for Computational Linguistics.
https://doi.org/10.18653/v1/2023.emnlp-main.825

Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan,
K. (2024). SWE-bench: Can language models resolve real-world GitHub issues? In
*International Conference on Learning Representations* (pp. 54107–54157).
https://proceedings.iclr.cc/paper_files/paper/2024/hash/edac78c3e300629acfe6cbe9ca88fb84-Abstract-Conference.html

Johnson, J., Douze, M., & Jégou, H. (2021). Billion-scale similarity search with
GPUs. *IEEE Transactions on Big Data*, *7*(3), 535–547.
https://doi.org/10.1109/TBDATA.2019.2921572

Kang, J., Ji, M., Zhao, Z., & Bai, T. (2025). Memory OS of AI agent. In
*Proceedings of the 2025 Conference on Empirical Methods in Natural Language
Processing* (pp. 25972–25981). Association for Computational Linguistics.
https://doi.org/10.18653/v1/2025.emnlp-main.1318

Kapoor, S., Stroebl, B., Siegel, Z. S., Nadgir, N., & Narayanan, A. (2025). AI
agents that matter. *Transactions on Machine Learning Research*.
https://openreview.net/forum?id=Zy4uFzMviZ

Karpukhin, V., Oğuz, B., Min, S., Lewis, P., Wu, L., Edunov, S., Chen, D., &
Yih, W.-t. (2020). Dense passage retrieval for open-domain question answering.
In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language
Processing (EMNLP)* (pp. 6769–6781). Association for Computational Linguistics.
https://doi.org/10.18653/v1/2020.emnlp-main.550

Kwon, W., Li, Z., Zhuang, S., Sheng, Y., Zheng, L., Yu, C. H., Gonzalez, J. E.,
Zhang, H., & Stoica, I. (2023). Efficient memory management for large language
model serving with PagedAttention. In *Proceedings of the 29th Symposium on
Operating Systems Principles* (pp. 611–626). Association for Computing
Machinery. https://doi.org/10.1145/3600006.3613165

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N.,
Küttler, H., Lewis, M., Yih, W.-t., Rocktäschel, T., Riedel, S., & Kiela, D.
(2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. In
*Advances in Neural Information Processing Systems* (Vol. 33, pp. 9459–9474).
Curran Associates, Inc.
https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html

Li, Y., Huang, Y., Yang, B., Venkitesh, B., Locatelli, A., Ye, H., Cai, T.,
Lewis, P., & Chen, D. (2024). SnapKV: LLM knows what you are looking for before
generation. In *Advances in Neural Information Processing Systems* (Vol. 37, pp.
22947–22970). Curran Associates, Inc. https://doi.org/10.52202/079017-0722

Lindenbauer, T., Slinko, I., Felder, L., Bogomolov, E., & Zharov, Y. (2025).
*The complexity trap: Simple observation masking is as efficient as LLM
summarization for agent context management* (arXiv:2508.21433). arXiv.
https://doi.org/10.48550/arXiv.2508.21433

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., &
Liang, P. (2024). Lost in the middle: How language models use long contexts.
*Transactions of the Association for Computational Linguistics*, *12*, 157–173.
https://doi.org/10.1162/tacl_a_00638

Maharana, A., Lee, D.-H., Tulyakov, S., Bansal, M., Barbieri, F., & Fang, Y.
(2024). Evaluating very long-term conversational memory of LLM agents. In
*Proceedings of the 62nd Annual Meeting of the Association for Computational
Linguistics (Volume 1: Long Papers)* (pp. 13851–13870). Association for
Computational Linguistics. https://doi.org/10.18653/v1/2024.acl-long.747

Melis, G., Dyer, C., & Blunsom, P. (2018). On the state of the art of evaluation
in neural language models. In *International Conference on Learning
Representations*. https://openreview.net/forum?id=ByJHuTgA-

Mialon, G., Dessì, R., Lomeli, M., Nalmpantis, C., Pasunuru, R., Raileanu, R.,
Rozière, B., Schick, T., Dwivedi-Yu, J., Celikyilmaz, A., Grave, E., LeCun, Y.,
& Scialom, T. (2023). Augmented language models: A survey. *Transactions on
Machine Learning Research*. https://openreview.net/forum?id=jh7wH2AzKK

Musgrave, K., Belongie, S., & Lim, S.-N. (2020). A metric learning reality
check. In A. Vedaldi, H. Bischof, T. Brox, & J.-M. Frahm (Eds.), *Computer
vision – ECCV 2020* (Lecture Notes in Computer Science, Vol. 12370, pp.
681–699). Springer. https://doi.org/10.1007/978-3-030-58595-2_41

Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The
preregistration revolution. *Proceedings of the National Academy of Sciences*,
*115*(11), 2600–2606. https://doi.org/10.1073/pnas.1708274114

Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P.,
Zhang, C., Agarwal, S., Slama, K., Ray, A., Schulman, J., Hilton, J., Kelton,
F., Miller, L., Simens, M., Askell, A., Welinder, P., Christiano, P. F., Leike,
J., & Lowe, R. (2022). Training language models to follow instructions with
human feedback. In *Advances in Neural Information Processing Systems* (Vol. 35,
pp. 27730–27744). Curran Associates, Inc. https://doi.org/10.52202/068431-2011

Packer, C., Wooders, S., Lin, K., Fang, V., Patil, S. G., Stoica, I., &
Gonzalez, J. E. (2023). *MemGPT: Towards LLMs as operating systems*
(arXiv:2310.08560). arXiv. https://doi.org/10.48550/arXiv.2310.08560

Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein,
M. S. (2023). Generative agents: Interactive simulacra of human behavior. In
*Proceedings of the 36th Annual ACM Symposium on User Interface Software and
Technology* (pp. 1–22). Association for Computing Machinery.
https://doi.org/10.1145/3586183.3606763

Peffers, K., Tuunanen, T., Rothenberger, M. A., & Chatterjee, S. (2007). A
design science research methodology for information systems research. *Journal
of Management Information Systems*, *24*(3), 45–77.
https://doi.org/10.2753/MIS0742-1222240302

Press, O., Smith, N. A., & Lewis, M. (2022). Train short, test long: Attention
with linear biases enables input length extrapolation. In *International
Conference on Learning Representations*.
https://openreview.net/forum?id=R8sQPpGCv0

Qin, Y., Liang, S., Ye, Y., Zhu, K., Yan, L., Lu, Y., Lin, Y., Cong, X., Tang,
X., Qian, B., Zhao, S., Hong, L., Tian, R., Xie, R., Zhou, J., Gerstein, M., Li,
D., Liu, Z., & Sun, M. (2024). ToolLLM: Facilitating large language models to
master 16000+ real-world APIs. In *International Conference on Learning
Representations* (pp. 9695–9717).
https://proceedings.iclr.cc/paper_files/paper/2024/hash/28e50ee5b72e90b50e7196fde8ea260e-Abstract-Conference.html

Rasmussen, P., Paliychuk, P., Beauvais, T., Ryan, J., & Chalef, D. (2025). *Zep:
A temporal knowledge graph architecture for agent memory* (arXiv:2501.13956).
arXiv. https://doi.org/10.48550/arXiv.2501.13956

Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using
Siamese BERT-networks. In *Proceedings of the 2019 Conference on Empirical
Methods in Natural Language Processing and the 9th International Joint
Conference on Natural Language Processing (EMNLP-IJCNLP)* (pp. 3982–3992).
Association for Computational Linguistics. https://doi.org/10.18653/v1/D19-1410

Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework:
BM25 and beyond. *Foundations and Trends in Information Retrieval*, *3*(4),
333–389. https://doi.org/10.1561/1500000019

Sarthi, P., Abdullah, S., Tuli, A., Khanna, S., Goldie, A., & Manning, C. D.
(2024). RAPTOR: Recursive abstractive processing for tree-organized retrieval.
In *International Conference on Learning Representations* (pp. 32628–32649).
https://proceedings.iclr.cc/paper_files/paper/2024/hash/8a2acd174940dbca361a6398a4f9df91-Abstract-Conference.html

Schick, T., Dwivedi-Yu, J., Dessì, R., Raileanu, R., Lomeli, M., Hambro, E.,
Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). Toolformer: Language models
can teach themselves to use tools. In *Advances in Neural Information Processing
Systems* (Vol. 36, pp. 68539–68551). Curran Associates, Inc.
https://doi.org/10.52202/075280-2997

Shinn, N., Cassano, F., Gopinath, A., Narasimhan, K., & Yao, S. (2023).
Reflexion: Language agents with verbal reinforcement learning. In *Advances in
Neural Information Processing Systems* (Vol. 36, pp. 8634–8652). Curran
Associates, Inc. https://doi.org/10.52202/075280-0377

Sumers, T. R., Yao, S., Narasimhan, K., & Griffiths, T. L. (2024). Cognitive
architectures for language agents. *Transactions on Machine Learning Research*.
https://openreview.net/forum?id=1i6ZCvflQJ

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement learning: An introduction*
(2nd ed.). MIT Press.

Tulving, E. (1972). Episodic and semantic memory. In E. Tulving & W. Donaldson
(Eds.), *Organization of memory* (pp. 381–403). Academic Press.

Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N.,
Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. In *Advances in
Neural Information Processing Systems* (Vol. 30). Curran Associates, Inc.
https://proceedings.neurips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html

Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., &
Anandkumar, A. (2024). Voyager: An open-ended embodied agent with large language
models. *Transactions on Machine Learning Research*.
https://openreview.net/forum?id=ehfRiF0R3a

Wang, L., Ma, C., Feng, X., Zhang, Z., Yang, H., Zhang, J., Chen, Z., Tang, J.,
Chen, X., Lin, Y., Zhao, W. X., Wei, Z., & Wen, J.-R. (2024). A survey on large
language model based autonomous agents. *Frontiers of Computer Science*,
*18*(6), Article 186345. https://doi.org/10.1007/s11704-024-40231-1

Wang, Z. Z., Mao, J., Fried, D., & Neubig, G. (2025). Agent workflow memory. In
*Proceedings of the 42nd International Conference on Machine Learning* (Vol.
267, pp. 63897–63911). PMLR. https://proceedings.mlr.press/v267/wang25bx.html

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le,
Q. V., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large
language models. In *Advances in Neural Information Processing Systems* (Vol.
35, pp. 24824–24837). Curran Associates, Inc.
https://doi.org/10.52202/068431-1800

Wellek, S. (2010). *Testing statistical hypotheses of equivalence and
noninferiority* (2nd ed.). Chapman & Hall/CRC.
https://doi.org/10.1201/EBK1439808184

Williams, R. J. (1992). Simple statistical gradient-following algorithms for
connectionist reinforcement learning. *Machine Learning*, *8*(3–4), 229–256.
https://doi.org/10.1007/BF00992696

Wu, D., Wang, H., Yu, W., Zhang, Y., Chang, K.-W., & Yu, D. (2025). LongMemEval:
Benchmarking chat assistants on long-term interactive memory. In *International
Conference on Learning Representations* (pp. 86809–86836).
https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html

Wu, Q., Bansal, G., Zhang, J., Wu, Y., Li, B., Zhu, E., Jiang, L., Zhang, X.,
Zhang, S., Liu, J., Awadallah, A. H., White, R. W., Burger, D., & Wang, C.
(2023). *AutoGen: Enabling next-gen LLM applications via multi-agent
conversation* (arXiv:2308.08155). arXiv.
https://doi.org/10.48550/arXiv.2308.08155

Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024). Efficient streaming
language models with attention sinks. In *International Conference on Learning
Representations* (pp. 21875–21895).
https://proceedings.iclr.cc/paper_files/paper/2024/hash/5e5fd18f863cbe6d8ae392a93fd271c9-Abstract-Conference.html

Xu, W., Liang, Z., Mei, K., Gao, H., Tan, J., & Zhang, Y. (2025). *A-MEM:
Agentic memory for LLM agents* (arXiv:2502.12110). arXiv.
https://doi.org/10.48550/arXiv.2502.12110

Yang, A., Li, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Gao, C.,
Huang, C., Lv, C., Zheng, C., Liu, D., Zhou, F., Huang, F., Hu, F., Ge, H., Wei,
H., Lin, H., Tang, J., … Qiu, Z. (2025). *Qwen3 technical report*
(arXiv:2505.09388). arXiv. https://doi.org/10.48550/arXiv.2505.09388

Yang, J., Jimenez, C. E., Wettig, A., Lieret, K., Yao, S., Narasimhan, K., &
Press, O. (2024). SWE-agent: Agent-computer interfaces enable automated software
engineering. In *Advances in Neural Information Processing Systems* (Vol. 37,
pp. 50528–50652). Curran Associates, Inc. https://doi.org/10.52202/079017-1601

Yao, S., Shinn, N., Razavi, P., & Narasimhan, K. (2024). *τ-bench: A benchmark
for tool-agent-user interaction in real-world domains* (arXiv:2406.12045).
arXiv. https://doi.org/10.48550/arXiv.2406.12045

Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., & Narasimhan,
K. (2023). Tree of thoughts: Deliberate problem solving with large language
models. In *Advances in Neural Information Processing Systems* (Vol. 36, pp.
11809–11822). Curran Associates, Inc. https://doi.org/10.52202/075280-0517

Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y.
(2023). ReAct: Synergizing reasoning and acting in language models. In
*International Conference on Learning Representations*.
https://openreview.net/forum?id=WE_vluYUL-X

Yu, Y., Li, H., Chen, Z., Jiang, Y., Li, Y., Zhang, D., Liu, R., Suchow, J. W.,
& Khashanah, K. (2024). FinMem: A performance-enhanced LLM trading agent with
layered memory and character design. *Proceedings of the AAAI Symposium Series*,
*3*(1), 595–597. https://doi.org/10.1609/aaaiss.v3i1.31290

Zhang, Q., Wornow, M., & Olukotun, K. (2025). Agentic plan caching: Test-time
memory for fast and cost-efficient LLM agents. In *Advances in Neural
Information Processing Systems* (Vol. 38). Curran Associates, Inc.
https://doi.org/10.52202/085713-3451

Zhang, Z., Bo, X., Ma, C., Li, R., Chen, X., Dai, Q., Zhu, J., Dong, Z., & Wen,
J.-R. (2024). *A survey on the memory mechanism of large language model based
agents* (arXiv:2404.13501). arXiv. https://doi.org/10.48550/arXiv.2404.13501

Zhang, Z., Sheng, Y., Zhou, T., Chen, T., Zheng, L., Cai, R., Song, Z., Tian,
Y., Ré, C., Barrett, C., Wang, Z., & Chen, B. (2023). H2O: Heavy-hitter oracle
for efficient generative inference of large language models. In *Advances in
Neural Information Processing Systems* (Vol. 36, pp. 34661–34710). Curran
Associates, Inc. https://doi.org/10.52202/075280-1506

Zhao, A., Huang, D., Xu, Q., Lin, M., Liu, Y.-J., & Huang, G. (2024). ExpeL: LLM
agents are experiential learners. *Proceedings of the AAAI Conference on
Artificial Intelligence*, *38*(17), 19632–19642.
https://doi.org/10.1609/aaai.v38i17.29936

Zhong, W., Guo, L., Gao, Q., Ye, H., & Wang, Y. (2024). MemoryBank: Enhancing
large language models with long-term memory. *Proceedings of the AAAI Conference
on Artificial Intelligence*, *38*(17), 19724–19731.
https://doi.org/10.1609/aaai.v38i17.29946

Zhou, S., Xu, F. F., Zhu, H., Zhou, X., Lo, R., Sridhar, A., Cheng, X., Ou, T.,
Bisk, Y., Fried, D., Alon, U., & Neubig, G. (2024). WebArena: A realistic web
environment for building autonomous agents. In *International Conference on
Learning Representations* (pp. 15585–15606).
https://proceedings.iclr.cc/paper_files/paper/2024/hash/4410c0711e9154a7a2d26f9b3816d1ef-Abstract-Conference.html

---

# APPENDIX A: SUPPLEMENTARY RESULTS

This appendix reports results that are superseded by the registered evidence of Chapter Four or that rest on the legacy comparators found unfaithful by the audit of Section 4.3. They are retained so that every number reported during the study can be traced, and Section 4.11 summarises them.

## A.1 First Registered Run

### A.1.1 Pilot Validation

A validation pilot ran two tasks across four architectures and both steering arms on Llama 3.2 3B, served locally through Ollama with a 65,536-token window, with horizon enforcement on. All 16 episodes completed after resumption, and every one ran the full 40-step horizon, which no earlier live artefact had achieved. Table A.1 gives the mean tokens per episode.

**Table A.1.** Pilot validation, mean tokens per episode by steering arm.
Pilot data are used for validation only and form no part of the confirmatory analysis.

| Architecture | Steering on | Steering off |
|---|---|---|
| BA-HAM | 59,663 | 60,577 |
| APC | 165,611 | 246,157 |
| Budgeted Retrieval | 269,346 | 302,754 |
| HiAgent | 287,601 | 322,168 |

With two instances the pilot is descriptive only. It showed a 2.8- to 5.3-fold cost separation at the full horizon, in the same direction in both steering arms, together with a quality measure near its floor, since one of 16 episodes passed every check. It also exposed four agent-loop defects that would have invalidated a confirmatory run: silent prompt truncation, an early-finish path open to one architecture, a checklist miscount (Section A.3.2), and insufficient retry budgets. Each was fixed, covered by a regression test and logged as a deviation before any confirmatory data existed.

### A.1.2 Confirmatory Stage

The first registered live run preceded the audit of Section 4.3 and the second run, and used the legacy comparators and the earlier agent loop.

The confirmatory design crossed 4 architectures, 18 tasks, 3 seeds and 2 steering arms, giving 432 episodes, bound to a frozen protocol card. BA-HAM ran in its original configuration with the BA-HAM-only goal-rule pin and finish gate of Section 4.13.5 disabled, but other BA-HAM-only aids remained active: a rolling context window, tool-output compaction and finish nudges, undocumented at the time and found by the audit (Table 4.8).

The run took place between 9 and 15 October 2026 on Llama 3.2 3B, served locally through Ollama with a 65,536-token context window, and completed all 432 episodes; every error row was retried under the registered resume rule, and no instance was excluded. The steering-on arm used two of its three counted resumes, and the steering-off arm three (five under a strict reading of two host-sleep resumes); most interruptions were caused by broker-session drops in the MetaTrader 5 bridge. These and the remaining operating events are logged in the registration document as deviations 11 to 14, and a commit made during the run as deviation 15, with a full resume ledger. None altered the analysed data set. Table A.2 gives the per-architecture means and Table A.3 the registered contrasts.

**Table A.2.** Confirmatory run, per-architecture means with 95 per cent paired cluster-bootstrap intervals (54 instances, 2,000 replicates). Source: Appendix B, item B6.

| Architecture | Success, steering on | Success, steering off | Tokens, steering on | Tokens, steering off |
|---|---|---|---|---|
| BA-HAM | 0.019 [0.000, 0.056] | 0.056 [0.000, 0.130] | 60,079 [59,139, 61,367] | 60,765 [59,842, 62,006] |
| Budgeted Retrieval | 0.222 [0.111, 0.333] | 0.093 [0.019, 0.167] | 275,253 [265,050, 287,839] | 329,899 [316,729, 344,539] |
| HiAgent | 0.093 [0.019, 0.185] | 0.130 [0.056, 0.222] | 293,234 [279,972, 310,599] | 331,057 [317,611, 346,412] |
| APC | 0.167 [0.074, 0.278] | 0.074 [0.019, 0.148] | 180,481 [168,982, 195,773] | 226,115 [212,058, 241,955] |

Delayed recall was between 0.981 and 1.000 for every architecture, but because the agent loop appended the observed balance and currency to every final answer before scoring (Section 4.3), it measures the agent loop in this run, not memory.

**Table A.3.** Confirmatory contrasts, BA-HAM minus baseline, with Bonferroni-adjusted 99.17 per cent intervals. H1 holds when the token interval lies wholly below zero; H2 holds when the lower bound of the success interval exceeds −0.10. Source as Table A.2.

| Arm | Baseline | Δ tokens | Δ success | H1 | H2 |
|---|---|---|---|---|---|
| Steering on | Budgeted Retrieval | −215,174 [−232,445, −203,602] | −0.204 [−0.370, −0.056] | Holds | Fails |
| Steering on | HiAgent | −233,155 [−256,588, −217,148] | −0.074 [−0.204, 0.037] | Holds | Fails |
| Steering on | APC | −120,402 [−142,544, −106,729] | −0.148 [−0.296, −0.019] | Holds | Fails |
| Steering off | Budgeted Retrieval | −269,135 [−287,780, −253,073] | −0.037 [−0.179, 0.105] | Holds | Fails |
| Steering off | HiAgent | −270,292 [−290,005, −253,400] | −0.074 [−0.204, 0.037] | Holds | Fails |
| Steering off | APC | −165,350 [−190,049, −148,033] | −0.019 [−0.148, 0.111] | Holds | Fails |

H1 held against every baseline in both arms, with BA-HAM using about 60,000 tokens per episode against 180,000 to 331,000. H2 failed against every baseline in both arms: with steering on, BA-HAM was significantly less successful than Budgeted Retrieval and APC, and with steering off no difference was significant but every interval extended below −0.10. Under the registered rule, the headline claim was therefore supported for no baseline. H3 held: no contrast changed sign between the arms with both intervals excluding zero, although steering narrowed BA-HAM's token advantage (by 37,137 to 53,961 tokens) and widened its deficit against Budgeted Retrieval (−0.167, interval −0.315 to −0.019).

The following reading is exploratory and was not registered. With success near its floor, the mean per-episode share of checks passed is less coarse: BA-HAM passed 0.52 with steering on, against 0.59 to 0.65 for the comparators, and with steering off all four fell within 0.45 to 0.49. One plausible account is that the steering prompts can recover required values only from what is in context, and the comparators carried three to five times more of it.

As registered, the run supported the cost hypothesis but not quality parity, on a model too small to measure the quality cost of budgeted control. The audit of Section 4.3 then showed that its comparators did not implement their papers and that its cost separation came from a context policy given to BA-HAM alone, so the later runs of Section 4.2 replaced it as the principal test.

## A.2 Three-Way Store Comparison

Table A.4 compares BA-HAM with the legacy HiAgent and APC on the same 180 instances, seeds and regimes as Table 4.10, run separately by the regeneration script (Appendix B, item B13), so that they can be evaluated without live-model noise.

**Table A.4.** Ten-seed store matrix (180 instances × 3 regimes, labelled evidence, cued request): BA-HAM hybrid against the legacy HiAgent and APC. Means over 540 rows. Source: Appendix B, item B13.

| Architecture | ASR | DR(*d*) | Avg. tokens |
|---|---|---|---|
| BA-HAM hybrid | 0.9630 | 0.9806 | 149.87 |
| HiAgent (legacy) | 0.9815 | 0.9852 | 1,032.99 |
| APC (legacy) | 0.0370 | 0.0370 | 53.82 |

On the store, the legacy HiAgent is slightly more successful than BA-HAM (0.9815 against 0.9630) at about seven times its tokens, which is consistent with carrying chunked subgoal context forward. BA-HAM's position is the same trade-off as in Table 4.10, a small loss of success for a large token saving. APC is inexpensive and scores 0.0370 on both measures, which is the predicted signature of a plan cache on a factual delayed-recall family, since a procedural store does not index instance-specific evidence, as argued in Section 2.8. This store APC is also the legacy implementation, which the audit of Section 4.3 found unfaithful.

The table uses the labelled observation format and the legacy comparators, so the qualifications of Sections 4.3 and 4.7 apply in full.

## A.3 Earlier Live Checks

The three live results in this section predate all four registered runs. They used the legacy comparators and the earlier agent loop, so the qualifications of Section 4.3 apply to all of them. They are reported because they show the controller seam operating in a real tool loop and because the token decomposition first located BA-HAM's saving in the per-step size of its prompt.

### A.3.1 Live Protocol Check

Table A.5 reports a single multi-phase demonstration task (account baseline, market analysis and report, with a 50-step cap), run as one matched pass of four architectures on the live MetaTrader 5 loop.

**Table A.5.** Live protocol check. Rows are ordered by token count on a single pass; this ordering is *not* a quality ranking, because every architecture scores
1.00 on both quality measures.

| Architecture | Success | Delayed recall | Tokens | Steps | Tokens/step |
|---|---|---|---|---|---|
| BA-HAM | 1.00 | 1.00 | 10,430 | 7 | 1,490 |
| Budgeted Retrieval | 1.00 | 1.00 | 20,504 | 8 | 2,563 |
| HiAgent | 1.00 | 1.00 | 27,763 | 10 | 2,776 |
| APC | 1.00 | 1.00 | 27,862 | 10 | 2,786 |

Quality is saturated, which rules out the use to which such a table is usually put. The scores of 1.00 are a property of this task and these checks and do not constitute a result, so the table cannot support any claim of higher task accuracy for any architecture.

Total tokens also conflate two factors. BA-HAM finished in seven steps, against eight and ten for the comparators, so part of its lower total reflects fewer billed calls. Tokens per step on the same pass are 1,490, 2,563, 2,776 and 2,786, however, so the saving is not attributable *only* to early finishing. These remain single-run observations with no repeat and no interval.

The reductions reported here are descriptive: with a single pass there is no basis for an inferential statement, and none is made. The task is also short. An analysis loop of seven to ten steps does not instantiate the long-horizon setting that motivates the thesis, and it provides no measure of trading profit.

Interpreted cautiously, the pass suggests three hypotheses for testing in a seeded matrix, not conclusions: Budgeted Retrieval is the strongest simple alternative because it caps context without maintaining a hierarchy; HiAgent shows that subgoal structure can be expensive when chunk context is carried forward; and APC shows that a procedural store placed in a factual reporting task does not by itself produce a smaller prompt.

### A.3.2 Experiment T1–T18

Table A.6 reports the eighteen-task suite. The four architectures share seed 0, the balanced regime, a clean condition, temperature 0 and a single large hosted model. Token counts use the punctuation-aware approximation recorded in each manifest, because the provider did not return usage data.

**Table A.6.** Experiment T1–T18, single seed. Success and delayed recall are
means across the eighteen tasks; tokens, steps and checks are sums.

| Architecture | Passed | ASR | DR(*d*) | Tokens | Steps | Tokens/step |
|---|---|---|---|---|---|---|
| BA-HAM | 18/18 | 1.0000 | 1.0000 | 120,442 | 72 | 1,672.81 |
| Budgeted Retrieval | 16/18 | 0.8889 | 1.0000 | 158,519 | 70 | 2,264.56 |
| HiAgent | 16/18 | 0.8889 | 1.0000 | 160,140 | 70 | 2,287.71 |
| APC | 14/18 | 0.7778 | 0.9444 | 135,601 | 66 | 2,054.56 |

Checks passed are 82 of 82 for BA-HAM, 78 of 82 for Budgeted Retrieval and for HiAgent, and 73 of 82 for APC. BA-HAM is the only architecture to pass every task, and it uses 24.0 per cent fewer tokens than Budgeted Retrieval and 24.8 per cent fewer than HiAgent. Because BA-HAM took *more* steps across the suite, the gap is attributable to per-step size: 1,672.81 tokens per step against 2,264.56 and 2,287.71. APC's row includes one infrastructure failure (an HTTP 503 with zero steps), which depresses its suite-level delayed recall to 0.9444 and removes that task from its token sum.

Three qualifications apply, of which the second materially reduces the apparent margin. First, the run is a point estimate based on one seed, no repeats and an approximate tokeniser, and it does not replace the ten-seed matrix.

Second, three of the misses, one per baseline, are attributable to an agent-loop defect unrelated to memory. The pre-registered pilot subsequently revealed that the shared phase checklist required only one indicator call when a goal names two instruments in a single clause. After the first instrument, the steering heuristics rewrote the second call or converted it into a finish, so *every* architecture stopped at 3 of 6 checks on that task, and the three baselines' rows on that task match this signature exactly. Because this run retained no step traces, the cause cannot be confirmed for it specifically; the defect has nevertheless been fixed, covered by a regression test and logged as a deviation. Excluding that task, BA-HAM passes 17 of 17, Budgeted Retrieval and HiAgent 16 of 17, and APC 14 of 17, which reduces the margin over the strongest baselines from two tasks to one.

Third, the designed horizon was not reached. Every completed task finished in three to five steps against ceilings of 40 and 50 steps, so this table does not measure retention across the designed delay; it is a transfer check across eighteen tasks, and its result does not extend to long horizons.

A further fairness asymmetry in this and the other completed live artefacts is disclosed in Section 4.13.5, and Section 4.3 reports why the comparators in this table do not represent their papers.

### A.3.3 Decomposition of the Live Token Saving

Because a shorter loop bills fewer calls, total tokens confound memory
behaviour with step count. Table A.7 therefore splits each comparator's excess
tokens over BA-HAM on matched tasks into a step-count effect and a per-step
size effect, using the exact midpoint decomposition

> *T_O* − *T_R* = (*S_O* − *S_R*) · (*p_O* + *p_R*)/2 + (*p_O* − *p_R*) · (*S_O* + *S_R*)/2

where *S* denotes steps and *p* tokens per step.

**Table A.7.** Midpoint decomposition of the T1–T18 token gap (comparator minus
BA-HAM) on matched tasks. Shares are fractions of the gap.

| Comparator | Matched | Steps (BA-HAM/cmp) | Tokens/step (BA-HAM/cmp) | Token gap | Step effect | Size effect |
|---|---|---|---|---|---|---|
| Budgeted Retrieval | 18 | 72/70 | 1,673/2,265 | 38,077 | −10.3% | 110.3% |
| HiAgent | 18 | 72/70 | 1,673/2,288 | 39,698 | −10.0% | 110.0% |
| APC | 17 | 68/66 | 1,674/2,055 | 21,773 | −17.1% | 117.1% |

The decomposition excludes early finishing as the source of the saving. BA-HAM took *more* steps than every comparator, so the step effect works against it, at −10 to −17 per cent of the gap. The per-step size effect accounts for 110 to 117 per cent of the saving, and at equal length, measured on the shared-horizon prefix, the comparators still spend 19 to 27 per cent more. The data therefore exclude an explanation of the result in terms of BA-HAM stopping sooner.

Whether the omitted context was unneeded is, by design, a question the decomposition cannot settle. The mechanism of the saving is omission, not better selection. The same artefact shows that BA-HAM issues a non-empty retrieval on only 0.49 of steps, against 0.74 for Budgeted Retrieval and 0.80 for HiAgent, and its useful-memory ratio is 0.039. BA-HAM saves principally by *omitting* context, through empty or index-only packs, and not by packing better-chosen items. This finding qualifies the result: the decomposition rules out early finishing, but it does not demonstrate that the omitted context was unneeded. The audit of Section 4.3 identifies the cause of the per-step difference. The agent loop gave BA-HAM alone a rolling window over the transcript and compacted its tool output, while every comparator replayed the full transcript. The size effect is therefore a property of that context policy, and it cannot be credited to BA-HAM's memory selection.

---

# APPENDIX B: ARTEFACT INDEX

Every number reported in this thesis can be traced to one of the artefacts below, which are held in the project's Git repository; paths are relative to its root, and the repository is available from the author on request. Table B.1 lists them, giving for each registration document the commit at which the registration was made.

**Table B.1.** Registrations, reports and scripts cited in the text.

| Item | Artefact | Location |
|---|---|---|
| B1 | Registration, first run (T1–T18) | `docs/PREREGISTRATION_T1_T18.md` |
| B2 | Registration, second run (commit 436603e) | `docs/PREREGISTRATION_T1_T18_V2.md` |
| B3 | Registration, third run (commit d704e27) | `docs/PREREGISTRATION_T1_T18_V3_FIDELITY.md` |
| B4 | Registration, fourth run (commit a21c7eb) | `docs/PREREGISTRATION_T1_T18_V4_SECOND_MODEL.md` |
| B5 | Registration, label-free configuration (branch fix/label-free-memory, commits 7977f5f to cca63b4) | `docs/PREREG_LABEL_FREE_FIX.md` |
| B6 | Analysis report, first run | `outputs/prereg_t1_t18/confirmatory/analysis/report.md` |
| B7 | Analysis reports, second run (confirmatory and secondary) | `outputs/prereg_t1_t18_v2/confirmatory/analysis/`; `docs/results/T1_T18_V2_report.md` |
| B8 | Analysis reports, third run (window-only and fidelity stages) | `docs/results/T1_T18_V3_window_report.md`; `docs/results/T1_T18_V3_fidelity_report.md` |
| B9 | Analysis reports, fourth run | `docs/results/T1_T18_V4_report.md`; `docs/results/T1_T18_V4_window_report.md` |
| B10 | Fidelity audit of the live comparison | `docs/ARCHITECTURE_FIDELITY_AUDIT_2026-10-15.md` |
| B11 | Specification of the paper-faithful baselines | `docs/BASELINES_PAPER_FAITHFUL_SPEC.md` |
| B12 | BA-HAM development log | `docs/BAHAM_DEVELOPMENT_LOG.md` |
| B13 | Regenerated store claims (Appendix A.2, Sections 3.5.2 and 4.10) | `scripts/regenerate_store_claims.py`; `docs/results/store_claims.md` |
| B14 | Run-to-run variability of BA-HAM (exploratory) | `scripts/baham_run_to_run.py`; `docs/results/baham_run_to_run.md` |
| B15 | Tool-layer perturbation suite | `src/baham/perturbations.py` |
| B16 | Sources of Figures 2.1, 3.1, 3.2, 4.1 and 4.2 | `thesis/figures/` |
| B17 | Store matrix by budget regime (exploratory) | `scripts/store_per_regime.py`; `docs/results/store_per_regime.md` |
| B18 | Registered contrasts under task-level resampling (exploratory) | `scripts/task_clustered_intervals.py`; `docs/results/task_clustered_intervals.md` |
