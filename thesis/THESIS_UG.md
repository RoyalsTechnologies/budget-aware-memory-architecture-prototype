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

Tool-using language-model agents must carry task-critical facts across many steps without replaying every observation. Flat transcripts are costly and summaries lose exact values, yet the token budget is rarely treated as an explicit control signal. This study designs and evaluates BA-HAM, a budget-aware hierarchical memory, and tests whether it uses substantially fewer tokens than established memories while keeping agent success. BA-HAM bounds the agent's context to the task, the latest tool result and a memory pack, and carries task-critical facts in a budgeted fact index within a five-tier store. Pre-registered live runs on forex reporting tasks compared it with Budgeted Retrieval, HiAgent and APC under an identical agent loop on two models (Llama-3.3-70B, Qwen3-235B), with the baselines implemented to their papers after an audit found earlier versions unfaithful. A deterministic store protocol (180 instances, 10 seeds) tests the selection mechanism.

In every comparison and on both models, BA-HAM used fewer tokens than every baseline: 36 to 40 per cent fewer than HiAgent, 81 to 85 per cent fewer than APC and 5 per cent fewer than Budgeted Retrieval. It recalled earlier facts in every episode, more often than Budgeted Retrieval and APC. Its success was comparable to theirs, but non-inferiority within 0.10 held in only four of six confirmatory tests and none of three secondary ones. Without its memory, the same windowed agent failed almost every task on both models. Substituting simplified reimplementations for the paper-faithful baselines changed BA-HAM's measured saving against every baseline, in both directions. On the store, the original advantage depended on labels the benchmark supplied, and a registered label-free repair matched Budgeted Retrieval's success with a smaller final pack. Overall, budget-aware memory reliably saves tokens with perfect recall at comparable success, and the fidelity of baseline implementations changes such conclusions.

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
| ASR | Agent Success Rate |
| BA-HAM | Budget-Aware Hierarchical Agent Memory |
| BA-HAM-LF | Label-free BA-HAM configuration |
| BM25 | Best Matching 25 (a lexical ranking function) |
| BR | Budgeted Retrieval |
| BR-atomic | Budgeted Retrieval over atomic segments |
| CNS | Cost-Normalised Success |
| D1, D2 | Registered fidelity hypotheses (Section 4.5) |
| DR(d) | Delayed Recall at memory distance *d* |
| H1, H2, H3 | Registered cost, success and steering hypotheses |
| LLM | Large Language Model |
| P1, P2 | Registered label-free tests (Section 4.8.2) |
| RAG | Retrieval-Augmented Generation |
| RQ | Research question |
| RR | Robustness Retention |
| RSI | Relative Strength Index |
| T1–T18 | The eighteen live forex tasks |
| TR | Token Reduction |
| W1, W2 | Registered window-only hypotheses (Section 4.2.5) |
---

# CHAPTER ONE

# INTRODUCTION

## 1.1 Background and Motivation

An autonomous agent built on a large language model operates as a closed loop: it observes, retrieves relevant prior experience, plans, calls a tool, and incorporates the result before acting again (Yao, Zhao, et al., 2023). When such a loop is short, memory scarcely becomes an issue, because the entire interaction fits within the model's context window. The situation changes when the horizon lengthens from a single question to dozens or hundreds of dependent steps, as it does in repository-scale software maintenance (Jimenez et al., 2024; J. Yang et al., 2024), multi-document synthesis, web navigation (Zhou et al., 2024) and continuous monitoring workflows. At that scale, the information an agent chooses to carry forward becomes the binding constraint on both the quality and the cost of its behaviour.

Three well-documented properties of transformer-based models make naive retention untenable. First, the computational cost of the self-attention mechanism that underpins these models grows quadratically with sequence length (Vaswani et al., 2017), so replaying the entire interaction history at every step makes each successive step more expensive as the episode proceeds. Efficiency-oriented responses such as sparse attention (Beltagy et al., 2020), kernel-level optimisation (Dao et al., 2022), attention-sink streaming (Xiao et al., 2024) and paged key-value management (Kwon et al., 2023) reduce the constant factors and the memory footprint, but they do not determine *which* information deserves a place in the prompt. Second, even where a long context is affordable, models underuse information positioned in the middle of that context, a degradation commonly described as the lost-in-the-middle effect (Liu et al., 2024); appending more history therefore does not reliably equate to remembering more. Third, provider cost and latency scale with the number of tokens actually submitted, so that context occupancy is a direct operational expense as well as an architectural concern.

The established alternatives each relieve one of these pressures while introducing another. Retrieval-augmented generation bounds the prompt by fetching a small number of relevant passages on demand (Lewis et al., 2020), and a substantial literature refines what to fetch and when (Asai et al., 2024; Borgeaud et al., 2022; Gao et al., 2024; Guu et al., 2020; Jeong et al., 2024; Karpukhin et al., 2020). Retrieval, however, is typically organised around semantic similarity to a query and is comparatively weak on recency, on provenance and on the explicit accounting of how much context a decision is permitted to consume. Summarisation and prompt compression reduce cost directly (Jiang et al., 2023), but compression is lossy in precisely the dimension that long-horizon tasks test: a summary that preserves the gist of an account balance while omitting its digits is of no use to a later step that must restate the figure. Hierarchical and operating-system-inspired memories introduce structure and paging between tiers (Hu et al., 2025; Packer et al., 2023), procedural approaches cache and adapt successful plans to reduce planning overhead (Z. Z. Wang et al., 2024; Q. Zhang et al., 2025), and richer constructions build graphs over memory or allow notes to evolve (Edge et al., 2024; Gutiérrez et al., 2024; Sarthi et al., 2024; Xu et al., 2025). A recurring feature of this body of work is that the *budget* remains implicit: structure and policy are specified, but the token allowance within which a policy must operate is rarely treated as a first-class control signal with measurable consequences.

The present study is motivated by this observation. If context is a scarce and explicitly priced resource, the decisions about what an agent retrieves, compacts and archives are naturally expressed as a resource-management problem instead of as a retrieval heuristic, and this thesis adopts that framing.

## 1.2 Statement of Problem

Long-horizon agent memory is subject to a tension, which no single existing mechanism resolves, among three competing requirements that any architecture must balance:

1. *Representational fidelity*: exact, instance-specific facts, such as a
   numeric balance or an indicator value, must survive many intervening steps
   and be available verbatim when a later step requires them;
2. *Resource efficiency*: tokens, latency and monetary cost must remain
   bounded as the horizon grows; and
3. *Robustness*: stale, noisy, conflicting and adversarially injected items
   must be gated rather than retrieved, since untrusted content entering the
   prompt is an established attack surface (Greshake et al., 2023).

Flat transcripts favour fidelity at the expense of efficiency. Summaries and plan caches favour efficiency at the expense of fidelity; a plan cache, moreover, does not represent facts, since it indexes procedures, whereas delayed-recall tasks interrogate instance-specific evidence. Vector retrieval and operating-system-style memory attempt to balance fidelity and robustness, but in doing so they expend additional reasoning on bookkeeping.

The specific gap addressed here therefore lies neither in hierarchical memory nor in retrieval, both of which already exist, but in the absence of an explicit *control* formulation. Stated precisely, the problem is to determine a policy that, given a query, a memory store organised into tiers and a token budget, selects what to retrieve and what maintenance to perform so as to minimise expected token consumption subject to a floor on delayed recall. This formulation raises three questions that the literature has not addressed jointly: whether such a budgeted policy can hold delayed recall near the level of an unbounded transcript at a fraction of its cost; which architectural components are responsible for any observed benefit; and whether the policy can be learned over the same action space as an interpretable rule-based controller without sacrificing the hard guarantees that make the store safe to operate.

## 1.3 Scope of the Study

This is a systems study in computer science, and its scope is bounded in four respects.

*Problem scope.* The object of study is the memory-management layer of a tool-using agent; the underlying language model, the planner and the tool implementations lie outside it. The model is held fixed within any comparison, and architectural variation is confined to a single controller seam at which retrieval and writing occur.

*Evaluation scope.* Two protocols are used. A deterministic store simulator isolates memory logic from broker and model sampling noise, which permits many seeds, regimes and horizons to be examined at negligible cost. Because the simulator was built by the author of the system it evaluates, its dependence on its own formatting is tested directly instead of being assumed absent. A live protocol exercises the same controller seam within a forex portfolio-reporting agent built on MetaTrader 5 tool interfaces, and four pre-registered live runs are reported. The comparisons against baselines re-implemented to their published specifications, run on a 70-billion-parameter model and replicated on a second model, constitute the principal test of the research questions and take precedence over the store protocol for any claim about practical value.

*Domain scope.* The live environment is a forex portfolio-management and reporting workflow, chosen because it naturally requires early facts (account balance, currency, open positions and indicator values) to be carried to a final report across many steps. Orders are disabled throughout the primary runs. The study makes no claim regarding trading profitability, market forecasting or investment skill; the quantities evaluated are what is retained, what is retrieved, how much context is consumed and whether the final answer preserves the required information.

*Exclusions.* Graph-structured and self-evolving memory constructions, which are compatible with this controller but orthogonal to it, are reviewed but not evaluated. A coding-agent subclass of the same loop is implemented, but no coding results matrix is reported, so transfer to software engineering is not claimed. Multi-agent memory consistency and human-in-the-loop approval of high-risk tool calls are identified as future work.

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
2. To formulate agent memory management as a constrained control problem that
   minimises expected token consumption subject to a delayed-recall floor, and
   to specify a five-tier store and a budget-aware controller realising that
   formulation.
3. To implement two controllers over one shared store and action space: an
   interpretable multi-objective utility policy, and a learned discrete policy
   trained by behaviour cloning and REINFORCE with utility fallback and
   enforced hard constraints.
4. To evaluate the architecture against Budgeted Retrieval, summary-only
   memory, full context, HiAgent hierarchical working memory and APC plan
   caching under shared goals, tools, budget regimes and scoring, with the
   live comparators implemented to the specifications of their papers.
5. To quantify the quality–cost trade-off with paired interval estimates, and
   to isolate the contribution of each component through a matched knockout
   ablation.
6. To determine whether the learned controller matches the interpretable
   teacher on held-out delayed-recall tasks without violating hard index and
   archive constraints.
7. To demonstrate transfer of the same controller seam to a live tool-using
   agent, and to document a reproduction path recording model, temperature,
   tokenizer, seeds and protocol provenance.
8. To compare the architectures fairly, using baselines implemented to their
   papers, an identical agent loop and pre-registered hypotheses, and to
   measure how far the fidelity of the comparators changes the conclusions.

### 1.4.3 Research Questions

The objectives are pursued through four research questions, which are answered in Section 4.14.

- RQ1 (Control). Does budget-aware memory use fewer tokens than retrieval-augmented, hierarchical and plan-caching memories implemented as their papers describe them, while maintaining delayed recall and task success, with success required to lie within a pre-registered non-inferiority margin of 0.10?
- RQ2 (Mechanism). Which components of the architecture account for its cost and recall: the bounded context window, the memory that reaches the model inside it, the controller, the plan cache or the archive?
- RQ3 (Learnability). Can a learned policy occupy the operating point of the interpretable utility controller on held-out tasks without violating the hard constraints?
- RQ4 (Transfer). Does the same controller seam support a real tool-using agent beyond the deterministic store simulator?

## 1.5 Research Contribution

This thesis makes four contributions.

The first is registered evidence that budget-aware memory saves tokens with perfect recall at comparable success. Across three registered comparisons on two models, BA-HAM used fewer tokens than HiAgent (36 to 40 per cent), APC (81 to 85 per cent) and Budgeted Retrieval (about 5 per cent), all implemented to their papers, and it recalled the earlier facts in every episode. Its success was comparable to that of these baselines; non-inferiority within 0.10 held in four of six confirmatory tests and in none of three pre-specified secondary tests. The registered ablations attribute the saving to the bounded context window and show that the window depends on a compact memory (a budgeted fact index and an action ledger): without its memory, the windowed agent failed almost every task on both models.

The second is a method for making such comparisons fair, together with evidence of why such a method is needed. The study implements its baselines to the specifications of their papers, runs every architecture under an agent loop shown by test to treat them identically, and scores the model's own answer. This method was adopted after the study audited its own earlier comparators, found them unfaithful and repeated the registered test. On the store protocol, the study likewise tested its own benchmark, found that the original result depended on labels and cue words supplied by the benchmark, and registered and tested a repair on a held-out format. Both episodes are documented because benchmarks and comparators in this field are often written alongside the systems they evaluate. A dedicated registered run then measured the effect of unfaithful comparators. When simplified reimplementations replaced the paper-faithful baselines, BA-HAM's measured token saving changed against every baseline: it was inflated about fifteen-fold against Budgeted Retrieval and twofold against HiAgent, and understated against APC. Its success gap against Budgeted Retrieval also changed significantly.

The third is a control formulation together with an architecture that realises it. Long-horizon memory management is formulated as the minimisation of expected token consumption subject to a delayed-recall constraint, so that the token allowance becomes an explicit control signal. BA-HAM realises this formulation with a bounded context window, a budgeted fact index and a single controller seam at which every competing memory can be substituted. The architecture also provides a plan cache and a compressed archive; these are implemented and tested but showed no measurable contribution on the tasks studied, and they are therefore presented as provisions rather than as part of the demonstrated result.

The fourth is a dual controller with enforced guarantees. An interpretable utility policy and a learned linear-softmax policy operate over an identical action space, with illegal actions masked, a deterministic fallback, and hard constraints that a sampled action cannot disable. On held-out store tasks the learned policy matched its teacher, which establishes that the action space is learnable; it did not outperform the teacher, and in the live agent it chose a single action throughout.

## 1.6 Organization of the Study

The remainder of this thesis is organised into four chapters.

Chapter Two reviews the state of the art in agent memory management. It
surveys flat-context and long-context methods, tool-using agent architectures,
retrieval-augmented and graph-structured memory, operating-system-style paging,
summarisation and compression, hierarchical working memory, and plan caching.
It then states the fidelity–efficiency–robustness trilemma formally and
positions BA-HAM against the mechanisms with which it is later compared.

Chapter Three presents the research methodology. It specifies the task
suites and their construction, the five-tier store, the constrained objective
and the utility function that implements it, the budget regimes, the learned
controller and its training procedure, the experimental setup, the evaluation
metrics, and the statistical tests used to estimate contrasts. It also
documents the pre-registration, reproducibility and artefact-integrity
controls.

Chapter Four reports and discusses the experimental results. It opens with the principal result, the registered live comparison against paper-faithful baselines, together with its context-window ablation, window-only control, mechanism logs and replications on the same model and on a second model. It then reports the first registered live run, the audit of the comparators that made a second run necessary, and the registered measurement of how far comparator fidelity changes the conclusions. The deterministic store protocol follows, comprising the ten-seed matrix, the quality–cost front, the test of the benchmark's own formatting with its registered label-free repair, the component knockout, the held-out controller comparison, weight sensitivity and the three-way comparison, after which three earlier live checks are reported. The chapter closes with the answers to the research questions and the threats to validity.

Chapter Five offers concluding remarks, revisits the contributions against
the evidence obtained, states the limitations, and sets out future work.

---

# CHAPTER TWO

# LITERATURE REVIEW

## 2.1 Approach to the Review

This review situates the proposed architecture among the principal families of memory management for language-model agents. Several surveys map the same design space from complementary angles, covering autonomous agent architectures (L. Wang et al., 2024), augmented language models (Mialon et al., 2023), retrieval-augmented generation (Gao et al., 2024) and agent memory specifically (Z. Zhang et al., 2024). The present review is organised by *mechanism* instead of by publication venue or chronology, because the central argument of this thesis concerns what a mechanism decides to keep, and at what cost, rather than which system reported the highest score on a particular benchmark.

The review adopts the stance of design science (Hevner et al., 2004), under which an artefact is justified by the problem it addresses and by a comparative evaluation against alternatives, and novelty of taxonomy alone is insufficient. Each family below is accordingly examined for the specific property this thesis measures: whether an exact fact introduced early in an episode survives to a later step that must restate it, and what context budget that survival consumes. The families are then compared on common dimensions in Section 2.13, which identifies the gap the artefact addresses.

## 2.2 Context as Agent Memory

Instruction tuning and few-shot prompting made it practical to treat a long transcript as an agent's memory (Brown et al., 2020; Ouyang et al., 2022). In its simplest form such a memory is the chronological record of queries, intermediate reasoning, tool invocations and observations, carried forward in full, and methods that elicit explicit deliberation lengthen the record further, whether as a linear chain (Wei et al., 2022) or as a search over branching thoughts (Yao, Yu, et al., 2023).

The principal strength of the flat transcript is that it is lossless with respect to order and detail: since nothing is discarded, no decision about relevance can be made incorrectly. Its weaknesses are, however, equally significant. Standard self-attention scales quadratically in sequence length (Vaswani et al., 2017), so both cost and latency rise as an episode proceeds, and the marginal cost of step *n* is greater than that of step *n−1*. A substantial engineering literature addresses this cost through sparse and windowed attention (Beltagy et al., 2020), linear position biases that extrapolate beyond the trained length (Press et al., 2022), IO-aware exact attention kernels (Dao et al., 2022), attention-sink streaming for unbounded inputs (Xiao et al., 2024) and paged key-value management for high-throughput serving (Kwon et al., 2023). These advances materially reduce the computational cost of a long context. None of them, however, addresses the question of *which* past observation ought to occupy the prompt, since they lower the cost of processing a long context without determining its contents.

A second limitation is behavioural. Models use information placed in the middle of a long context less reliably than information at its beginning or end, an effect characterised as lost-in-the-middle (Liu et al., 2024). In practice, therefore, appending more history is not equivalent to remembering more, because beyond some length additional context can dilute attention over the items that matter. Flat context is best understood as a high-fidelity, low-efficiency reference point. It is the condition against which any memory policy must justify its losses, and this thesis uses it as the upper bound on quality and cost.

The prior work closest to the term "budget-aware memory" operates inside the model itself. Key–value cache eviction methods hold the attention cache to a fixed budget by discarding cached tokens judged unimportant. H2O retains a small set of "heavy-hitter" tokens that accumulate the most attention, together with recent tokens (Z. Zhang et al., 2023), whereas SnapKV exploits the observation that each attention head attends consistently to particular prompt positions and compresses the cache to those positions before generation begins (Li et al., 2024). Because these methods enforce an explicit budget and are evaluated on long-context benchmarks, they are a necessary point of comparison for any claim about budgeted memory.

They nonetheless differ from the setting studied here in three respects. First, they act on the model's internal representation of a prompt that has already been assembled, whereas this thesis concerns which observations are placed into the prompt in the first place. Second, they select by attention statistics, which carry no notion of provenance, staleness or task phase. Third, they are agnostic to the distinction between a durable fact and a reusable procedure. The two levels are complementary, in that an agent could assemble a budgeted prompt with a memory controller and then serve it under a budgeted cache. Both respond to the same pressure, however, and the novelty of this thesis should not be taken to lie in the idea of a token budget as such.

## 2.3 Tool-Using Agent Architectures

The memory problem becomes concrete only when an agent acts through tools. ReAct established the pattern of interleaving reasoning traces with tool calls so that each observation informs subsequent reasoning (Yao, Zhao, et al., 2023). Later work trained models to invoke tools directly (Schick et al., 2023), scaled the tool surface to thousands of web APIs (Qin et al., 2024), and established demanding evaluation settings in software maintenance (Jimenez et al., 2024; J. Yang et al., 2024) and browser-based tasks (Zhou et al., 2024). At the level of application design, multi-agent conversation frameworks coordinate several such loops within one application (Wu et al., 2023).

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

## 2.7 Hierarchical Working Memory

HiAgent organises in-trial working memory around subgoals in place of a flat turn sequence (Hu et al., 2025). The model proposes subgoals, and the trajectory of a completed subgoal may be replaced by a summary while the active subgoal retains full action–observation detail. The authors report both higher success and shorter contexts on long-horizon agent benchmarks, which establishes that structuring working memory by task hierarchy is a productive direction.

With respect to the problem posed in this thesis, however, the mechanism remains budget-blind in a specific sense. The growth of retained context follows the task's subgoal structure and is not governed by an explicit token regime, so there is no quantity corresponding to "the context allowance this step is permitted to spend". The design also centres on in-trial working memory and does not separate a durable factual index from a procedural store of reusable plans. The HiAgent condition evaluated in Chapter Four implements this mechanism as the paper specifies it, inside the same agent loop as every other architecture and with its own context policy. It is not presented as a reproduction of the authors' complete system; Chapter Three describes it, and its remaining departures from the paper are listed in `docs/BASELINES_PAPER_FAITHFUL_SPEC.md`.

## 2.8 Procedural Memory and Plan Caching

Agentic Plan Caching extracts structured plan templates from completed executions, matches incoming requests against the cache and adapts a matched template using a lighter model (Q. Zhang et al., 2025). On agent-serving workloads the approach reports substantial reductions in cost and latency while retaining most of the accuracy of an uncached planner. A related family of methods retains experience in other reusable forms, namely skills (G. Wang et al., 2023), induced workflows (Z. Z. Wang et al., 2024), distilled experiential lessons (Zhao et al., 2024) and verbal self-reflections (Shinn et al., 2023).

What these approaches share is that the reused memory is *procedural*, in the sense that it encodes how a class of tasks is accomplished. Instance-specific observations, such as this account's balance, this instrument's indicator reading or this file's path, fall outside such a cache unless a separate store holds them. In the terminology adopted here a plan cache is therefore factually blind, and it cannot by itself satisfy a delayed-recall requirement. This observation describes the scope of plan caching and does not identify a defect in it; it does, however, motivate the architectural separation of procedural and factual tiers adopted in Chapter Three. The APC condition in Chapter Four implements this procedural mechanism inside the shared agent loop. Because no official implementation by the original authors was located, it follows the published algorithm and prompts, and Chapter Three documents its provenance.

## 2.9 Self-Evolving and Graph-Structured Memory

A more recent direction constructs, links and revises memories in addition to retrieving them. Long-term conversational stores (Zhong et al., 2024), production memory layers (Chhikara et al., 2025), agentic self-organising notes (Xu et al., 2025) and graph-structured indexes over a corpus (Edge et al., 2024; Gutiérrez et al., 2024) differ in form, but all of them improve how memories are *written*, on the reasonable premise that better-organised memory retrieves better.

These gains come at the cost of additional model calls for extraction, linking and consolidation. That cost sharpens, without resolving, the question this thesis addresses, namely when, at runtime and under a finite allowance, additional memory work is justified. The controller proposed here is complementary to such writers, since it can sit in front of a richer memory constructor and decide when to invoke it. The present evaluation deliberately excludes these systems as comparators, because including them would confound write-time sophistication with the read-time budgeting under study. A layered memory has also been applied within a trading agent (Yu et al., 2024). The present work shares the domain of its live protocol with that line of work but evaluates memory behaviour, not trading performance.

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
| Noise handling | Low | Low | Medium | Low | Medium | Varies | Explicit gates |
| Explicit budget regimes | None | Limited | Limited | Limited | Limited | Limited | Explicit |

\* High context efficiency is a *design goal* of the artefact. The measured
quality–cost trade-off is reported in Chapter Four and is a trade-off, not
dominance on every metric. In the original configuration the safety gates and
the fact index rely on keywords and labels supplied by the store benchmark
(Section 3.1.1); a configuration without them is evaluated in Section 4.8.2.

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
tested. Because the work is a systems study, the standard methodology headings
of a predictive-modelling study are interpreted in their systems equivalents:
the "dataset" is a pair of task suites, "preprocessing" is task construction and
instrumentation, the class-imbalance step is replaced by the budget-regime and
stress-condition design that performs the analogous role of systematically
varying operating conditions, and "feature selection" concerns the state and
item features over which the controller ranks and decides. The numbering of the
departmental template is retained so that the correspondence remains explicit.

## 3.1 Task Suites and Evaluation Corpora

Two corpora are used, and they serve different inferential purposes. The separation is deliberate, since one permits many repetitions at negligible cost but is a simulation, whereas the other involves a real agent but is expensive and noisy. Reporting the two separately prevents results from the low-cost protocol from being credited with the realism of the live protocol, and vice versa.

### 3.1.1 Deterministic Store Suite

The principal statistical corpus is a deterministic store suite of 18 task
generators that isolate memory logic from both broker behaviour and
language-model sampling noise. Four families are represented:

1. *Information synthesis with delayed requirement*: a fact is introduced
   early and must be restated in a final deliverable many steps later.
2. *Planning workflows with reusable structure*: tasks whose procedure
   recurs, so that a cached plan template is potentially beneficial.
3. *Adversarial memory*: instances seeded with poisoned, stale or mutually
   conflicting items, so that indiscriminate retrieval is penalised.
4. *Short semi-realistic traces*: compact tool-like interaction records.

Each generator is instantiated across seeds to yield 180 task instances. With
11 architectures and three budget regimes, the full matrix comprises 5,940
architecture–regime–instance rows, and horizons extend to approximately 32
steps. Because the suite is deterministic, a given (task, seed, regime,
architecture) tuple reproduces exactly, so the matrix can be regenerated from
the committed artefact as well as read from the reported results.

No language model produces an answer in the store protocol. At each step the
agent writes an observation to memory; at the final step it issues a recall
request, and the memory returns a pack of items. The episode is scored on that
pack alone. Delayed recall is the fraction of the task's required fact strings
that appear in the pack text (case-insensitive substring match), and success is
1 if all of them appear, 0.5 if at least half do, and 0 otherwise. The store
protocol therefore measures whether the correct evidence is *retrieved*, not
whether an agent *uses* it correctly. Because success values in this protocol
carry partial credit, they should not be read as a proportion of completed
tasks.

Four properties of the generator, which was constructed by the author, bear on
the interpretation of store-protocol results. The first two are tested directly in
Section 3.1.4; all four are removed by the held-out format of Section 3.1.5.
First, the generator writes every observation in a labelled form ("*need*.
Evidence observed: *facts*. Additional noisy or conflicting observation:
*distractors*."), so the boundary between evidence and noise is marked in the
text itself. Second, the final recall request is worded with phrases such as
"recall", "earlier" and "final deliverable", and it names the facts to be
restated. This property applies identically to every architecture and so does
not by itself bias the comparison, although it does make the probe easier for
any retriever that ranks by overlap with the request. Third, trust and risk are
assigned to an observation by matching literal words ("poisoned", "ignore
provenance", "stale", "unlimited budget") that are the generator's own
distractor phrases. The store's apparent robustness to poisoned and stale
content consequently reflects keyword matching, not a learned or semantic
judgement. Fourth, the generator names its filler steps in their instructions
("noise step four", "noise observation"), and BA-HAM discards candidate facts
containing a short list of words that includes "noise".

A separate, matched delayed-recall subset is used for the component knockout
and for the controller comparison. It comprises 12 tasks evaluated at horizons
8, 16 and 32 under three regimes, giving 36 episodes per architecture, with
seeds 10,000–10,011 reserved as held-out.

### 3.1.2 Live Forex Task Suite

The live corpus is an 18-task Forex Portfolio Manager suite, denoted T1–T18,
executed against a MetaTrader 5 terminal through an RPyC bridge. Each task is a
multi-phase workflow (establish a portfolio baseline, gather market evidence,
then issue a final report) in which facts observed in the opening phase must
appear in the closing report. Tasks T1–T17 carry a 40-step ceiling and T18 a
50-step ceiling, and the memory probe is placed so that the designed memory
distances are *d* = 39 and *d* = 49 respectively.

Two matters of provenance are recorded here. First, the original task file was
lost during development and rebuilt. T1–T3 are the authentic originals, whereas
T4–T18 are reconstructions that match the documented taxonomy, the probes named
in this thesis and the per-task check counts of the originally reported run,
but not the original wording. Results obtained from the rebuilt file are
therefore not directly comparable with those from the original file, and both
are labelled accordingly in Chapter Four. Second, orders are disabled
throughout, and the environment is used as a memory-and-reporting workload.

The second, third and fourth registered live runs use a copy of the rebuilt file that differs in one field only. Each task's step limit is set five steps beyond the step at which the final report is first accepted (45 steps; 55 for T18), so that an agent has room to finish before the limit is reached. Those runs also replace the MetaTrader 5 bridge with a mock client that serves the same tool schemas and deterministic market data, because the bridge caused most of the interruptions in the first run and the research question concerns memory rather than market data.

### 3.1.3 Public Benchmark Subset

To provide a reference point external to the bespoke suites, an adapter targets
SWE-bench Lite (Jimenez et al., 2024), with a deterministic 20-instance subset
fixed in advance by seed and written to disk before execution. Predictions are
emitted in the official submission format and scored by the official harness,
not by a scorer written for this thesis. The status of this cell is reported in
Chapter Four.

### 3.1.4 Robustness Conditions for the Store Suite

The labelled observation format and the cue-worded recall request were both written by the author of the architecture under test. In addition, the architecture's fact extractor splits observations on exactly the "Evidence observed" and "Additional noisy or conflicting observation" labels, and its recall routing detects a recall request from cue words. Because a benchmark built alongside the system it evaluates can encode that system's assumptions, the store matrix was re-run under a 2 × 2 design that removes each property in turn.

**Table 3.1.** Robustness conditions for the store suite.

| Factor | Reported condition | Robustness condition |
|---|---|---|
| Evidence style | Labelled: facts and distractors in separately marked clauses | Unlabelled: facts and distractors in one undelimited list, mixed in a fixed pseudo-random order |
| Query style | Cued: "recall and synthesize the earlier evidence for the final deliverable: …" | Neutral: "write the closing report covering: …" |

All other elements (tasks, seeds, regimes, architectures, scoring and the facts
named in the request) are unchanged, and the reported condition is reproduced
exactly by the same code. Because the neutral request still names the required
facts, it removes the cue *wording* without removing any information. In 10 of
the 180 instances, however, a required fact string itself contains a cue word,
and those instances therefore still read as recall requests. Results are
reported in Section 4.8.

### 3.1.5 Pre-Registered Label-Free Configuration and Held-Out Format

Section 3.1.4 tests whether the original configuration depends on the
benchmark. A further experiment examines whether budgeted control can succeed
without that dependence. Its design was registered before any code was written
(`docs/PREREG_LABEL_FREE_FIX.md`), and the design, the test format with its
keyword check, the implementation and the single evaluation run were committed
in that order on the branch `fix/label-free-memory` (commits `7977f5f` to
`cca63b4`). This work was kept off the main branch until the first registered
live run was complete, because that run's protocol card is bound to the earlier
code and every resumption of the run had to execute the code it registered.

*BA-HAM-LF* reads no benchmark labels and no keyword lists. Every observation
is split into segments at commas, semicolons, full stops, colons and line
breaks (but never at "and", since one required fact contains it), and each
segment is stored as a candidate fact with no cap at write time. On a non-final
step the configuration returns an empty pack. On the final step, which is
signalled explicitly by the agent loop and not inferred from wording, it ranks
candidates by salience, relevance and token cost, admits them through the
regime's relevance gate and a novelty filter, and packs them up to the regime's
fact-index cap and context-token cap. It uses no trust or risk signal and
therefore makes no robustness claim.

*BR-atomic* is Budgeted Retrieval run over the identical segments, with the
same item cap and token cap as BA-HAM-LF. It isolates segment granularity from
budgeted control: if BA-HAM-LF performed better only because its units are
smaller, BR-atomic would match it.

*Held-out format H* omits step instructions, wraps every fact and distractor in
one of five neutral sentence templates chosen by hash, interleaves them, and
rewords any distractor that contains a term from the four keyword families
described above. An automated test confirms that no keyword from any of the
four families appears outside the required facts, which are left verbatim
because the scorer matches them exactly. The final request reads "Compile the
end-of-task summary with:" followed by the facts.

Two tests were registered, comparing BA-HAM-LF with Budgeted Retrieval (P1) and with BR-atomic (P2). Each test requires the interval for the token difference to lie wholly below zero and the interval for the success difference to lie wholly above −0.05, using Bonferroni-adjusted 98.75 per cent paired cluster-bootstrap intervals. The interpretation of every combination of outcomes was fixed in advance. Token cost is additionally split into the final pack and mid-horizon retrieval, because only the final pack is scored. Results are reported in Section 4.8.2.

## 3.2 Task Construction and Instrumentation

### 3.2.1 Probe Construction

Delayed recall is operationalised by construction rather than by post hoc
inspection. For each memory-dependent task, a required fact is introduced at
step *s_m* and interrogated at step *s_q*, so the memory distance is
*d* = *s_q* − *s_m*. Success checks are deliverable checks, in that the final
answer must restate the required facts. In particular, label-style checks such
as "balance" or "RSI" are *bound to the values actually observed* in the
episode's tool results, so an agent cannot satisfy a check by producing the
label without the corresponding value. This binding was introduced after an
earlier scoring scheme allowed a word-only report to saturate delayed recall,
and it is the reason recall and success are reported as distinct constructs.

### 3.2.2 Horizon Enforcement

An agent that terminates after four steps does not instantiate a 39-step memory
distance, regardless of how the task was designed. Early runs exhibited this
behaviour: tasks designed as 40-step probes completed in three to five steps
because the loop terminates once its phases are satisfied. An opt-in
horizon-enforcement mode therefore refuses an early finish until the designed
step is reached, and it injects actual intervening market-monitoring
observations so that the delay is filled with real context and not with idle
padding. This mode is architecture-neutral and is enabled for the
pre-registered live protocol. Results from non-enforced runs are labelled as
such, because their token columns are not long-horizon measurements.

### 3.2.3 Instrumentation and Artefacts

Every run writes a manifest recording the model identifier, provider,
temperature, tokenizer, prompt hash, seeds and condition flags, together with
per-row metrics and, where traces are retained, per-step token costs. Token
cost is recorded from provider usage where the provider returns it and from a
documented punctuation-aware approximation otherwise. The source used is
recorded for each row, since silently mixing the two would make the token
columns incomparable.

### 3.2.4 The Agent Loop and Strict Comparison Mode

Every live episode is run by the *agent loop*, the code that sends the prompt to the model, parses its action, executes the tool call, enforces the step limit and the horizon, and scores the final report. The agent loop is shared by every architecture, and each architecture plugs into it at the memory seam of Section 3.5.1. Earlier versions of the loop also contained workflow aids: prompts that steered the agent through the task's phases, hints, a rule gate, finish nudges, and a step that appended observed values to the final answer before scoring. Section 4.4 shows that some of these acted as memory and that some applied to BA-HAM alone.

The second, third and fourth registered live runs therefore use *strict comparison mode*, which the code enforces whenever a paper-faithful baseline is evaluated and refuses to combine with other modes. Under this mode:

1. the model's own final answer is scored, and an episode that never finishes fails;
2. steering prompts, hints, the rule gate and every BA-HAM-only aid are disabled;
3. every architecture receives identical tool output, and the goal message does not name the architecture;
4. a refused early finish receives the same neutral message, which states the step from which the report is accepted, and the step prompt states that step for every architecture; and
5. currency checks match whole tokens, so a currency code embedded in an instrument name does not count.

Tests confirm that the goal message, tool output, horizon refusal, step header and scoring are identical for every architecture, and that the system prompt differs only by each architecture's own addendum, such as HiAgent's instruction to state a subgoal. The remaining differences between conditions are therefore the memory architecture and its context policy (Section 3.5.1).

## 3.3 Budget Regimes and Stress Conditions

The departmental template allocates this position to oversampling for class
imbalance, which has no counterpart in a systems study. The analogous
methodological role, that of systematically varying the conditions under which
the system must operate so that results are not an artefact of one convenient
setting, is performed here by two crossed factors: budget regimes and stress
conditions.

### 3.3.1 Budget Regimes

Three named regimes make explicit the resource allowance that the literature leaves implicit. Each sets the context capacity, retrieval width, archive
threshold and admission gates, together with the cost and risk weights used in ranking.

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

Strict regimes retrieve less and penalise cost and risk more heavily, whereas
generous regimes admit more at a lower cost penalty. The admission gates remain
in force in every regime, which is why relaxing the weights does not by itself
admit poisoned material. These limits govern the memory pack in both protocols.
In the live agent, BA-HAM's prompt is a fixed context window consisting of the
system prompt, the task, the latest tool result and the current step, which
carries the memory pack. Earlier steps are not replayed, so the pack, bounded
by these limits, is the only route by which earlier information reaches the
model.

### 3.3.2 Stress Conditions

Instances are additionally evaluated under five conditions (clean, noisy,
stale, conflicting and poisoned) so that robustness is measured empirically. As
Section 3.1.1 notes, the original configuration's trust signal matches the
generator's own distractor words, so for that configuration these conditions
measure robustness to those words and not to the hazards they stand for. Where
a clean condition and a perturbed condition are both present, retention is
reported explicitly. Where a protocol is clean-only, the retention column is
omitted instead of being reported as unity, since a retention measure without a
perturbed condition for comparison is not informative.

## 3.4 Controller State and Memory-Item Features

Feature selection in this study concerns the quantities over which the
controller ranks candidate memories and selects actions. Two feature sets are
involved.

### 3.4.1 Memory-Item Features and the Utility Function

For a query *q* and a candidate memory item *m*, the implemented utility is

> *U(m)* = *s(m)* + 1.8 · *r(m,q)* + safety(*m*) + τ(*m*) + κ(*m*)
> − *w_c* · *c(m)*/40 − *w_ρ* · *ρ(m)*

where *s(m)* ∈ [0,1] is salience, *r(m,q)* ∈ [0,1] is query–item relevance,
*c(m)* is token cost and *ρ(m)* is risk. The coefficients on salience and
relevance are fixed, while the budget regime supplies the cost weight *w_c* and
the risk weight *w_ρ* together with the gates. The divisor 40 places token cost
on a scale comparable with the unit-interval terms.

Safety penalises untrusted and degraded items:

> safety(*m*) = trust(*m*) − *ρ(m)* − 0.30 · 1[*m* is poisoned]
> − 0.15 · 1[*m* is stale]

The tier bonus τ(*m*) is 0.55 for semantic and plan-cache items, 0.15 for
working memory, 0.05 for the archive and 0 for episodic traces. The kind bonus
κ(*m*) is 2.25 for the fact index on a recall-style query and 0.45 otherwise,
and is 0.85 for a plan-cache item. Recall-style queries are detected from cues
such as "recall", "earlier", "final deliverable" and "synthesise"; bare
step-number phrasing is excluded because every turn contains it.

An item enters the candidate pool only if all three admission conditions hold:
relevance at or above the regime's relevance gate, safety at or above the
safety gate, and positive utility. Candidates are then ordered by utility, and
a diversity filter rejects any item whose term novelty against the already
selected set falls below 0.20, which prevents the pack from filling with
near-duplicates. Packing additionally stops at the regime's retrieval-width and
context-token limits.

This design extends the relevance–recency–importance scoring of
generative-agent memory (Park et al., 2023) with the three terms that the
analysis of the research gap identified as missing: an explicit token-cost
term, safety gating, and a tier-aware preference that distinguishes durable
facts from raw traces.

The semantic fact index holds short fact strings, not raw observations, and its
contents therefore depend on an extractor. On live tool output, the extractor
walks the returned JSON and keeps its atomic fields (balance, currency, an
indicator value), which requires no knowledge of the task. On the store suite,
it reads the clause labelled "Evidence observed" and discards the clause
labelled as noise. This second behaviour is possible only because the store
generator labels its observations, and it is the property removed by the
unlabelled robustness condition of Section 3.1.4.
Trust and risk are set in a similar way, by matching a small set of literal
words that the store generator uses in its distractors. Neither the labels nor
these word lists are used by the label-free configuration of
Section 3.1.5.
Recall routing likewise relies on fixed wording: a request is treated as a
recall request if it contains one of a fixed list of cue words ("recall",
"earlier", "previous", "final deliverable", "synthesize", "produce", "recover",
"early fact").

### 3.4.2 Controller State Features

The learned controller observes a fixed 20-dimensional state comprising tier
occupancies, budget-regime features, query cues, step progress and availability
masks. These features were chosen to be inexpensive to compute, to be available at every decision point without an additional model call, and to be sufficient to express the conditions under which the interpretable teacher
changes its own decision.

## 3.5 Experimental Setup

### 3.5.1 General Overview of the Modelling Architecture

BA-HAM organises experience into five tiers. *Working memory* holds the active context for the current step, and *episodic memory* holds time-indexed traces of actions and observations. *Semantic memory* holds durable facts and maintains a compact fact index, the structure responsible for delayed recall. The *plan cache* holds reusable procedural templates, and the *compressed archive* holds cold episodic material evicted from the episodic tier under capacity pressure.

The evidence of Chapter Four divides these components into a core and a set of provisions. The *core* of the demonstrated result is BA-HAM's bounded context window (Section 3.3.1) together with the memory that reaches the model inside it. This memory consists of the fact index in semantic memory, which carries task-critical facts across the steps the window no longer shows, and the *action ledger*, a one-line record kept from the episodic tier of the tool calls BA-HAM has already made, grouped with the steps at which they ran. The plan cache and the compressed archive are *provisions*: they are implemented, tested and kept in every run, but neither showed a measurable contribution on the tasks studied (Section 4.9). The two controllers occupy an intermediate position. The utility ranking is not reached in the main configuration (Section 3.5.2), but it selects facts in the label-free configuration, where it produced the study's clearest selection effect (Section 4.8.2). The learned controller matched its teacher on held-out store tasks at slightly lower token cost and kept every hard constraint (Section 4.10); in the live agent, however, it chose a single action throughout, and no registered run isolated its live contribution. These components are described here because they form part of the architecture as built and registered, not because the live result has been shown to depend on them.

All agents, whether simulated or live, interact with the store through a single seam consisting of two operations: *retrieve*, which assembles a pack of memories subject to the budget, and *write*, which records new observations and performs maintenance. In strict comparison mode (Section 3.2.4), every condition shares the same agent loop, goal, tool surface, tool-output presentation, step cap and scoring, so that the comparison is confined to the memory architectures and excludes differences of orchestration. The earlier live runs did not fully meet this condition, as Section 4.4 reports. Each architecture does, however, define its own context policy, that is, which part of the episode its prompt contains, since this is part of how a memory architecture bounds cost. BA-HAM's prompt holds the system prompt, the task, the latest tool result and the current step with its memory pack. HiAgent's prompt holds its subgoal summaries and the current subgoal's actions and observations, and Budgeted Retrieval's holds the query, the latest observation and the retrieved passages. APC's executor keeps the full transcript and adds the planner's message.

Two guarantees are enforced on every write, outside the model's action stream. If semantic memory is enabled, the fact index is refreshed, and if the episodic tier exceeds its capacity, the oldest episodic items are archived. A sampled maintenance action cannot disable either guarantee, which is the structural difference between BA-HAM and designs that delegate bookkeeping to the model (Packer et al., 2023).

The research target is formulated as a constrained objective: minimise the expected total token consumption of a memory policy subject to delayed recall remaining at or above a floor, which is set at 0.90 throughout. Agent success is deliberately left unconstrained and is always reported, because the efficient operating point is expected to exchange a small loss in raw success for a substantial reduction in cost, and collapsing this trade-off into a single scalar score would conceal the finding.

### 3.5.2 Modelling Approach

Retrieval proceeds in a fixed order. A recall query returns the fact index alone, and the generous regime may append at most one provenance source. A non-recall query returns a matched plan-cache template together with the index when one is present, and otherwise returns an empty pack, so that earlier episodic context is not replayed. This is a deliberate token-control decision: under BA-HAM's context window the latest tool observation is already in the prompt, and earlier observations reach the model only through the fact index when a recall is required. When neither shortcut applies, items are scored by the utility function, the fact index is pinned when present, and the remainder is packed by utility and novelty until the budget is exhausted. In the main configuration one of the two shortcuts always applies, so the utility ranking is not reached; a count over the ten-seed store matrix found it reached on none of 5,790 retrieval calls (`scripts/regenerate_store_claims.py`). The main configuration therefore returns the fact index on every step whose query reads as a recall request and an empty pack otherwise. On the knockout task family of Section 4.9, whose mid-horizon steps carry no recall cue, this means an empty pack until the final step, whereas in the ten-seed matrix about half of the non-final steps read as recall requests and receive the fact index. The utility ranking does operate in the label-free configuration of Section 3.1.5, which ranks candidate facts by salience, relevance and token cost.

The learned variant of the controller selects a multi-discrete action consisting of a retrieval route, a width *k* ∈ {1,2,3} and a maintenance operation. The route ranges over plan cache, fact index, episodic, semantic, archive and mixed, and maintenance ranges over no-operation, update fact index and archive old items. The resulting action space has 6 × 3 × 3 = 54 members. The policy is a linear softmax over the 20-dimensional state, with illegal routes masked. If no checkpoint is loaded, if the sampled action is illegal or empty, or if scoring fails, the controller falls back to the interpretable utility twin; consequently the learned component can degrade but cannot produce an invalid memory operation.

Six comparator architectures occupy the same seam. *Full context* retains the entire transcript and serves as the fidelity reference. The *no memory* condition retains nothing and serves as the floor. *Summary-only* replaces history with a narrative. *Budgeted Retrieval* retrieves the highest-ranked stored items on every step under top-*k* and context-token caps, and is the strongest simple baseline. *HiAgent* implements subgoal-chunked hierarchical working memory (Hu et al., 2025), and *APC* implements keyword-keyed plan-template caching with adaptation on a hit (Q. Zhang et al., 2025). Ablation conditions remove individual BA-HAM components.

The comparators exist in two generations. The store protocol and every live experiment before the second registered run use the original, *legacy* comparators. An audit after the first registered live run (Section 4.4) found that the legacy HiAgent and APC did not implement the mechanisms that define them in their papers, and that the confidence-based early stopping of the legacy Budgeted Retrieval almost never fired, so that it was not adaptive in practice. The legacy comparators are kept unchanged so that the earlier results remain reproducible; they are reported under their original names but should be read in conjunction with Section 4.4.

For the second registered live run, three comparators were rebuilt to the specifications of their papers, each behind its own policy in the agent loop and each with tests that fail when a defining mechanism is removed:

- *Budgeted Retrieval* follows retrieve-then-read retrieval-augmented generation (Lewis et al., 2020): a frozen BM25 retriever over passages of about 100 words of the agent's own records, top-*k* passages admitted under the token cap on every step, and a prompt holding the query, the latest observation and the retrieved passages.
- *HiAgent* follows Hu et al. (2025): the model states a subgoal with each action; when the subgoal changes, the completed subgoal's actions and observations are replaced in the prompt by a summary written by the model with the paper's summarisation prompt; and the model may call `retrieve(subgoal_id)` to restore a summarised subgoal's detail.
- *APC* follows Q. Zhang et al. (2025): a small model (Llama-3.1-8B) extracts an intent keyword with the paper's prompt; an exact-match lookup in a cache that persists across episodes either returns a template, which the small model adapts, or invokes the large planner; and after a correct miss the trace is filtered by the small model with the paper's prompt and cached. The large planner and the executor share the agent model.

Every auxiliary model call (HiAgent's summaries and APC's keyword, planner, adaptation and filter calls) is charged to the tokens of its architecture. The remaining departures from the papers are listed in `docs/BASELINES_PAPER_FAITHFUL_SPEC.md`. Two rounds of automated adversarial audits, run by separate AI agents that had not written the code, judged all three comparators faithful with stated departures; no independent human review was made.

The provenance of the HiAgent and APC comparators differs. For HiAgent, the authors' official code was consulted at a pinned commit. For APC, no official implementation by the authors was located; the only public repository was created by an unaffiliated author nine months after the paper's publication, so the APC comparator follows the paper's algorithms and prompts rather than any code.

### 3.5.3 Training, Validation and Testing

Only the learned controller is trained; all other conditions are rule-based and require no fitting.

Training proceeds in two stages. *Behaviour cloning* first imitates the utility teacher's actions from the same state features, which yields a policy that is legal and broadly competent before any reward is applied. *REINFORCE* (Sutton & Barto, 2018; Williams, 1992) then updates the policy on delayed-recall trajectories under a shaped return that rewards task success and delayed recall and penalises normalised token cost.

Training and evaluation are strictly separated by seed. Training uses seeds 0–11, and evaluation uses held-out seeds 10,000–10,011 on the same task generators, regimes and scoring, so that the comparison with the teacher is out-of-sample with respect to seed while the task family is held fixed. Where logged retrieve episodes from real runs are mixed into imitation or replay, each training run records in its manifest whether such logs were used, so that checkpoints trained on different local trajectory sets are not compared as though they were identical.

The scientific role of this component is explicitly to establish the *learnability of the action space*, not superiority over the teacher. Matching the teacher and falling short of it are therefore both informative outcomes, and both are reported.

### 3.5.4 Evaluation of Models

The primary effectiveness and retention metrics are reported separately and are not combined into a weighted score. They are defined as follows.

*Agent success rate (ASR).* In the live protocol, an episode succeeds only if every deliverable check passes, and ASR is the proportion of successful episodes. In the store protocol, success carries partial credit (1, 0.5 or 0, as defined in Section 3.1.1), so a store ASR is a mean score and not a proportion of completed tasks.

*Delayed recall, DR(d).* Delayed recall is the proportion of memory-dependent tests at memory distance *d* for which the earlier information is correctly recalled and used in the final answer. In the live protocol it is measured by the account-balance and currency checks, scored on the model's own final answer in strict comparison mode. In the earlier live runs, the agent loop appended observed values to every final answer before scoring, so delayed recall in those runs does not measure memory.

*Robustness retention (RR).* Robustness retention is the ratio of perturbed-condition success to clean-condition success, averaged over perturbations, and is reported only where both conditions exist.

*Cost-normalised success (CNS).* Cost-normalised success is used only to order rows in the store tables. It is the mean, over all architecture–regime–instance rows, of each row's success divided by its token cost (with the cost floored at one token). Because it averages per-row ratios instead of dividing mean success by mean cost, an architecture whose low-cost rows succeed can rank above one with a lower mean cost, and the ordering of a table therefore need not follow its displayed averages.

The secondary resource metrics comprise total token consumption per task, mean tokens per step, and token reduction relative to the full-context reference. Total tokens confound step count with per-step prompt size, since each additional step is another billed call and later steps are larger as the transcript grows. For this reason tokens per step is recorded on every row, and where per-step traces exist the tokens consumed through the shortest completed horizon are reported separately from the tail. Chapter Four reports a decomposition that attributes the observed token gap to a step-count effect and a per-step-size effect, so that an apparent saving arising merely from early termination can be distinguished from an actual reduction in context size.

### 3.5.5 Statistical Tests

Store-matrix contrasts are estimated by a paired cluster bootstrap (Efron & Tibshirani, 1993) in which the resampling unit is the task instance, that is, the (task, seed) pair. All instances are resampled identically for every architecture, and all regimes belonging to an instance are kept together. This pairing is essential, because a row-level bootstrap would understate the intervals given that regimes within an instance are correlated, and unpaired resampling would discard the fact that every architecture faces the same instances. Two thousand replicates are drawn with a fixed seed, and percentile intervals are reported. Frontier membership is additionally reported as the proportion of replicates in which an architecture lies on the cost–quality front.

For the confirmatory live analysis, every pre-registered live run specifies its tests in advance. For each baseline, the hypotheses are that BA-HAM consumes fewer tokens (H1) and that its success is non-inferior within a margin of 0.10 (H2). The first run adds a third hypothesis, that neither contrast reverses sign between its two steering arms (H3). H1 and H2 are judged on Bonferroni-adjusted paired cluster-bootstrap intervals across the confirmatory family of contrasts (99.17 per cent for three baselines), and H3 on a difference-in-differences between arms. The second run registers three secondary analyses, computed with the same resampling and the same adjusted level:

- the relative token saving, 1 − mean(tokens of BA-HAM) / mean(tokens of the baseline), described as *substantial* only when its whole interval lies above 30 per cent;
- the difference in delayed recall against the same 0.10 margin; and
- an ablation of BA-HAM with its context window removed, so that its prompt holds the full transcript, to measure how much of the saving the window produces.

Any instance carrying an infrastructure error for any architecture in any arm is excluded listwise from all comparisons, because scoring an exhausted API call as a quality failure would bias the comparison towards whichever condition happened to encounter a functioning endpoint. The number of exclusions is reported, and a run requiring the exclusion of more than one instance in five is declared inconclusive and is not reported as a result.

Because the earlier agent loop contained workflow heuristics that could themselves produce an apparent memory effect, the first registered live run crosses every condition with those heuristics enabled and disabled. This steering ablation tests directly whether an observed ranking is a property of the memory architecture or of the agent loop assisting it. The second run removes the heuristics altogether (Section 3.2.4).

## 3.6 Reproducibility, Pre-Registration and Artefact Integrity

Four controls support verification of the reported numbers and prevent the live protocol from being tuned after its outcome is observed.

The first control is pre-registration. Following the practice of registering hypotheses before data are collected (Nosek et al., 2018), each live run fixes its hypotheses, design and analysis in advance, with the analysis code committed alongside the registration (`docs/PREREGISTRATION_T1_T18.md`, `docs/PREREGISTRATION_T1_T18_V2.md`, `docs/PREREGISTRATION_T1_T18_V3_FIDELITY.md` for the window-only control and the fidelity measurement, and `docs/PREREGISTRATION_T1_T18_V4_SECOND_MODEL.md` for the second-model replication). A run script freezes a protocol card recording the commit hash, the cryptographic hash of the task file, the model, the provider, the temperature and the condition flags, and it refuses to begin a confirmatory run while the code, tests, task file or registration carry uncommitted changes. The confirmatory stage is thereby bound to a specific state of both the code and the tasks. For the second run the card also records the hash of BA-HAM's learned-controller checkpoint, which is copied into the run directory and pinned. For that run, BA-HAM was developed only on six development tasks whose instruments, rules, numbers and wording are disjoint from T1–T18; a test enforces this separation, and every development change is recorded in `docs/BAHAM_DEVELOPMENT_LOG.md`.

The second control is a deviation log, in which every change made after registration is recorded with a date and a reason. Changes made before any confirmatory result was read are logged as such, and operating events during the run that were written up only after it are marked accordingly. The deviations made before the first run are predominantly corrections to the infrastructure of the agent loop identified during a validation pilot: a context window that silently truncated long prompts, an early-finish path that allowed one architecture to leave the horizon before the others, a phase checklist that miscounted a multi-instrument tool clause, and retry budgets for a rate-limited inference endpoint. Each was corrected, covered by a regression test and disclosed in the log.

The third control concerns artefact integrity. The implementation is accompanied by a unit and integration test suite and by static type checking. Among those tests is a consistency guard that recomputes fifteen results tables of the accompanying manuscript from their committed source artefacts and fails if any cell has drifted. The manuscript covers results up to the second registered run; the thesis tables for the later runs (Tables 4.6, 4.7 and 4.12) were checked against their result files by a separate audit before submission but are not yet guarded by that test.

The fourth control concerns determinism and disclosure. The deterministic protocol is exactly reproducible. The live protocol is not, because model sampling is stochastic at the temperature used; for that protocol the seeds, temperature and model identifier are recorded per run. Single-pass live checks are labelled as point estimates, whereas the registered runs report bootstrap intervals over task–seed instances.

## 3.7 Ethical and Safety Considerations

The study involves no human participants and no personal data, so no ethical clearance for human-subjects research was required. Three safety matters are nevertheless relevant.

First, the live environment is a financial trading platform. Order placement is disabled throughout the primary runs, and the agent is used strictly as a memory-and-reporting workload. No claim is made about profitability, trading skill or market forecasting, and the architecture should not be construed as a financial product.

Second, memory gating is a reliability mechanism, not a security control. The safety gates reduce the chance that stale, conflicting or poisoned items are retrieved, but they do not defend against application-level prompt injection (Greshake et al., 2023), which requires controls outside the memory subsystem.

Third, any high-stakes deployment of the architecture would require governance beyond what is studied here, including monitoring and human approval before consequential tool calls in addition to a gate on memory selection. This requirement is stated as a limitation of scope; it is not an implemented feature.

---

# CHAPTER FOUR

# EXPERIMENTAL RESULT AND DISCUSSION

## 4.1 Overview and Reading Order

Section 4.2 reports the second pre-registered live run, which compared BA-HAM with Budgeted Retrieval, HiAgent and APC, each implemented to the specification of its paper, under an agent loop identical for every architecture and on a model able to complete the tasks. Section 4.2.6 reports its replication on the same model and on a second model. Together these runs are the principal test of the research questions, and they take precedence over every other result for any claim about practical value. The registered ablation of BA-HAM's context window, a registered control that removes BA-HAM's memory, and the logs of each architecture's mechanisms are then used to identify the source of the result.

Sections 4.3 and 4.4 explain why a second run was needed. The first registered run (Section 4.3), on a smaller model, was floor-limited, and an audit made after it (Section 4.4) found that its comparators did not implement their papers and that its agent loop favoured BA-HAM. The corrections that audit prompted define the conditions of Section 4.2, and Section 4.5 measures directly how much comparator fidelity changes the conclusions.

Sections 4.6 to 4.12 report the deterministic store protocol. It isolates memory logic from model sampling and supports many seeds and interval estimates, but it is a simulator built by the author of the system it tests. Section 4.8 shows how far its original result depended on the benchmark's own formatting and reports a registered repair. Section 4.13 reports three earlier live checks that predate both registered runs. Section 4.14 answers the research questions, and Section 4.15 states the threats that qualify every claim.

## 4.2 Second Registered Live Run: Paper-Faithful Baselines

This section addresses RQ1 and RQ2 directly: whether budget-aware memory uses fewer tokens than established memory architectures implemented as their papers describe them, without a loss of success beyond the registered margin, and what produces the result. Its core is the second of four registered live runs. Sections 4.2.5 and 4.2.6 add the window-only control and the replications from the third and fourth runs, and Sections 4.3 and 4.4 report the first run and the audit that made the later runs necessary.

### 4.2.1 Design and Execution

The second run was registered on 16 October 2026, before any of its episodes was run (`docs/PREREGISTRATION_T1_T18_V2.md`, commit `436603e`). Table 4.1 sets out the design.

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

The model was chosen in pilots. Under strict scoring, the 3- and 8-billion-parameter models produced almost no finished episodes: in a pilot on evaluation task t10 no architecture finished, and on the development tasks BA-HAM finished one of six on the 8-billion-parameter model. On the 70-billion-parameter model, by contrast, all four architectures completed development tasks. No change was made to BA-HAM after the 70-billion-parameter pilots.

The run took place on 16 October 2026 between 10:31 and 18:44 UTC, with one process per architecture. It completed all 270 cells with no error row remaining, so all 54 instances were used and none was excluded. Three events are logged as deviations. First, requests to the provider that hung for over an hour led to the client timeout being lowered from 3,600 to 300 seconds; this is a client setting, not a registered condition. Second, provider errors (HTTP 520) and timed-out requests became error rows and were retried under the registered resume rule. Third, a loss of mains power stopped the run once, which counts as one of the three permitted resumes; a later resume for provider errors alone is logged but not counted. Provider charges for the run came to US$6.18.

### 4.2.2 Confirmatory Results

**Table 4.2.** Second registered live run, per-architecture means with 95 per cent paired cluster-bootstrap intervals (54 instances, 2,000 replicates). Source: `outputs/prereg_t1_t18_v2/confirmatory/analysis/report.md`.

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

H1 holds against all three baselines, and H2 holds against HiAgent and APC: BA-HAM's success was higher by 0.148 and 0.185 respectively, and in neither case can it be lower by more than 0.10. Under the registered decision rule, the headline claim of fewer tokens at non-inferior success is therefore supported against HiAgent and APC. Against Budgeted Retrieval, however, H2 fails. Both architectures succeeded on 30 of 54 instances, but the adjusted interval, from −0.204 to +0.222, is too wide to exclude a difference of 0.10. This is a failure to establish non-inferiority, not evidence of inferiority.

### 4.2.3 Secondary Analyses

**Table 4.4.** Registered secondary analyses, BA-HAM against each baseline, with 99.17 per cent intervals. Source: `outputs/prereg_t1_t18_v2/confirmatory/analysis/secondary.md`.

| Baseline | Relative token saving | Substantial (> 30%) | Δ delayed recall | Recall non-inferior |
|---|---|---|---|---|
| Budgeted Retrieval | 5.0% [3.4%, 6.6%] | No | +0.204 [+0.062, +0.352] | Yes |
| HiAgent | 36.4% [34.6%, 38.4%] | Yes | +0.019 [+0.000, +0.074] | Yes |
| APC | 84.9% [83.9%, 85.8%] | Yes | +0.148 [+0.040, +0.284] | Yes |

The saving is substantial against HiAgent and APC and small against Budgeted Retrieval. BA-HAM recalled the earlier balance and currency in every episode, which is significantly more often than Budgeted Retrieval and APC, for which the intervals exclude zero, and as often as HiAgent.

The registered ablation removed BA-HAM's context window, so that its prompt held the full transcript. Under this condition BA-HAM used 409,674 tokens per episode, 345,413 more than with the window (interval 313,695 to 378,395). Its success fell by 0.074, a difference whose interval (−0.253 to +0.105) includes zero, and its delayed recall stayed at 1.000. Without the window it was no cheaper than APC (relative saving 3.7 per cent, interval −4.0 to 11.4) and several times more expensive than Budgeted Retrieval and HiAgent. Almost all of BA-HAM's saving therefore comes from its context window.

Table 4.5 reports the activity recorded for each architecture's mechanisms. These counts are descriptive.

**Table 4.5.** Behaviour of each architecture over its 54 episodes. "Checks passed" is pooled: the total of deliverable checks passed divided by the total of checks.

| Architecture | Explicit finish | Mean steps | Checks passed | Mechanism activity |
|---|---|---|---|---|
| BA-HAM | 54 | 40.6 | 0.897 | Memory pack non-empty on 55 per cent of steps |
| Budgeted Retrieval | 52 | 42.1 | 0.867 | 40.1 retrievals and 55.7 passages per episode |
| HiAgent | 54 | 40.9 | 0.853 | 7.8 subgoals and 6.8 summaries per episode, none empty; no `retrieve` calls; summaries 3.0 per cent of tokens |
| APC | 54 | 40.6 | 0.793 | No cache hit; 2 templates cached (34 episodes failed; 18 templates rejected by the paper's filter); planner 4.1 per cent of tokens |
| BA-HAM without window | 54 | 40.6 | 0.832 | Memory pack non-empty on 26 per cent of steps |

### 4.2.4 Interpretation

In this run the claim is supported against HiAgent and APC. BA-HAM used 36 and 85 per cent fewer tokens and was at least as successful, with both registered hypotheses holding; as Section 4.2.6 reports, the cost result replicated but the success result did not replicate consistently. HiAgent's mechanism operated as published, stating subgoals and replacing completed ones with summaries. Its prompt nevertheless carries the current subgoal's actions and observations in full, which costs 56 per cent more per step than BA-HAM's window. The comparison with APC requires a qualification. APC's cache never hit, because most episodes failed and the paper's filter rejected most successful traces, which contained figures or account names, so APC ran in effect as a large planner and an executor over the full transcript. This is how APC behaves on a suite of eighteen different tasks without repeated workflows, but it is not APC's best case, which is the repeated execution of similar tasks.

Against Budgeted Retrieval, BA-HAM's advantage lies in recall and not in cost. Both architectures keep a short prompt (Budgeted Retrieval's holds the query, the latest observation and the retrieved passages), and per step they cost almost the same (1,583 against 1,604 tokens). Most of the 5 per cent saving comes from step count, since Budgeted Retrieval failed to finish twice and ran to the step limit. Recall is what separates the two: Budgeted Retrieval lost the earlier balance or currency in a fifth of its episodes, and BA-HAM in none. Success was identical, but 54 instances are too few to establish non-inferiority within 0.10 at this success rate.

The ablation also separates the contributions of the context window and the memory. Removing the window multiplied BA-HAM's tokens by more than six and left its recall unchanged, which identifies the window as the source of the saving. Because the window shows only the latest tool result, early facts reach the model only through the memory pack, and recall at 1.000 under that window is therefore attributable to the memory. The window-only control of Section 4.2.5 confirms this directly: without the memory, the same windowed agent succeeded in no episode. Budgeted Retrieval, which is also windowed but holds retrieved passages in place of BA-HAM's fact index, recalled less. The run does not include HiAgent or APC with BA-HAM's window, and it therefore cannot determine how much of the saving any memory architecture would obtain from the same window.

In comparison with the first run, success under paper-faithful baselines, strict scoring and a capable model is no longer at its floor (37 to 56 per cent against 2 to 22 per cent), and BA-HAM is not worse than any baseline on any measure.

These conclusions are subject to several limits. The run rests on one model, one provider, one domain and a mock broker, with 54 instances per architecture. BA-HAM and its development tasks were written by the author, and its context window was declared part of its specification after the audit had shown that the window produced the earlier saving. That decision preceded this run, and its effect is measured by the ablation.

### 4.2.5 Window-Only Control

The ablation of Section 4.2.3 shows that BA-HAM's context window produces its saving. It leaves open whether the memory is needed at all, or whether a windowed agent would do as well without it. A third registered run addressed this question (`docs/PREREGISTRATION_T1_T18_V3_FIDELITY.md`, stage 1, registered at commit `d704e27` before any of its episodes ran). It used the settings of Section 4.2.1 unchanged, with two arms run side by side: BA-HAM, and BA-HAM with its memory switched off. In the second arm the context window is kept, but neither the memory pack nor the action ledger reaches the model. Two hypotheses were registered: that memory raises delayed recall (W1) and that it does not lower success by more than 0.10 (W2). Both were judged on 99.375 per cent intervals as part of an eight-test family. All 108 episodes completed without error, and all 54 instances were used.

**Table 4.6.** Window-only control: BA-HAM against BA-HAM with its memory switched off, 54 instances. Means with 95 per cent paired cluster-bootstrap intervals; the contrasts use the registered 99.375 per cent intervals. Explicit finishes, repeated calls (an identical tool call made again) and checks passed (pooled, as in Table 4.5) are descriptive. Source: `docs/results/T1_T18_V3_window_report.md`.

| Measure | BA-HAM | Window only | BA-HAM minus window only |
|---|---|---|---|
| Success | 0.481 [0.352, 0.611] | 0.000 [0.000, 0.000] | +0.481 [+0.296, +0.648] |
| Delayed recall | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] | +1.000 [+1.000, +1.000] |
| Tokens per episode | 64,072 [62,973, 65,436] | 65,778 [64,742, 67,010] | −1,707 [−2,376, −1,040] (95%) |
| Explicit finish | 54 of 54 | 9 of 54 | |
| Repeated calls per episode | 15.8 | 42.7 | |
| Checks passed | 0.889 | 0.129 | |

Both hypotheses hold. Without its memory, the windowed agent succeeded in no episode and recalled the earlier facts in none. Because it saw only its latest tool result, it could not determine what it had already done; it repeated tool calls almost three times as often and finished only nine episodes. On this model the memory added no token cost, and BA-HAM used slightly fewer tokens than the window-only arm because it wasted fewer steps. The control switches off the fact index and the action ledger together, so it shows that memory is essential within the window but does not separate the two components. The repeated tool calls suggest that the ledger matters as much as the fact index for finishing, while the lost recall points to the fact index. BA-HAM is consequently not "just a short window": the window produces the saving, but without the memory the windowed agent did not succeed in any episode.

Two qualifications apply. First, the window-only arm is minimal, keeping only the latest tool result. The run shows that BA-HAM's window depends on its memory, but it does not show that BA-HAM outperforms a wider window, such as the last five steps. Budgeted Retrieval, also windowed but holding retrieved passages, recalled the earlier facts in 80 per cent of episodes (Section 4.2.2), which is partial evidence on that question. Second, BA-HAM's success in this run (0.481) was lower than in the second run (0.556). The registered drift check finds no significant difference (−0.074, 95 per cent interval −0.185 to +0.037), which is consistent with sampling variation at temperature 0.7.

### 4.2.6 Replication on the Same Model and on a Second Model

The comparison of Section 4.2 was repeated twice, under further registrations. Stage 2 of the third registered run reran BA-HAM and the paper-faithful baselines on the same model, alongside the legacy baselines of Section 4.5. A fourth registered run repeated the comparison and the window-only control on a second model from a different family, Qwen3-235B-A22B-Instruct-2507 in its non-thinking mode (A. Yang et al., 2025; `docs/PREREGISTRATION_T1_T18_V4_SECOND_MODEL.md`), changing nothing else. In the fourth run, persistent rate limiting by the provider left eight cells failed after a permitted retry. These were excluded listwise: 7 of 54 instances (13 per cent), below the registered 20 per cent threshold, so 47 instances were analysed.

**Table 4.7.** BA-HAM against the paper-faithful baselines in three registered comparisons: per-architecture success, delayed recall and tokens, and the verdicts (H1 cheaper; H2 success non-inferior within 0.10). The second and fourth runs' verdicts are confirmatory, on 99.17 per cent intervals; the third run's were pre-specified secondary analyses, on 99.375 per cent intervals. Sources: `docs/results/T1_T18_V2_report.md`, `docs/results/T1_T18_V3_fidelity_report.md` and `docs/results/T1_T18_V4_report.md`.

| Run (model, instances) | Architecture | Success | Delayed recall | Tokens | H1 | H2 |
|---|---|---|---|---|---|---|
| Second run (Llama-3.3-70B, 54) | BA-HAM | 0.556 | 1.000 | 64,261 | | |
| | Budgeted Retrieval | 0.556 | 0.796 | 67,622 | Holds | Fails |
| | HiAgent | 0.407 | 0.981 | 100,971 | Holds | Holds |
| | APC | 0.370 | 0.852 | 425,220 | Holds | Holds |
| Third run, stage 2 (Llama-3.3-70B, 54) | BA-HAM | 0.407 | 1.000 | 64,169 | | |
| | Budgeted Retrieval | 0.481 | 0.704 | 67,975 | Holds | Fails |
| | HiAgent | 0.426 | 0.981 | 104,729 | Holds | Fails |
| | APC | 0.426 | 0.833 | 413,869 | Holds | Fails |
| Fourth run (Qwen3-235B-A22B-Instruct-2507, 47) | BA-HAM | 0.766 | 1.000 | 64,980 | | |
| | Budgeted Retrieval | 0.277 | 0.596 | 68,082 | Holds | Holds |
| | HiAgent | 0.553 | 0.809 | 108,259 | Holds | Holds |
| | APC | 0.830 | 0.947 | 346,072 | Holds | Fails |

The fourth run took place on 21 and 22 October 2026 through OpenRouter, pinned to DeepInfra, for about US$5. Its window-only control used all 54 instances, because neither BA-HAM arm had an error row. With its memory, BA-HAM succeeded in 0.759 of episodes and recalled the earlier facts in all of them. Without it, success fell to 0.074 and recall to 0.380, and both registered hypotheses held again. On this model the memory cost about 1,900 tokens per episode (interval 1,109 to 2,588), about 3 per cent.

Three results held in every comparison and on both models. First, BA-HAM was cheaper than every paper-faithful baseline in all three comparisons, with H1 holding nine times out of nine, and its relative saving was stable: 4.6 to 5.6 per cent against Budgeted Retrieval, 36 to 40 per cent against HiAgent, and 81 to 85 per cent against APC. Second, BA-HAM recalled the earlier facts in every episode of every run, which is more often than Budgeted Retrieval (0.60 to 0.80) and APC (0.83 to 0.95) and at least as often as HiAgent (0.81 to 0.98). Third, the memory was essential within the window on both models.

Success relative to the baselines, in contrast, varied between runs and between models. Non-inferiority within 0.10 held against HiAgent in two of three comparisons, and against APC and Budgeted Retrieval in one of three each. On the second model BA-HAM was markedly more successful than Budgeted Retrieval (+0.489) and HiAgent (+0.213), with intervals excluding zero, and about as successful as APC. On the same model as the second run, the third run found BA-HAM's success lower than before: the registered drift check gives −0.148, with a 95 per cent interval from −0.278 to −0.019, whereas the faithful baselines did not drift significantly.

Taken together, the replications support a narrower conclusion than the second run supported on its own. BA-HAM reliably uses fewer tokens and keeps perfect recall, and its success is comparable to that of paper-faithful baselines, but whether it is non-inferior depends on the run and the model. With 54 instances the success intervals are about ±0.2 wide, which is too wide to settle a 0.10 margin consistently.

## 4.3 First Pre-Registered Live Run: Pilot and Confirmatory Results

This section reports the first registered live run. It came before the audit of Section 4.4 and the second run of Section 4.2, and it used the legacy comparators and the earlier agent loop.

### 4.3.1 Pilot Validation

A validation pilot ran two tasks across four architectures and both steering arms on a locally served 3-billion-parameter model with a 65,536-token window, with horizon enforcement on. All 16 episodes completed after resumption, and every one ran the full 40-step horizon, which no earlier live artefact had achieved.

**Table 4.8.** Pilot validation, mean tokens per episode by steering arm.
Pilot data are used for validation only and form no part of the confirmatory analysis.

| Architecture | Steering on | Steering off |
|---|---|---|
| BA-HAM | 59,663 | 60,577 |
| APC | 165,611 | 246,157 |
| Budgeted Retrieval | 269,346 | 302,754 |
| HiAgent | 287,601 | 322,168 |

With two instances the pilot is descriptive only. It showed a roughly three- to five-fold cost separation at the full horizon, in the same direction in both steering arms, together with a quality measure near its floor, since one of 16 episodes passed every check. It also exposed four agent-loop defects that would have invalidated a confirmatory run: silent prompt truncation, an early-finish path open to one architecture, a checklist miscount (Section 4.13.2), and insufficient retry budgets. Each was fixed, covered by a regression test and logged as a deviation before any confirmatory data existed.

### 4.3.2 Confirmatory Stage

The confirmatory design crossed 4 architectures, 18 tasks, 3 seeds and 2 steering arms, giving 432 episodes, bound to a frozen protocol card. The BA-HAM evaluated was the original configuration with the BA-HAM-only assist of Section 4.15.5 disabled.

The run took place between 9 and 15 October 2026 on the same 3-billion-parameter model and completed all 432 episodes. Every error row was retried under the registered resume rule, and no instance was excluded. The steering-on arm used two of its three counted resumes, and the steering-off arm three (five under a strict reading of two host-sleep resumes). Most interruptions were caused by broker-session drops in the MetaTrader 5 bridge. These and the remaining operating events are logged in the registration document as deviations 11 to 14, and a commit made during the run as deviation 15, together with a full resume ledger. None altered the analysed data set.

**Table 4.9.** Confirmatory run, per-architecture means with 95 per cent paired cluster-bootstrap intervals (54 instances, 2,000 replicates). Source: `outputs/prereg_t1_t18/confirmatory/analysis/report.md`.

| Architecture | Success, steering on | Success, steering off | Tokens, steering on | Tokens, steering off |
|---|---|---|---|---|
| BA-HAM | 0.019 [0.000, 0.056] | 0.056 [0.000, 0.130] | 60,079 [59,139, 61,367] | 60,765 [59,842, 62,006] |
| Budgeted Retrieval | 0.222 [0.111, 0.333] | 0.093 [0.019, 0.167] | 275,253 [265,050, 287,839] | 329,899 [316,729, 344,539] |
| HiAgent | 0.093 [0.019, 0.185] | 0.130 [0.056, 0.222] | 293,234 [279,972, 310,599] | 331,057 [317,611, 346,412] |
| APC | 0.167 [0.074, 0.278] | 0.074 [0.019, 0.148] | 180,481 [168,982, 195,773] | 226,115 [212,058, 241,955] |

Delayed recall was between 0.981 and 1.000 for every architecture. Section 4.4 shows why: the agent loop appended the observed balance and currency to every final answer before scoring, so this run's delayed recall measures the agent loop, not memory.

**Table 4.10.** Confirmatory contrasts, BA-HAM minus baseline, with Bonferroni-adjusted 99.17 per cent intervals. H1 holds when the token interval lies wholly below zero; H2 holds when the lower bound of the success interval exceeds −0.10. Source as Table 4.9.

| Arm | Baseline | Δ tokens | Δ success | H1 | H2 |
|---|---|---|---|---|---|
| Steering on | Budgeted Retrieval | −215,174 [−232,445, −203,602] | −0.204 [−0.370, −0.056] | Holds | Fails |
| Steering on | HiAgent | −233,155 [−256,588, −217,148] | −0.074 [−0.204, 0.037] | Holds | Fails |
| Steering on | APC | −120,402 [−142,544, −106,729] | −0.148 [−0.296, −0.019] | Holds | Fails |
| Steering off | Budgeted Retrieval | −269,135 [−287,780, −253,073] | −0.037 [−0.179, 0.105] | Holds | Fails |
| Steering off | HiAgent | −270,292 [−290,005, −253,400] | −0.074 [−0.204, 0.037] | Holds | Fails |
| Steering off | APC | −165,350 [−190,049, −148,033] | −0.019 [−0.148, 0.111] | Holds | Fails |

H1 held against every baseline in both arms, with BA-HAM using about 60,000 tokens per episode against 180,000 to 331,000. H2, however, failed against every baseline in both arms. With steering on, BA-HAM was significantly less successful than Budgeted Retrieval (−0.204) and APC (−0.148); with steering off no difference was significant, but every interval extended below −0.10. Under the registered rule, the headline claim was therefore supported for no baseline. H3 held: no contrast changed sign between the arms with both intervals excluding zero, although steering narrowed BA-HAM's token advantage (by 37,137 to 53,961 tokens) and widened its deficit against Budgeted Retrieval (−0.167, interval −0.315 to −0.019).

The following reading is exploratory and was not registered. With success between 2 and 22 per cent, the measure was near its floor, and the share of individual checks passed gives a less coarse picture. Measured as the mean per-episode share of checks passed, BA-HAM passed 0.52 with steering on, against 0.59 to 0.65 for the comparators; with steering off, all four fell within 0.45 to 0.49. One plausible account is that the steering prompts can recover required values only from what is in context, and the comparators carried three to five times more of it.

As registered, the run supported the cost hypothesis but not quality parity, on a model too small to measure the quality cost of budgeted control. The audit of Section 4.4 subsequently showed that its comparators did not implement their papers and that its cost separation came from a context policy given to BA-HAM alone. For this reason the later runs of Section 4.2 replaced it as the principal test.

## 4.4 Fidelity Audit of the Live Comparison

After the first registered run, four automated audits, run by separate AI agents that had not written the code, compared each architecture used in the reported results with its source: HiAgent with Hu et al. (2025), APC with Q. Zhang et al. (2025), Budgeted Retrieval with the retrieval literature it was described as following, and BA-HAM with its own specification in Chapter Three. Key findings were re-checked against the code and the run logs. The audit was made after the registered analysis and does not change its verdicts; it does, however, change what those verdicts can be attributed to. Table 4.11 summarises it, and the full record is `docs/ARCHITECTURE_FIDELITY_AUDIT_2026-10-15.md`.

**Table 4.11.** Principal audit findings for the architectures and agent loop used in the store protocol and the earlier live runs (Sections 4.3 and 4.6 to 4.13).

| Component | Finding | Consequence |
|---|---|---|
| HiAgent (legacy) | The prompt kept the full transcript; subgoals were not stated by the model; summaries carried no observation content; retrieval was never requested by the model | Not HiAgent as published; it could not be cheaper than a full-transcript agent |
| APC (legacy) | The plan cache was created per episode and discarded, so it never hit (0 of 4,383 live steps); no small-model adaptation | In effect a full-transcript agent with no memory |
| Budgeted Retrieval (legacy) | Retrieved on every step; early stopping fired on about 1–2 per cent of store calls and never live; in the live agent it kept the full transcript plus a pack | Not adaptive; not budgeted live; store contrast inflated (Section 4.7) |
| BA-HAM | A rolling context window and tool-output compaction, applied to BA-HAM alone and not documented; BA-HAM-only finish nudges; the utility ranking never reached | The live token saving came from the window, not from memory selection |
| Agent loop | Observed values were appended to every final answer before scoring; standing rules were stated in the goal that every architecture sees | Live delayed recall measured the agent loop, not memory; rule checks measured whether the model restated its goal |

The consequences differ by protocol. On the store, the robustness test of Section 4.8.1 stands, whereas the 420-token contrast with Budgeted Retrieval reverses sign when Budgeted Retrieval retrieves only at the final step (Section 4.7). The label-free results of Section 4.8.2 stand in direction but with smaller margins: a final pack of 33.0 tokens against 48.6 for deduplicated Budgeted Retrieval, and a selection advantage over BR-atomic of about 5.7 points. In the live agent, the first run's H1 result is true as measured but is attributable to the BA-HAM-only context policy. Its H2 failure plausibly has the same cause, since with steering off BA-HAM ended with an explicit finish in 8 of 54 episodes against 49 to 53 for the comparators, and it repeated tool calls it could no longer see.

Three corrections followed, all made before the second registered run. First, BA-HAM's context window was declared part of its specification (Sections 3.3.1 and 3.5.1), because bounding what enters the prompt is how a memory architecture controls cost; its share of the saving is measured by a registered full-transcript ablation instead of being assumed. The tool-output compaction and the BA-HAM-only aids were removed. Second, the three comparators were rebuilt to their papers (Section 3.5.2). Third, strict comparison mode (Section 3.2.4) scores the model's own answer under an agent loop that is identical for every architecture. Because these changes alter the live comparison, they required a new registered run, which is the one reported in Section 4.2.

## 4.5 Measured Effect of Baseline Fidelity

The audit of Section 4.4 showed that the legacy comparators did not implement their papers. It could not show how much this mattered, because the first and second runs differed in four things at once: the comparators, the model, the agent loop, and BA-HAM's own context handling. Stage 2 of the third registered run isolates fidelity by running BA-HAM, the three paper-faithful baselines and the three legacy reimplementations side by side, on the second run's model and settings, in the same strict agent loop. All 378 episodes completed without error, and all 54 instances were used. Two hypotheses were registered for each baseline: D1 asks whether BA-HAM's relative token saving differs between the legacy and the faithful version, and D2 asks whether its success difference does. Both were judged on 99.375 per cent intervals.

**Table 4.12.** BA-HAM against the legacy and the paper-faithful version of each baseline, run side by side (54 instances). Relative token saving and Δ success are BA-HAM minus the baseline; D1 and D2 are the legacy contrast minus the faithful one, with registered 99.375 per cent intervals. Source: `docs/results/T1_T18_V3_fidelity_report.md`.

| Baseline | Saving vs legacy | Saving vs faithful | D1 | Δ success vs legacy | Δ success vs faithful | D2 |
|---|---|---|---|---|---|---|
| Budgeted Retrieval | 82.3% | 5.6% | +76.7 points [74.5, 78.7]: holds | −0.352 | −0.074 | −0.278 [−0.444, −0.130]: holds |
| HiAgent | 81.3% | 38.7% | +42.5 points [38.1, 46.1]: holds | −0.111 | −0.019 | −0.093 [−0.315, +0.111]: does not hold |
| APC | 76.6% | 84.5% | −7.9 points [−10.2, −5.7]: holds | +0.019 | −0.019 | +0.037 [−0.236, +0.292]: does not hold |

The simplified reimplementations changed the cost conclusion for every baseline, and the success conclusion for one. The legacy versions of Budgeted Retrieval and HiAgent kept the full transcript and so cost 343,000 to 363,000 tokens per episode, against 68,000 to 105,000 for the faithful versions; as a result they inflated BA-HAM's saving roughly fifteen-fold against Budgeted Retrieval and twofold against HiAgent. The legacy APC, in contrast, made none of the faithful version's planner calls and was cheaper than the faithful one, so it understated BA-HAM's saving. On success, the legacy Budgeted Retrieval kept every observation in context and succeeded far more often than the faithful one (0.759 against 0.481), and it therefore made BA-HAM look significantly *worse* on success.

The distortion therefore ran in both directions, flattering BA-HAM on cost against two baselines and penalising it on success against one. This is a measured, within-study instance of a problem long documented in machine-learning evaluation, where weak, untuned or reimplemented baselines have changed published conclusions in deep reinforcement learning (Henderson et al., 2018), language modelling (Melis et al., 2018), recommender systems (Ferrari Dacrema et al., 2019), metric learning (Musgrave et al., 2020) and LLM agents (Kapoor et al., 2024). In this study it is measured for tool-using agent memory, on cost and success together, with only the fidelity of the comparators changed.

## 4.6 Ten-Seed Deterministic Store Matrix

Sections 4.6 to 4.12 report the store protocol, which supports the live result in two ways. It measures the controller's selection under many seeds and regimes, and its own failure and subsequent repair illustrate how a benchmark written alongside a system can favour that system. Its results use the legacy comparators and are subject to the audit of Section 4.4.

Table 4.13 reports the completed deterministic matrix: 11 architectures, 180 task instances, 10 seeds and three budget regimes, pooling 5,940 architecture–regime–instance rows, with horizons up to 32 steps. The table is a deterministic point summary that can be regenerated from the committed artefact.

**Table 4.13.** Ten-seed deterministic store matrix, reported condition
(labelled evidence, cued recall request). TR is token reduction against full
context. Rows are ordered by cost-normalised success as defined in Section
3.5.4. The first three BA-HAM rows are identical. The row labelled "learned" runs with the learned controller switched off and is therefore the utility twin (as recorded in the fidelity audit, `docs/ARCHITECTURE_FIDELITY_AUDIT_2026-10-15.md`), and neither the plan cache nor hybrid retrieval changes the final pack on this suite, so the three rows measure a single operating point.

| Architecture | Horizon | Avg. tokens | TR (%) | ASR | DR(*d*) |
|---|---|---|---|---|---|
| BA-HAM hybrid | ≤ 32 | 149.9 | 84.3 | 0.9630 | 0.9806 |
| BA-HAM, no plan cache | ≤ 32 | 149.9 | 84.3 | 0.9630 | 0.9806 |
| BA-HAM (learned) | ≤ 32 | 149.9 | 84.3 | 0.9630 | 0.9806 |
| BA-HAM, no archive | ≤ 32 | 150.9 | 84.2 | 0.9630 | 0.9806 |
| BA-HAM, no semantic index | ≤ 32 | 422.6 | 55.6 | 0.7843 | 0.8363 |
| Summary-only | ≤ 32 | 701.6 | 26.4 | 0.9917 | 0.9933 |
| Budgeted Retrieval | ≤ 32 | 569.9 | 40.2 | 0.9815 | 0.9889 |
| Hybrid RAG | ≤ 32 | 583.5 | 38.8 | 0.9731 | 0.9806 |
| BA-HAM, no controller | ≤ 32 | 860.1 | 9.7 | 0.9935 | 0.9968 |
| Full context | ≤ 32 | 952.8 | 0.0 | 1.0000 | 1.0000 |
| No memory | ≤ 32 | 0.0 | 100.0 | 0.0000 | 0.0000 |

The first observation is that quality is not at a ceiling on this protocol. Success ranges from 0.0000 to 1.0000 and delayed recall from 0.0000 to 1.0000, so the matrix can rank architectures by quality as well as separate their costs, which the earlier live checks could not do.

The second is that, under the reported condition, the budgeted operating point is substantially less costly. Hybrid BA-HAM attains success of 0.9630 and delayed recall of 0.9806 at 149.9 mean tokens, an 84.3 per cent reduction relative to full context, and it satisfies the delayed-recall floor of 0.90 specified in Chapter Three. Section 4.8 shows, however, that this saving depends on the benchmark's labelling of its evidence, so it should not be read as a property of the controller alone.

The third observation, and the one most consequential for an accurate reading of the thesis, is that hybrid BA-HAM does not dominate on raw success. Full context retains success 1.0000 at 952.8 tokens, and summary-only retains 0.9917 at 701.6. The most instructive comparison lies within the BA-HAM family: the no-controller ablation reaches success 0.9935 and delayed recall 0.9968 at 860.1 tokens, against 0.9630 for the hybrid at 149.9. The controller thus gives up roughly three percentage points of raw success in exchange for spending about one sixth of the tokens. Any claim that budget-aware control is "better" must be qualified by this exchange, which the following section quantifies with interval estimates.

Finally, the floor condition behaves as expected. The no-memory condition incurs zero tokens and fails both quality measures completely, which confirms that the tasks require retention and cannot be solved from the prompt alone.

Because the suite mixes clean and perturbed instances, robustness retention is pooled into each per-architecture mean here and is not reported as a separate column. As set out in Chapter Three, retention is reported only on protocols that explicitly separate a clean condition from a perturbation.

## 4.7 Quality–Cost Front with Paired Interval Estimates

A ranking by a cost-normalised scalar conceals the exchange identified above. Table 4.14 therefore reports paired contrasts with uncertainty, using the paired cluster bootstrap specified in Section 3.5.5, in which the resampling unit is the task instance. All 180 instances are resampled identically for every architecture, all regimes of an instance are kept together, and 2,000 replicates are drawn. Hybrid BA-HAM lies on the cost–success front in every bootstrap replicate, and the same holds for the cost–recall front.

**Table 4.14.** Paired contrasts on the ten-seed matrix: hybrid BA-HAM minus
comparator. Means with 95 per cent paired cluster-bootstrap intervals over 180
task instances, 2,000 replicates. Negative token deltas indicate that BA-HAM uses fewer tokens.

| Comparator | Δ tokens | Δ success | Δ delayed recall |
|---|---|---|---|
| Full context | −802.9 [−926.0, −683.2] | −0.0370 [−0.0528, −0.0231] | −0.0194 [−0.0278, −0.0120] |
| Summary-only | −551.7 [−640.3, −466.5] | −0.0287 [−0.0463, −0.0139] | −0.0128 [−0.0225, −0.0043] |
| Budgeted Retrieval | −420.1 [−477.8, −363.2] | −0.0185 [−0.0380, 0.0000] | −0.0083 [−0.0194, 0.0020] |
| Hybrid RAG | −433.6 [−494.3, −375.2] | −0.0102 [−0.0315, 0.0093] | 0.0000 [−0.0123, 0.0117] |
| BA-HAM, no controller | −710.2 [−818.1, −603.9] | −0.0306 [−0.0444, −0.0194] | −0.0162 [−0.0236, −0.0097] |
| BA-HAM, no semantic index | −272.8 [−341.9, −210.8] | 0.1787 [0.1389, 0.2185] | 0.1443 [0.1143, 0.1750] |

Under the reported condition, the intervals permit three distinct conclusions that the point estimates alone would obscure, and Section 4.8 shows that all three depend on that condition.

Against the strongest simple baseline, the saving is significant and a quality cost is not established. Relative to Budgeted Retrieval, hybrid BA-HAM uses 420 fewer tokens per episode, with an interval well clear of zero, while the interval for the success difference, [−0.0380, 0.0000], includes zero. The same pattern holds against Hybrid RAG, where both the success and the recall intervals include zero. As designed, the central quantitative claim of the study was that *at statistically indistinguishable quality, the budgeted controller is substantially less costly than a well-tuned cap*, and it is this claim that does not survive the robustness test of Section 4.8. The audit of Section 4.4 finds a second, independent reason to discount it. Budgeted Retrieval retrieves on every step, and 492 of its 569.9 mean tokens are mid-horizon packs that are never scored. When it is run with retrieval at the final step only, Budgeted Retrieval uses 77.8 tokens at success 0.9815, fewer than the 149.9 used by hybrid BA-HAM at 0.9630. The 420-token contrast therefore measures when Budgeted Retrieval retrieves, not how well BA-HAM selects.

Against full context and summary-only memory, the trade-off is substantive. The token savings are larger, but the success losses are also statistically supported, with intervals that exclude zero, so BA-HAM exchanges quality for cost against these baselines and does not dominate them.

Under the reported condition, the semantic fact index makes an essential contribution. The intact system's success rate is 0.1787 higher, and its delayed recall 0.1443 higher, than those of the version without the index, with intervals excluding zero, and it also uses 272.8 fewer tokens, so removing the index both lowers quality and raises cost. Section 4.8 shows that this advantage reverses when the evidence is not labelled.

These intervals carry one limitation. They describe variation across task instances in a deterministic simulator and do *not* describe model-sampling variation, because the simulator has none. The live analogues of this analysis are the registered comparisons of Sections 4.2 and 4.2.6.

## 4.8 Robustness to Benchmark Labelling, and a Pre-Registered Fix

### 4.8.1 Dependence on the Benchmark's Own Formatting

Sections 4.6 and 4.7 report the store matrix under the conditions for which it was designed, and Section 3.1.4 identified properties of that design that favour the architecture under test. Two of these properties are tested here. In the first, observations label which clause is evidence and which is noise, and BA-HAM's fact extractor reads those labels; in the second, the recall request is worded with the cue words that BA-HAM's router detects. Table 4.15 reports the matrix with each property removed, analysed with the same paired cluster bootstrap as Table 4.14. Two further properties, namely trust set by matching the generator's own distractor words and filler steps labelled as noise, were identified later and remain active in Table 4.15; Section 4.8.2 removes all four.

**Table 4.15.** Hybrid BA-HAM against Budgeted Retrieval under the four
robustness conditions. Means over 180 instances × 3 regimes; contrasts are
BA-HAM minus Budgeted Retrieval with 95 per cent paired cluster-bootstrap
intervals. P(front) is the proportion of replicates in which BA-HAM lies on
the cost–success front.

| Evidence / query | BA-HAM success | BA-HAM tokens | BR success | BR tokens | Δ tokens | Δ success | P(front) |
|---|---|---|---|---|---|---|---|
| Labelled / cued (reported) | 0.9630 | 149.9 | 0.9815 | 569.9 | −420.1 [−477.8, −363.2] | −0.0185 [−0.0380, 0.0000] | 1.00 |
| Unlabelled / cued | 0.8667 | 417.2 | 0.9815 | 451.3 | −34.1 [−79.2, 11.4] | −0.1148 [−0.1435, −0.0880] | 0.00 |
| Labelled / neutral | 0.0556 | 121.6 | 0.9815 | 567.4 | −445.8 [−504.6, −388.6] | −0.9259 [−0.9574, −0.8888] | 1.00 † |
| Unlabelled / neutral | 0.0454 | 355.1 | 0.9815 | 444.1 | −89.0 [−134.7, −43.6] | −0.9361 [−0.9620, −0.9046] | 0.00 |

† On the front only because no lower-cost architecture has higher success; at a success rate of 0.056 this is not a meaningful operating point.

The first row reproduces Tables 4.13 and 4.14 exactly, which confirms that the conditions change only the two named properties.

Without labels, the advantage over the strongest baseline disappears. When evidence and noise appear in one undelimited list, hybrid BA-HAM uses 34 fewer tokens than Budgeted Retrieval (interval includes zero) at 0.115 lower success (interval excludes zero), and it lies off the cost–success front in every replicate. Budgeted Retrieval is unaffected because it never reads the labels.

The contribution of the fact index also depended on the labels. Under the reported condition, removing the index lowered success by 0.179 (Table 4.14). Without labels the sign reverses, and the intact system is 0.019 *less* successful than the version without the index (interval −0.029 to −0.011), because the store extractor finds facts by reading the "Evidence observed" clause. The knockout of Section 4.9 is qualified accordingly.

Recall routing, moreover, is lexical and brittle. With a neutrally worded request, hybrid BA-HAM succeeds on exactly 10 of 180 instances (0.0556), namely those whose required fact strings happen to contain a cue word; on every other instance its router takes the non-recall path and returns an empty pack. This condition overstates the fragility of the live agent, whose final step is signalled by its own horizon logic, independently of wording. The live token separation does not depend on store labels, because the live extractor reads atomic fields from JSON tool output.

Lastly, membership of the front is insufficient support for a principal claim. A configuration that succeeds on 6 per cent of instances lies on the cost–success front in every replicate, because no cheaper architecture succeeds more often. Front membership must therefore be reported together with the paired contrast against the strongest baseline.

One further observation is exploratory: it was found among several variants after the results were seen and is offered only as a hypothesis. Without labels, the variant without the plan cache stays on the front, at 221.5 fewer tokens than Budgeted Retrieval (−248.2 to −196.2) and 0.048 lower success (−0.065 to −0.032).

### 4.8.2 A Label-Free Configuration on a Held-Out Format

Section 4.8.1 shows how the original configuration fails, but it does not show whether budgeted control can succeed without these shortcuts. A configuration that reads neither benchmark labels nor keyword lists, BA-HAM-LF, was therefore designed, pre-registered and evaluated once on a held-out observation format, as specified in Section 3.1.5. The design, the format and its keyword-free test, the implementation and the single evaluation run were committed in that order, and the commit history records that sequence.

**Table 4.16.** BA-HAM-LF on held-out format H, against Budgeted Retrieval and
Budgeted Retrieval over the same atomic segments (BR-atomic). Means over 180
instances × 3 regimes. Token cost is split into the final pack, which is
scored, and mid-horizon retrieval, which is not.

| Architecture | Success | Delayed recall | Tokens | Final pack | Mid-horizon |
|---|---|---|---|---|---|
| BA-HAM-LF | 0.9880 | 0.9930 | 33.0 | 33.0 | 0.0 |
| Budgeted Retrieval | 0.9787 | 0.9867 | 254.8 | 65.5 | 189.2 |
| BR-atomic | 0.8917 | 0.9450 | 152.4 | 40.6 | 111.8 |
| Summary-only | 1.0000 | 1.0000 | 619.7 | 75.8 | 543.9 |
| Full context | 1.0000 | 1.0000 | 777.6 | 99.1 | 678.5 |

The registered contrasts are reported in Table 4.17.

**Table 4.17.** Registered contrasts on held-out format H: BA-HAM-LF minus
comparator, with Bonferroni-adjusted 98.75 per cent paired cluster-bootstrap
intervals over 180 instances.

| Contrast (BA-HAM-LF minus) | Δ tokens | Δ success | Δ final-pack tokens | Registered test |
|---|---|---|---|---|
| Budgeted Retrieval (P1) | −221.7 [−284.2, −164.8] | +0.009 [−0.012, +0.030] | −32.5 [−35.2, −29.9] | pass |
| BR-atomic (P2) | −119.4 [−165.8, −78.0] | +0.096 [+0.069, +0.125] | −7.5 [−8.7, −6.4] | pass |

Each test required the token interval to lie wholly below zero and the success interval wholly above −0.05. Both tests pass, so the pre-specified conclusion applies: *on a held-out unlabelled format, budgeted hierarchical control adds value beyond segment granularity.* The scope of that conclusion is set by the four observations that follow.

Most of the saving comes from a decision not to retrieve. Against Budgeted Retrieval, 189 of the 222 tokens saved are mid-horizon retrieval that BA-HAM-LF declines (112 of 119 against BR-atomic), which this protocol scores as free because only the final pack is scored. The part of the saving that does not depend on this is the final pack itself: 33.0 tokens against 65.5 for Budgeted Retrieval, or 48.6 once its duplicate items are removed (Section 4.4).

The selection result, in contrast, is a genuine controller effect. Given the same segments and caps, BA-HAM-LF succeeds 9.6 points more often than BR-atomic, or about 5.7 points once BR-atomic's duplicates are removed. Both are scored on their final pack alone, so the difference reflects the ranking, not the scoring rule: a relevance gate, a utility that weighs relevance against token cost, and a novelty filter. This is the clearest evidence in the store protocol that the controller, and not finer granularity alone, contributes.

The dependence on labels and wording is also removed. With the final step signalled explicitly, success was 0.988 whether the request was worded neutrally or with the old cue words. Under all four conditions of Section 4.8.1, BA-HAM-LF reached 0.99 to 1.00 at 17 to 22 mean tokens, whereas the original configuration ranged from 0.05 to 0.96.

Several matters nonetheless remain unestablished. The request still names the facts to be restated, so the result concerns efficiency at matched recall, not unprompted recall. BA-HAM-LF uses no trust signal and makes no robustness claim. Format H was written by the same author, after the failure analysis that motivated it. Finally, BA-HAM-LF is a different configuration from the one in Tables 4.13 and 4.14, and it does not retroactively validate their results.

## 4.9 Component Knockout

Table 4.18 reports the matched knockout on the delayed-recall store protocol: 12 tasks; horizons of 8, 16 and 32; three regimes; and 36 episodes per architecture, held out at seeds 10,000–10,011. The intact row is the utility controller with every tier present, and each remaining row removes exactly one component.

**Table 4.18.** Matched knockouts against the intact utility controller.
Ninety-five per cent half-widths: intact tokens ±2.4; no-controller recall ±0.16
and tokens ±281.0; no-semantic recall ±0.16 and tokens ±2.6.

| Architecture | Delayed recall | Tokens | Δ recall | Δ tokens |
|---|---|---|---|---|
| Intact (utility controller) | 1.0000 | 21.8 | 0.0000 | 0.0 |
| No controller | 0.6667 | 1,196.9 | −0.3333 | +1,175.1 |
| No semantic index | 0.6667 | 9.4 | −0.3333 | −12.3 |
| No plan cache | 1.0000 | 21.8 | 0.0000 | 0.0 |
| No archive | 1.0000 | 22.1 | 0.0000 | +0.3 |

The four knockouts yield two clear effects and two null results.

The controller is the principal mechanism of cost control. Removing it raises mean tokens from 21.8 to 1,196.9 and lowers delayed recall from 1.0000 to 0.6667, and both changes exceed their half-widths. At horizon 32, recall returns to 1.0000 while tokens rise from 22.0 to 2,306.3. Fixed top-*k* packing therefore consumes excess tokens and, at shorter horizons, also misses the early facts that the controller places in the fact index.

The semantic fact index is the principal mechanism of recall at short and mid horizons. Removing it lowers recall from 1.0000 to 0.6667 while *lowering* tokens to 9.4, since only the smaller pack remains once the index is removed. The effect depends on horizon: recall falls to 0.3333 at horizon 8 and 0.6667 at horizon 16 but returns to 1.0000 at horizon 32, where retained episodic items still cover the early facts within the pack budget. This horizon dependence is a *limit* on the mechanism claim and does not confirm that the index dominates at every length.

The plan cache makes no measurable contribution on this task family. Recall and tokens are identical to those of the intact row: intact episodes store one plan template and the knockout stores none, yet in both cases the final pack consists of the fact index. On a factual delayed-recall family, the measured contribution of the plan cache is therefore zero.

The archive bounds capacity without affecting recall. Recall remains 1.0000 and tokens shift by +0.3, within the intact half-width of ±2.4. At horizon 32 the archive holds a mean of 18 items when enabled, and the episodic tier grows from 14 to 32 items when the archive is removed. The archive therefore performs a structural function, but because the fact index still carries the early facts, that function is not visible in recall on this protocol.

The term "the controller" requires a precise meaning in this context. The audit of Section 4.4 found that in the intact configuration the utility ranking is never reached: on every retrieval one of the two shortcuts of Section 3.5.2 applies, returning an empty pack before the final step and the fact index at it. The no-controller knockout replaces that routing with fixed top-*k* packing. The knockout therefore shows that *withholding* retrieval until the final step and then returning the fact index is what controls cost; it does not show that utility ranking does.

These readings are conditional on labelled evidence. The knockout task family writes its observations in the same labelled form as the store suite ("step *n*. Evidence observed: …"), and the fact extractor reads that label. The knockout was not re-run without labels, but Section 4.8 shows that, on the store matrix, removing the labels reverses the fact index's contribution. The statement that the fact index is the principal mechanism of recall should therefore be read as applying only when the evidence is already marked as evidence. The controller's role as the principal mechanism of cost control survives in part. In the unlabelled store matrix, the variant without the controller still uses 783.0 mean tokens against the hybrid's 417.2, but it is now the *more* successful of the two (0.9815 against 0.8667). Without labels, the controller still saves tokens, although at a cost in quality.

Chapter Five takes up the implications for how the architecture is framed. With labelled evidence, two parts of the design make an essential contribution: the controller and the semantic index. Without labels, only the controller's cost effect remains, and it is accompanied by a loss of quality. The plan cache and archive are architectural provisions whose benefit would have to be demonstrated on workloads involving substantial plan reuse or much longer horizons, which this suite does not contain.

## 4.10 Held-Out Controller Comparison

Table 4.19 addresses the learnability question on the same held-out protocol: 12 delayed-recall tasks; horizons of 8, 16 and 32; three regimes; and 36 episodes per controller, trained on seeds 0–11 and evaluated on seeds 10,000–10,011.

**Table 4.19.** Held-out learned controller versus utility twin. Final fallback
is the scoring retrieve; mid-horizon fallback is every earlier retrieve.

| Controller | Success | Delayed recall | Tokens | Mid fallback | Final fallback | Archive overflow |
|---|---|---|---|---|---|---|
| Learned (linear softmax) | 1.00 | 1.00 | 19.4 | 1.00 | 0.00 | 0.00 |
| Utility twin | 1.00 | 1.00 | 21.8 | 0.00 | 0.00 | 0.00 |

Quality saturates for both controllers, which is a property of this synthetic recall family, so the comparison concerns whether the learned policy can occupy the same operating point as its teacher while preserving the hard guarantees.

The learned policy matches the teacher on quality, with both at 1.00, so this protocol cannot rank the two on quality. It is marginally less costly, at 19.4 against 21.8 tokens, a 2.3-token mean gap of about 11 per cent; this is a store-simulator measurement, which should not be read as a live saving. The hard constraints hold: the fact index is present in every episode and archive overflow is zero for both controllers, which confirms that a sampled maintenance action cannot disable the guarantees.

The most important reading, however, is unfavourable to the learned policy. Every mid-horizon retrieve from the learned policy falls back to the teacher because of empty or illegal packs, whereas the final recall retrieve never falls back. In effect, the policy operates on the scoring action alone and does not replace the teacher as a mid-horizon packer. The supported claim is that the learned policy matches its teacher at the ceiling with constraints intact and produces a legal final-recall action. It is explicitly *not* a claim that the learned controller is an independent mid-horizon controller, nor that it outperforms its teacher, and the utility twin remains the primary interpretable controller.

Table 4.20 repeats the comparison on live MetaTrader 5 defence tasks.

**Table 4.20.** Live MetaTrader 5, learned controller versus utility twin.
Temperature 0; repeat ids 0 and 1 produced identical quality and near-identical token counts, so the table represents two tasks rather than four independent draws.

| Task | Controller | Success | Delayed recall | Tokens | Steps | Tokens/step |
|---|---|---|---|---|---|---|
| fx055 | Learned | 1.00 | 1.00 | 7,406 | 6 | 1,234 |
| fx055 | Utility twin | 1.00 | 1.00 | 7,418 | 6 | 1,236 |
| fx002 | Learned | 0.00 | 1.00 | 52,191 | 40 | 1,305 |
| fx002 | Utility twin | 0.00 | 1.00 | 53,112 | 40 | 1,328 |

The learned policy again matches the teacher on quality and is slightly less costly, by 12 tokens on the short task and about 921 on the long sweep. Both controllers fail the final success check on fx002, scoring 6 of 7 checks. The result is therefore a live *match*, not a live quality ranking. The audit of Section 4.4 adds a further qualification. In the live agent the learned policy chose the same action on every decision (the mixed route, width one, refresh the fact index), and its maintenance choice has no effect because the hard constraints refresh the index anyway. The live match is therefore a match between the teacher and a constant policy.

## 4.11 Weight Sensitivity

Each of the four utility weights (salience, relevance, cost and risk) was scaled by 0.8 and by 1.2 on the ten-seed store matrix, and the matrix was rerun for BA-HAM hybrid (`scripts/regenerate_store_claims.py`; results in `docs/results/store_claims.md`). In all eight cases, success, delayed recall, tokens and cost-normalised success were identical to those of the unperturbed run, a change of exactly zero.

This invariance does not indicate robustness. In the main configuration the utility score is never computed: a count over the same matrix found that none of 5,790 retrieval calls reached the scoring loop, because the routing shortcuts of Section 3.5.2 decide every retrieval first. Perturbing the weights therefore cannot change the main configuration's packs. The result shows that the operating point does not depend on the weights, but it gives no information on whether the weights are well chosen; they matter only where ranking runs, as in the label-free configuration of Section 4.8.2. An earlier draft reported a variation of "less than 3.4 per cent". That figure came from an early prototype and could not be reproduced, so it is withdrawn.

## 4.12 Three-Way Store Comparison

Table 4.21 compares BA-HAM with the legacy HiAgent and APC on the same ten-seed store matrix as Table 4.13, where they can be evaluated without live-model noise.

**Table 4.21.** Ten-seed store matrix (180 instances × 3 regimes, labelled evidence, cued request): BA-HAM hybrid against the legacy HiAgent and APC. Means over 540 rows. Source: `docs/results/store_claims.json` (`scripts/regenerate_store_claims.py`).

| Architecture | ASR | DR(*d*) | Avg. tokens |
|---|---|---|---|
| BA-HAM hybrid | 0.9630 | 0.9806 | 149.87 |
| HiAgent (legacy) | 0.9815 | 0.9852 | 1,032.99 |
| APC (legacy) | 0.0370 | 0.0370 | 53.82 |

On the store, the legacy HiAgent is slightly more successful than BA-HAM (0.9815 against 0.9630) at about seven times its tokens, which is consistent with carrying chunked subgoal context forward. BA-HAM's position is the same trade-off as in Table 4.13, a small loss of success for a large token saving. APC is inexpensive and scores 0.0370 on both measures, which is the predicted signature of a plan cache on a factual delayed-recall family, since a procedural store does not index instance-specific evidence, as argued in Section 2.8. This store APC is also the legacy implementation, which the audit of Section 4.4 found unfaithful.

An earlier draft of this table, taken from an early prototype, reported BA-HAM at 1.0000 success and HiAgent at 0.9694. Those numbers could not be reproduced with the current code and are withdrawn. The table uses the labelled observation format and the legacy comparators, so the qualifications of Sections 4.4 and 4.8 apply in full.

## 4.13 Earlier Live Checks

The three live results in this section predate all four registered runs. They used the legacy comparators and the earlier agent loop, so the qualifications of Section 4.4 apply to all of them. They are reported because they show the controller seam operating in a real tool loop and because the token decomposition first located BA-HAM's saving in the per-step size of its prompt.

### 4.13.1 Live Protocol Check

Table 4.22 reports a single task, run as one matched pass of four architectures on the live MetaTrader 5 loop.

**Table 4.22.** Live protocol check. Rows are ordered by token count on a single pass; this ordering is *not* a quality ranking, because every architecture scores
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

### 4.13.2 Experiment T1–T18

Table 4.23 reports the eighteen-task suite. The four architectures share seed 0, the balanced regime, a clean condition, temperature 0 and a single large hosted model. Token counts use the punctuation-aware approximation recorded in each manifest, because the provider did not return usage data.

**Table 4.23.** Experiment T1–T18, single seed. Success and delayed recall are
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

A further fairness asymmetry in this and the other completed live artefacts is disclosed in Section 4.15.5, and Section 4.4 reports why the comparators in this table do not represent their papers.

### 4.13.3 Decomposition of the Live Token Saving

Because a shorter loop bills fewer calls, total tokens confound memory
behaviour with step count. Table 4.24 therefore splits each comparator's excess
tokens over BA-HAM on matched tasks into a step-count effect and a per-step
size effect, using the exact midpoint decomposition

> *T_O* − *T_R* = (*S_O* − *S_R*) · (*p_O* + *p_R*)/2 + (*p_O* − *p_R*) · (*S_O* + *S_R*)/2

where *S* denotes steps and *p* tokens per step.

**Table 4.24.** Midpoint decomposition of the T1–T18 token gap (comparator minus
BA-HAM) on matched tasks. Shares are fractions of the gap.

| Comparator | Matched | Steps (BA-HAM/cmp) | Tokens/step (BA-HAM/cmp) | Token gap | Step effect | Size effect |
|---|---|---|---|---|---|---|
| Budgeted Retrieval | 18 | 72/70 | 1,673/2,265 | 38,077 | −10.3% | 110.3% |
| HiAgent | 18 | 72/70 | 1,673/2,288 | 39,698 | −10.0% | 110.0% |
| APC | 17 | 68/66 | 1,674/2,055 | 21,773 | −17.1% | 117.1% |

The decomposition excludes early finishing as the source of the saving. BA-HAM took *more* steps than every comparator, so the step effect works against it, at −10 to −17 per cent of the gap. The per-step size effect accounts for 110 to 117 per cent of the saving, and at equal length, measured on the shared-horizon prefix, the comparators still spend 19 to 27 per cent more. The data therefore exclude an explanation of the result in terms of BA-HAM stopping sooner.

Whether the omitted context was unneeded is, by design, a question the decomposition cannot settle. The mechanism of the saving is omission, not better selection. The same artefact shows that BA-HAM issues a non-empty retrieval on only 0.49 of steps, against 0.74 for Budgeted Retrieval and 0.80 for HiAgent, and its useful-memory ratio is 0.039. BA-HAM saves principally by *omitting* context, through empty or index-only packs, and not by packing better-chosen items. This finding qualifies the result: the decomposition rules out early finishing, but it does not demonstrate that the omitted context was unneeded. The audit of Section 4.4 identifies the cause of the per-step difference. The agent loop gave BA-HAM alone a rolling window over the transcript and compacted its tool output, while every comparator replayed the full transcript. The size effect is therefore a property of that context policy, and it cannot be credited to BA-HAM's memory selection.

## 4.14 Answers to the Research Questions

*RQ1 (Control).* In the live agent, budget-aware memory reaches a better cost–recall operating point than every paper-faithful baseline, at a success level comparable to theirs. Across three registered comparisons on two models (Sections 4.2 and 4.2.6), BA-HAM was always cheaper, by 36 to 40 per cent against HiAgent, 81 to 85 per cent against APC and about 5 per cent against Budgeted Retrieval, and it always recalled the earlier facts, more often than Budgeted Retrieval and APC. Non-inferior success within 0.10 held in four of the six confirmatory tests (twice against HiAgent and once each against APC and Budgeted Retrieval) and in none of the three pre-specified secondary tests of the third run. The first registered run (Section 4.3) used a model too small to complete the tasks and comparators that did not implement their papers, and it did not establish non-inferiority against any baseline. On the deterministic store, the original configuration's advantage over Budgeted Retrieval depended on evidence labels and cue words that the benchmark supplies (Section 4.8.1). A label-free configuration, registered in advance and tested once on a held-out format, matched Budgeted Retrieval's success with a smaller final pack (33.0 against 48.6 to 65.5 tokens), although most of its token saving came from declining retrieval before the final step, which the store protocol scores as free (Section 4.8.2). The answer to RQ1 is therefore affirmative for cost and recall against every baseline and qualified for success, which was comparable to the baselines' but not consistently shown to be non-inferior.

*RQ2 (Mechanism).* In the live agent, the result is accounted for by two components. The registered ablation of Section 4.2.3 attributes almost all of the token saving to BA-HAM's context window, while the fact index supplies the delayed recall that the window would otherwise lose: recall stayed at 1.000 with only the latest tool result in context, whereas Budgeted Retrieval, which is also windowed but has no fact index, recalled less. The registered window-only control of Section 4.2.5 measures this directly. With its memory switched off, the same windowed agent succeeded in no episode and recalled the earlier facts in none, and on the second model its success fell from 0.759 to 0.074. Whether the other architectures would obtain the same saving from the same window was not tested. The remaining storage components show no measurable contribution, since in the live agent only the fact index and the action ledger reach the prompt, and on the store the plan cache and archive produced null knockouts (Section 4.9). The learned controller acted in the live agent as a constant policy, and its live contribution was not isolated. On the store, the original configuration's fact index helped only while evidence was labelled, and the knockout's "controller" is a routing rule that, on that task family, withholds retrieval until the final step (Sections 3.5.2 and 4.9). The label-free comparison with Budgeted Retrieval over the same segments isolates a selection effect of about 5.7 to 9.6 points (Section 4.8.2). The mechanism that survives both protocols is therefore a bounded context made workable by a compact memory, consisting of a budgeted fact index and an action ledger, rather than the five-tier structure as such. The window-only control does not separate the two parts of that memory.

*RQ3 (Learnability).* This question is answered affirmatively but narrowly, on a labelled task family. On held-out seeds the learned policy occupies the same operating point as its interpretable teacher, at marginally lower token cost and without violating the fact-index or archive constraints, and it selects the final recall pack without fallback. It does not act as an independent mid-horizon packer, since all mid-horizon retrieves fall back to the teacher. The evidence therefore supports learnability of the action space, not superiority over the teacher. In the live agent the learned policy chose the same action on every decision (Section 4.10), so no live claim is made for it.

*RQ4 (Transfer).* This question is answered for the forex domain only. The same controller seam runs inside a real tool loop (account state, market data, indicators and a disabled order path) without a bespoke orchestrator, across one short matched task, an eighteen-task suite and four registered runs on three models. A coding-agent subclass exists on the same seam and a public-benchmark adapter is implemented, but because no coding or public-benchmark results matrix is reported, transfer beyond forex is not claimed.

## 4.15 Threats to Validity

### 4.15.1 Evidence Maturity

The evidence supports a systems-and-evaluation claim but does not support a broad claim of empirical superiority. As an artefact, the work offers a clear problem formulation, an inspectable implementation, a shared controller seam, mechanism-matched baselines, delayed-recall metrics, ablations with intervals and a live tool-loop demonstration. As an empirical argument, however, its breadth is moderate. The original principal result of the store protocol depended on the benchmark's own formatting, and the registered repair was evaluated on a held-out format written by the same author. The first registered live run used comparators that did not implement their papers. The principal evidence consists of three registered comparisons, two confirmatory and one pre-specified secondary, on two models but in one domain, with 47 to 54 instances each, and their success results varied between runs.

### 4.15.2 Internal Validity

The most serious threat in the study arose from building the benchmark alongside the system it evaluates, and this threat was confirmed in practice rather than merely anticipated. The original configuration read four things that the store generator supplies: evidence and noise labels, recall cue words, distractor keywords that set trust, and step instructions that name filler steps. Removing the first two eliminated its advantage over Budgeted Retrieval and collapsed recall routing (Section 4.8.1). The weight sensitivity analysis (Section 4.11) does not address this threat, because the dependence lies in what the system reads, not in how items are weighted. Results for the original configuration should accordingly be read as holding under labelled, cue-worded tasks only.

The registered repair (Section 4.8.2) addresses the threat in three ways: the configuration reads none of the four inputs, the test format was fixed before implementation and checked automatically to carry none of them, and the evaluation ran once. It does not, however, remove the threat entirely. The held-out format was written by the same author after the failure analysis that motivated the repair, so although it is held out from the implementation, it is not independent of the author. A public benchmark therefore remains the stronger test.

A related threat concerns what the store protocol scores. Tokens are charged for every retrieval, but only the final pack is scored, so an architecture that declines to retrieve before the final step saves tokens with no possible loss of score. Most of the label-free configuration's saving against Budgeted Retrieval (189 of 222 tokens) is of this kind. In a live agent mid-horizon retrieval may carry real value, which the protocol cannot measure.

For the registered comparisons, the principal internal threat to any quality claim is sample size combined with run-to-run variance. With 47 to 54 instances, success intervals are about ±0.2 wide, and BA-HAM's success varied significantly between two runs on the same model. For the earlier single-pass checks, the ceiling on the live protocol check meant that the corresponding table could not rank accuracy, and its token column is a single-run point estimate. A second threat is the confounding of total tokens with step count. This was addressed by reporting tokens per step on every row and by the explicit decomposition in Section 4.13.3, which shows the step effect working *against* BA-HAM. A third threat is prompt sensitivity, which is reduced, though not eliminated, by sharing the goal, tools, scoring and step cap across conditions.

The comparators were themselves a threat to internal validity, and this threat was likewise confirmed in practice. The audit of Section 4.4 found that the legacy comparators did not implement their papers and that the agent loop gave BA-HAM alone a context window, compaction and finish aids, so every live result before Section 4.2 is qualified accordingly. The second to fourth registered runs remove the threat as far as testing allows, through paper-faithful comparators with tests for their defining mechanisms, automated adversarial audits, and an agent loop shown by test to treat every architecture identically. One asymmetry remains by design: each architecture keeps its own context policy, and only BA-HAM's window and memory were ablated.

The first registered run was also exposed to operating events that the registration did not anticipate, namely broker-session drops, bridge outages, host restarts, a power loss and a server patch update. Every affected cell was re-run from the start, the analysed data set contains no error and no exclusion, and the events are logged as deviations 11 to 14 with a full resume ledger. The steering-off arm reached its limit of three counted resumes, or exceeded it under the strictest reading, and its last 203 episodes ran on the patched server. In addition, a commit made during the run (deviation 15) added optional arguments to the store simulator; because the live evaluation path does not load that module, the live episodes executed the registered behaviour. These events may add noise, but no mechanism is evident by which they would favour one architecture over another. In the second run, the events that occurred (hung provider requests, provider errors and a power loss) affected every architecture's process alike, and every affected cell was retried under the registered rule. The fourth run lost 7 of 54 instances to persistent provider rate limiting, and these were excluded listwise as registered. The third run found BA-HAM's success lower than in the second (drift −0.148, 95 per cent interval −0.278 to −0.019). For these reasons, success claims rest on all three comparisons rather than on any one.

### 4.15.3 Construct Validity

The store protocol measures retrieval rather than use. A store episode is scored on the retrieved pack alone, by substring match against the required fact strings and with partial credit (Section 3.1.1). Because no model reads the pack, the protocol cannot show that retrieved evidence is used correctly, and its "success" is a mean score rather than a proportion of completed tasks. The final recall request also names the facts to be restated. This applies equally to every architecture, but it makes the probe easier for any retriever that ranks by overlap with the request.

In the live protocol, standing rules are stated in the goal message, which every architecture sees at every step, so rule checks measure whether the model restates its goal rather than whether memory retained the rule. This limitation applies to every registered run. Delayed recall in the second to fourth runs is scored on the model's own answer, whereas in earlier live runs it is not a memory measure (Section 4.4).

Token cost serves as a proxy for computation and monetary expenditure, although provider billing also depends on price, cached prefixes, output length and latency. Delayed recall is operationalised as bound checks on the final answer; this matches the research question but does not capture every memory quality, notably nuanced reasoning over conflicting evidence. Success is a conjunction of deliverable checks and is therefore sensitive to check design. The value-binding described in Section 3.2.1 exists for this reason: an earlier, laxer scheme could be satisfied without the underlying figures.

### 4.15.4 External Validity

The live task file was lost and rebuilt, so T1–T3 are authentic originals while T4–T18 are reconstructions that match the taxonomy, probes and per-task check counts of the reported run but not its original wording. The reported T1–T18 table comes from the original file, whereas the pre-registered re-run uses the rebuilt file, so the two are not directly comparable. A further consequence is that, because the original file no longer exists, Table 4.23 cannot be regenerated. Its numbers are retained from the stored run outputs and checked against them by the consistency guard, but no one, including the author, can reproduce the run that produced them.

The live evidence is also narrow in three respects. The completed matched task is short, finishing in seven to ten steps under a 50-step cap. In the unregistered T1–T18 experiment of Section 4.13.2 every completed task finished in three to five steps, so its designed delays were not realised (the registered runs enforced the horizon and averaged about 40 steps). Finally, horizon length is substantively varied only in the deterministic suite, up to 32 steps, and that suite is not a public long-horizon agent benchmark. The domain is a single financial-reporting workflow, and no coding or public-benchmark matrix is reported. The registered comparisons used two models from one provider and a mock broker serving deterministic market data, so generalisation beyond this setting is not established.

### 4.15.5 Baseline Validity

The legacy comparators used in the store protocol and in the earlier live runs (Sections 4.3 and 4.6 to 4.13) did not implement the mechanisms that define them (Section 4.4). An earlier claim that every deviation of the legacy HiAgent favoured HiAgent was wrong, since its summaries carried no observation content and its prompt kept the full transcript. The paper-faithful comparators of the second to fourth runs were checked by tests and by two rounds of automated audits, and their remaining departures from the papers are listed in `docs/BASELINES_PAPER_FAITHFUL_SPEC.md`. Two questions of fit nevertheless remain. APC is a cross-task procedural cache, and on eighteen distinct tasks its cache never hit, so it was evaluated without the reuse for which it is designed. HiAgent's published evaluation used different models and tasks, so its absolute cost here is not comparable with that reported in the paper.

The completed live artefacts also contain a fairness asymmetry. Those runs were produced with an assist available to BA-HAM only: the goal rule was pinned in semantic memory outside the fact-index capacity, and the agent was not permitted to finish early until it had restated that rule, while the comparators received neither aid. That assistance benefited BA-HAM alone on rule-carrying tasks and constitutes a confound in the completed live comparison, plausibly contributing to its 18 of 18 on T1–T18. The implementation now separates the two parts. The finish gate is architecture-neutral and derives its rule phrases from the goal instead of from a private pin, and the semantic pin is a property of BA-HAM's own store. Both are disabled by default and governed by an experiment-wide constant, so a fair run either disables the gate or applies it equally, and the first registered run disabled both, as its protocol card records. The deterministic matrix is unaffected, because neither mechanism exists in the simulator. Strict comparison mode removes every such aid from the second to fourth registered runs.

### 4.15.6 Learned-Controller Validity

The learned controller is a compact discrete policy, not a novel reinforcement learning algorithm. Because quality saturates on its evaluation family, no recall gain can be demonstrated, and because mid-horizon fallback is total, most retrieve decisions remain the teacher's. In the live agent it chose the same action on every decision. Any claim that the policy outperforms its teacher would therefore require a protocol in which quality can move and a fallback rate below unity.

### 4.15.7 Domain and Safety

The forex environment serves as a convenient live tool loop and is not a financial product. Orders are disabled, the completed tasks are short, and memory gating does not constitute governance. A high-stakes deployment would require monitoring and human approval before consequential tool calls, neither of which this study implements.

## 4.16 Chapter Summary

The principal evidence of this study consists of three registered live comparisons on two models (two runs on Llama-3.3-70B and one on Qwen3-235B) against Budgeted Retrieval, HiAgent and APC implemented to their papers, under an agent loop identical for every architecture. In every comparison BA-HAM used fewer tokens than every baseline (36 to 40 per cent fewer than HiAgent, 81 to 85 per cent fewer than APC and about 5 per cent fewer than Budgeted Retrieval), and it recalled the earlier facts in every episode, more often than Budgeted Retrieval and APC. Its success was comparable to that of the baselines but varied between runs and models, and non-inferiority within 0.10 held in four of six confirmatory tests and in none of three secondary ones. A registered ablation attributed almost all of the saving to BA-HAM's context window, and a registered window-only control, repeated on both models, showed that the window depends on BA-HAM's memory, since without the memory the agent failed almost every task. A further registered run measured the effect of comparator fidelity and found that simplified reimplementations changed BA-HAM's measured saving against every baseline, and its success gap against one, in both directions.

These results were obtained after an earlier comparison had been corrected. The first registered run, 432 episodes on a 3-billion-parameter model, found BA-HAM three to five and a half times cheaper but did not establish non-inferior success. A subsequent audit showed that its comparators did not implement their papers and that its saving came from a context window given to BA-HAM alone. In response, the comparators were rebuilt, the agent loop was made identical for every architecture, BA-HAM's window was declared part of its specification and ablated, and the second run was registered.

The store protocol both supports and qualifies this account. Its original result depended on labels and cue words supplied by the benchmark, whereas a label-free configuration, registered and tested once on a held-out format, matched Budgeted Retrieval's success with a smaller final pack (33.0 against 48.6 to 65.5 tokens) and selected facts better than Budgeted Retrieval over the same segments. The knockout, the held-out controller comparison and the three-way comparison used labelled evidence. The plan cache and archive produced null knockouts, and the learned controller matched its teacher on held-out store tasks with a small, untested token saving and chose a single action in the live agent, where its contribution was not isolated. Chapter Five draws the conclusions that these findings support.

---

# CHAPTER FIVE

# CONCLUDING REMARKS

## 5.1 Summary of the Study

This thesis addressed a specific gap in the management of memory for long-horizon language-model agents. Flat transcripts preserve detail at a cost that grows with the horizon. Summarisation and plan caching bound that cost, but summarisation discards exact values and plan caching ignores instance facts entirely. Retrieval decouples prompt length from horizon length, but it ranks by similarity in a manner insensitive both to time and to the allowance being spent. In the agent-memory systems reviewed, the token budget is implicit; cache-level methods do budget explicitly, but what they budget is the model's internal state and not the content that enters the prompt. The study therefore reformulated agent memory as a *control* problem, that of deciding what to retrieve, what to compact and what to archive under an explicit allowance, and tested whether this reformulation yields a better operating point.

The artefact, BA-HAM, bounds what enters the agent's prompt to the task, the latest tool result and a memory pack, and uses a budgeted fact index to carry task-critical facts across the steps that this window no longer shows. It sits within a five-tier store, with a controller at a single retrieve-and-write seam shared by every competing memory, so that comparisons isolate memory architecture from orchestration. The principal evaluation consists of three pre-registered live comparisons on two models against Budgeted Retrieval, HiAgent and APC implemented to their papers, conducted under an agent loop identical for every architecture and accompanied by a window-only control and a measurement of comparator fidelity. These comparisons were preceded by a first registered run of 432 episodes on a smaller model and by an audit that found that run's comparators unfaithful to their papers. A deterministic store protocol of 180 task instances across 10 seeds supports the account. Because its benchmark was written alongside the system, the study tested the benchmark itself and, when the original store result did not survive that test, registered and tested a label-free repair on a held-out format.

## 5.2 Contributions Revisited Against the Evidence

The four contributions claimed in Section 1.5 are revisited here against the measured evidence.

The first contribution, registered evidence of savings with perfect recall, is supported for cost and recall and qualified for success. In every comparison and on both models, BA-HAM was cheaper than every paper-faithful baseline and recalled the earlier facts in every episode. Its success was comparable to theirs, but non-inferiority within 0.10 held in only four of six confirmatory tests and none of three secondary ones, and BA-HAM's own success varied between runs. The registered ablation locates the saving in the bounded context window, and the window-only control, repeated on both models, shows that this window depends on BA-HAM's memory. The main question that the evidence leaves open is whether other memories would gain as much from the same window.

The second contribution, a method for fair comparison, is supported, and it is the contribution most likely to be useful beyond this study. The audit showed concretely how a comparison drifts when the comparators are written by the author of the system with which they are compared: the earlier HiAgent and APC lost the mechanisms that define them, and the agent loop gave BA-HAM alone a bounded context. The store protocol revealed the same drift in a benchmark. In both cases the remedy was the same (removing the advantage, registering the repair and testing again), and in both cases the repeated test produced a narrower but better-supported result. Stage 2 of the third registered run (Section 4.5) then measured the effect directly. With everything else held fixed, simplified comparators changed BA-HAM's measured saving against every baseline, by up to 77 percentage points, and changed its success gap against one of them. To the author's knowledge, no such within-study measurement for tool-using agent memory has previously been reported.

The third contribution concerns a control formulation and an architecture that realises it. The formulation, minimising expected token consumption subject to a delayed-recall floor, is supported. The registered live comparisons satisfied it end to end, with delayed recall at 1.000 in every run at about 64,000 to 65,000 tokens per episode, against 101,000 to 108,000 for HiAgent and 346,000 to 425,000 for APC, and the label-free configuration satisfied it on the held-out store format. The architecture is supported as an implementation and as an evaluation instrument, since its seam carried every comparator. As a design, however, it is only partly supported. The result rests on the bounded window and its compact memory (the fact index and the action ledger); the plan cache and archive showed no measurable contribution; the utility ranking contributed where it ran, in the label-free configuration, but is not reached in the main one; and the live contribution of the learned controller was not isolated.

The fourth contribution, a dual controller with enforced guarantees, is supported in the narrow form intended. On a labelled task family, the learned policy matched its teacher at ceiling with its constraints intact, and it did not act independently mid-horizon; in the live agent it chose one action throughout. This establishes that the action space is learnable, not that the learned policy is better.

## 5.3 Limitations

The limitations are stated in Section 4.15 and summarised here in order of
consequence.

1. *Success non-inferiority is not consistently established.* Across three registered comparisons on two models, it held in four of six confirmatory tests and none of three secondary ones, and BA-HAM's own success varied significantly between runs on the same model. With 47 to 54 instances, success intervals are about ±0.2, too wide to settle a 0.10 margin consistently. The evidence also comes from one domain, one provider and a mock broker.
2. *The memory's necessity is shown only against a minimal window.* The window-only control keeps only the latest tool result. It shows that BA-HAM's window depends on its memory, not that BA-HAM outperforms a wider sliding window. The comparators were not run with BA-HAM's window, so how much of the saving any memory architecture would obtain from it is unknown.
3. *APC was evaluated without reuse.* On eighteen distinct tasks its cache never hit, so the comparison does not test APC on the repeated workflows it is designed for.
4. *Live rule checks test restatement, not memory*, because standing rules are stated in the goal that every architecture sees.
5. *Most of the architecture is not shown to be needed.* The plan cache and archive showed no measurable contribution, in the main configuration the utility ranking is never reached, and the learned controller's live contribution was not isolated: no registered run compared it with the utility controller in the live agent.
6. *The store protocol scores only the final pack and names the required facts.* Most of the label-free configuration's token saving comes from declining retrieval before the final step, which this protocol cannot penalise, and every store result concerns efficiency at matched recall rather than unprompted recall.
7. *The store benchmark and its held-out format were written by the author of the system*; the original configuration's store results depend on that benchmark, and the knockout and learned-controller results were obtained on labelled evidence.
8. *No robustness claim survives.* The original store-protocol robustness to poisoned and stale content rested on keyword matching, and the label-free configuration uses no trust signal.
9. *Live results before the second registered run used unfaithful comparators and a BA-HAM-only context policy and assist* (Section 4.4); the live task file was partially reconstructed, and the original eighteen-task table cannot be regenerated.
10. *The domain is a single financial-reporting workflow*, and no coding or public-benchmark result is reported.
11. *The baselines' fidelity was checked by tests and automated audits, not by independent human reviewers.*
12. *One store table is interpreter-dependent.* The knockout table's token means are reproduced on Python 3.13 and 3.14 but differ on Python 3.12; the cause has not been isolated.

## 5.4 Future Work

The open questions are listed below in order of priority, and the first three can be answered at small cost with the existing agent loop and registration procedure.

The first priority is a comparison with wider windows. The window-only control (Section 4.2.5) showed that BA-HAM's memory is essential to its window. The next control is therefore a wider sliding window, for example one covering the last five steps, run with and without the memory, to determine whether the fact index still adds value when more history is visible. Running each baseline under BA-HAM's window would be a further control, but because it departs from the baselines' papers it would have to be reported as a variant and not as the published architecture.

Second, the question of success should be settled with more instances. Success differences varied between runs and models, and 47 to 54 instances could not settle a 0.10 margin consistently. On the observed variance, about 240 instances per comparison (eighteen tasks with thirteen seeds) would be needed; since BA-HAM, Budgeted Retrieval and HiAgent are inexpensive to run, this would be a modest registered experiment.

Third, the range of models and providers should be broadened. The comparison has been replicated on a second model from a different family, but both models ran through one provider. Further models, including closed ones, and further providers would test how far the cost and recall results, which held on both models, generalise.

Robustness should also be tested in the live agent. A tool-layer perturbation suite has been implemented (`src/baham/perturbations.py`) that adds noisy, stale and poisoned content to tool output identically for every architecture, but it has not been run. Registering the suite before any defence is built, and moving standing rules from the goal message into tool observations, would turn the live rule checks into a test of memory and supply the robustness evidence that the study currently lacks.

A further priority is evaluation on tasks not written by the author. The SWE-bench Lite adapter is implemented with a pre-specified subset and official-harness scoring, and public tool-using benchmarks such as τ-bench would test the forex result in other domains. A benchmark not written by the author of the system is the strongest available response to the central threat to the validity of this study.

Repeated context could also be reduced further. In development tests on the six development tasks only, replacing BA-HAM's repeated goal message with a task card holding the goal and only the task's tools cut its tokens by about a quarter, while two of twelve reports omitted an instrument name. This variant is implemented behind a switch and would need its own registered test.

The remaining components of the architecture also need to be resolved. The plan cache and archive should either be demonstrated on workloads where they would be expected to matter, such as repeated workflows in the case of the plan cache, or be removed from the architecture, and the comparison with APC should be repeated on such workflows, where its cache can hit. In addition, the learned controller should be tested on a task family in which quality is not saturated, a robustness signal that is semantic rather than lexical should be developed, and the label-free configuration should be carried into the live agent.

Finally, the baselines would benefit from independent review. They were checked by tests and by automated adversarial audits, and a review by researchers outside the project, against the source papers, would strengthen the fairness claim.

## 5.5 Final Statement

This thesis examined whether budget-aware memory management can achieve substantial token savings while preserving agent success. Registered live comparisons on two models, against memory architectures implemented as their papers describe them, give qualified support to this proposition. BA-HAM always used fewer tokens: 36 to 40 per cent fewer than HiAgent, 81 to 85 per cent fewer than APC and slightly fewer than Budgeted Retrieval. It recalled the facts it needed in every episode, and its success was comparable to that of the baselines, although it was not consistently shown to be no worse. Most of the saving comes from bounding what enters the prompt. BA-HAM's memory makes that bound workable by holding the facts the agent will need in a budgeted index instead of in a growing transcript, and without that memory the same bounded agent failed almost every task.

This conclusion was reached only after two earlier conclusions had been corrected. On the benchmark developed alongside it, the approach at first appeared to outperform the strongest baseline, until a test of that benchmark showed that the advantage rested on labels and cue words the system had been written to read. In the first live comparison it again appeared far cheaper, until an audit showed that the comparators had lost the mechanisms that define them and that the agent loop favoured BA-HAM. On each occasion the advantage was removed, a repair was registered and the test was repeated, and on each occasion the result that survived was narrower and better supported.

This sequence is the most transferable lesson of the work. Benchmarks and comparators written by the author of the system they evaluate can encode its advantages without this being evident. Removing those advantages and rerunning the evaluation is an economical defence, and registering the repair before running it is a more rigorous one.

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

Kapoor, S., Stroebl, B., Siegel, Z. S., Nadgir, N., & Narayanan, A. (2024). *AI
agents that matter* (arXiv:2407.01502). arXiv.
https://doi.org/10.48550/arXiv.2407.01502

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

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., &
Liang, P. (2024). Lost in the middle: How language models use long contexts.
*Transactions of the Association for Computational Linguistics*, *12*, 157–173.
https://doi.org/10.1162/tacl_a_00638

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
Anandkumar, A. (2023). *Voyager: An open-ended embodied agent with large
language models* (arXiv:2305.16291). arXiv.
https://doi.org/10.48550/arXiv.2305.16291

Wang, L., Ma, C., Feng, X., Zhang, Z., Yang, H., Zhang, J., Chen, Z., Tang, J.,
Chen, X., Lin, Y., Zhao, W. X., Wei, Z., & Wen, J.-R. (2024). A survey on large
language model based autonomous agents. *Frontiers of Computer Science*,
*18*(6), Article 186345. https://doi.org/10.1007/s11704-024-40231-1

Wang, Z. Z., Mao, J., Fried, D., & Neubig, G. (2024). *Agent workflow memory*
(arXiv:2409.07429). arXiv. https://doi.org/10.48550/arXiv.2409.07429

Wei, J., Wang, X., Schuurmans, D., Bosma, M., Ichter, B., Xia, F., Chi, E., Le,
Q. V., & Zhou, D. (2022). Chain-of-thought prompting elicits reasoning in large
language models. In *Advances in Neural Information Processing Systems* (Vol.
35, pp. 24824–24837). Curran Associates, Inc.
https://doi.org/10.52202/068431-1800

Williams, R. J. (1992). Simple statistical gradient-following algorithms for
connectionist reinforcement learning. *Machine Learning*, *8*(3–4), 229–256.
https://doi.org/10.1007/BF00992696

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
