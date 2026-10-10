# UNIVERSITY OF GHANA

## COLLEGE OF BASIC AND APPLIED SCIENCES

**BUDGET-AWARE MEMORY ARCHITECTURE FOR LONG-HORIZON AGENTIC SYSTEMS**

BY

**ALEXANDER ADADE**

(ID: __________)

A THESIS SUBMITTED TO THE SCHOOL OF GRADUATE STUDIES IN PARTIAL FULFILMENT OF
THE AWARD OF DEGREE OF MASTER OF PHILOSOPHY

DEPARTMENT OF COMPUTER SCIENCE

MONTH, YEAR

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

**Context:** Language-model agents that call tools over many steps must retain
task-critical facts without replaying every prior observation. A flat
transcript preserves the full sequence but makes context cost grow with the
horizon, while summarisation and plan caching reduce cost by discarding the
exact measurements a later answer may be required to restate. Although
retrieval-augmented and hierarchical memories address parts of this tension,
the management of agent memory under an *explicit token budget* remains
underspecified as a control problem.

**Aim:** This study designs and evaluates a budget-aware hierarchical memory
architecture, BA-HAM, that preserves delayed recall of early facts while
reducing context-token consumption, and it determines which of its components
are actually responsible for that behaviour.

**Method:** Experience is organised into five tiers — working, episodic,
semantic, plan-cache and compressed archive — over which a budget-aware
controller decides what to retrieve and what to maintain. Two controllers share
the same action space and store: an interpretable multi-objective utility
policy and a learned linear-softmax policy trained by behaviour cloning and
REINFORCE, with utility fallback and hard constraints on fact-index refresh and
archive capacity. Evaluation uses a deterministic store protocol of 180 task
instances across 10 seeds, 11 architectures and three budget regimes, with
horizons up to 32 steps, together with a live MetaTrader 5 forex
portfolio-reporting agent in which orders are disabled. Comparators are
Budgeted Retrieval, summary-only memory, full context, a HiAgent-style
hierarchical working memory and an APC-style plan cache, all under shared
goals, tools, budgets and scoring. Contrasts are estimated with a paired
cluster bootstrap over task instances, and the live protocol is
pre-registered with a frozen protocol card and a published deviation log.

**Result:** On the deterministic matrix, hybrid BA-HAM attains mean agent
success 0.9630 and delayed recall 0.9806 at 149.9 mean tokens, an 84.3 per cent
token reduction against full context, which retains success 1.0000 at 952.8
tokens. Hybrid BA-HAM lies on the cost–quality front in every bootstrap
replicate; against the strongest simple baseline it uses 420 fewer tokens with
a success difference whose interval includes zero. A matched component knockout
identifies the controller as the cost lever, raising mean tokens from 21.8 to
1,196.9 when removed, and the semantic fact index as the recall lever at short
and mid horizons, lowering delayed recall from 1.0000 to 0.6667; the plan-cache
and archive removals leave delayed recall unchanged on this family. The learned
policy matches the utility teacher at a quality ceiling without violating hard
constraints. Live evidence is weaker by design of the available protocol: a
short matched run saturates quality for every architecture, and a single-seed
eighteen-task suite is a point estimate.

**Conclusion:** Treating long-horizon agent memory as budgeted hierarchical
control yields a substantially better quality–cost operating point than
retrieval or summarisation alone, and the benefit is attributable to the
controller and the semantic fact index rather than to the tier count. The
contribution is a reproducible systems-and-evaluation result; a live quality
ranking is not established and is identified as the next required evidence.

**Keywords:** hierarchical agent memory; budget-aware retrieval; delayed
recall; language-model agents; tool-using agents

---

# DEDICATION

*(To be completed.)*

---

# ACKNOWLEDGEMENT

*(To be completed. Acknowledge supervision by Prof. Isaac Wiafe, the Department
of Computer Science, and any institutional or family support.)*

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
| BC | Behaviour Cloning |
| CI | Confidence Interval |
| DR(d) | Delayed Recall at memory distance *d* |
| LLM | Large Language Model |
| MT5 | MetaTrader 5 |
| RAG | Retrieval-Augmented Generation |
| RL | Reinforcement Learning |
| RR | Robustness Retention |
| RSI | Relative Strength Index |
| TR | Token Reduction |

---

# CHAPTER ONE

# INTRODUCTION

## 1.1 Background and Motivation

An autonomous agent built on a large language model operates as a closed loop:
it observes, retrieves relevant prior experience, plans, calls a tool, and
incorporates the result before acting again (Yao et al., 2023). When such a
loop is short, the question of memory barely arises, because the entire
interaction fits comfortably inside the model's context window. The situation
changes when the horizon lengthens from a single question to dozens or hundreds
of dependent steps, as it does in repository-scale software maintenance
(Jimenez et al., 2024; Yang et al., 2024), multi-document synthesis, web
navigation (Zhou et al., 2024), and continuous monitoring workflows. At that
scale, what the agent chooses to carry forward becomes the binding constraint
on both the quality and the cost of its behaviour.

Three well-documented properties of transformer-based models make naive
retention untenable. First, the self-attention mechanism that underpins these
models has cost that grows quadratically with sequence length (Vaswani et al.,
2017), so replaying an entire interaction history at every step makes the
marginal cost of a step increase as the episode proceeds. Efficiency-oriented
responses such as sparse attention (Beltagy et al., 2020), kernel-level
optimisation (Dao et al., 2022), attention-sink streaming (Xiao et al., 2024)
and paged key-value management (Kwon et al., 2023) reduce the constant factors
and the memory footprint, but they do not decide *which* information deserves a
place in the prompt. Second, even where a long context is affordable, models
under-use information positioned in the middle of that context, a degradation
commonly described as the lost-in-the-middle effect (Liu et al., 2024).
Consequently, appending more history is not reliably the same as remembering
more. Third, provider cost and latency scale with the tokens actually
submitted, which turns context occupancy into a direct operational expense
rather than a purely architectural concern.

The established alternatives each relieve one pressure while introducing
another. Retrieval-augmented generation bounds the prompt by fetching a small
number of relevant passages on demand (Lewis et al., 2020), and a substantial
literature refines what to fetch and when (Guu et al., 2020; Karpukhin et al.,
2020; Borgeaud et al., 2022; Asai et al., 2024; Jeong et al., 2024; Gao et al.,
2024). Retrieval, however, is typically organised around semantic similarity to
a query, and is comparatively weak on recency, provenance and the explicit
accounting of how much context a decision is permitted to consume.
Summarisation and prompt compression reduce cost directly (Jiang et al., 2023),
but compression is lossy in precisely the dimension that long-horizon tasks
test: a summary that preserves the gist of an account balance while dropping
its digits is useless to a later step that must restate the figure. Hierarchical
and operating-system-inspired memories introduce structure and paging between
tiers (Packer et al., 2023; Hu et al., 2025), and procedural approaches cache
and adapt successful plans to cut planning overhead (Zhang et al., 2025; Wang
et al., 2024). Richer constructions build graphs over memory or allow notes to
evolve (Edge et al., 2024; Gutiérrez et al., 2024; Sarthi et al., 2024; Xu et
al., 2025). What recurs across this body of work is that the *budget* is
implicit. Structure is specified, and policy is specified, but the token
allowance within which the policy must operate is rarely treated as a
first-class control signal with measurable consequences.

This observation motivates the present study. If context is a scarce,
explicitly priced resource, then deciding what an agent retrieves, compacts and
archives is naturally expressed as a resource-management problem rather than as
a retrieval heuristic. That framing is the subject of this thesis.

## 1.2 Statement of Problem

Long-horizon agent memory is subject to a three-way tension that no single
existing mechanism resolves. An architecture is pulled among:

1. **Representational fidelity** — exact, instance-specific facts, such as a
   numeric balance or an indicator value, must survive many intervening steps
   and be available verbatim when a later step requires them;
2. **Resource efficiency** — tokens, latency and monetary cost must remain
   bounded as the horizon grows; and
3. **Robustness** — stale, noisy, conflicting and adversarially injected items
   must be gated rather than retrieved, since untrusted content entering the
   prompt is an established attack surface (Greshake et al., 2023).

Flat transcripts favour fidelity at the expense of efficiency. Summaries and
plan caches favour efficiency at the expense of fidelity, and a plan cache is
in addition factually blind, since it indexes procedures rather than the
instance-specific evidence that delayed-recall tasks interrogate. Vector
retrieval and operating-system-style memory attempt to balance fidelity and
robustness, and spend additional reasoning on bookkeeping in doing so.

The specific gap addressed here is therefore not the absence of hierarchical
memory, nor the absence of retrieval, but the absence of an explicit *control*
formulation. Stated precisely, the problem is to determine a policy that, given
a query, a memory store organised into tiers, and a token budget, selects what
to retrieve and what maintenance to perform, so as to minimise expected token
consumption subject to a floor on delayed recall. Three questions follow that
the literature does not answer jointly: whether such a budgeted policy can hold
delayed recall near the level of an unbounded transcript at a fraction of its
cost; which architectural components are genuinely responsible for any observed
benefit; and whether the policy can be learned over the same action space as an
interpretable rule-based controller without sacrificing the hard guarantees
that make the store safe to operate.

## 1.3 Scope of the Study

This study is a computer-science systems project, and its scope is bounded in
four respects.

**Problem scope.** The object of study is the memory-management layer of a
tool-using agent, not the underlying language model, the planner, or the tool
implementations. The model is held fixed within any comparison, and
architectural variation is confined to a single controller seam at which
retrieval and writing occur.

**Evaluation scope.** Two protocols are used. The principal statistical
protocol is a deterministic store simulator that isolates memory logic from
broker and model sampling noise, permitting many seeds, regimes and horizons at
negligible cost. A supporting live protocol exercises the same controller seam
inside a real MetaTrader 5 forex portfolio-reporting agent, establishing that
the architecture operates in a genuine tool loop. The live protocol is a
transfer and feasibility check; the deterministic protocol is where quality and
cost both vary and where inferential statistics are reported.

**Domain scope.** The live environment is a forex portfolio-management and
reporting workflow, chosen because it naturally requires that early facts —
account balance, currency, open positions, indicator values — be carried to a
final report across many steps. Orders are disabled throughout the primary
runs. The study makes **no claim whatsoever** regarding trading profitability,
market forecasting or investment skill; the quantities evaluated are what is
retained, what is retrieved, how much context is consumed, and whether the
final answer preserves the required information.

**Exclusions.** Graph-structured and self-evolving memory construction, which
are compatible with but orthogonal to this controller, are reviewed and not
evaluated. A coding-agent subclass of the same loop is implemented but no
coding results matrix is reported, so transfer to software engineering is not
claimed. Multi-agent memory consistency and human-in-the-loop approval of
high-risk tool calls are identified as future work.

## 1.4 Research Objectives

### 1.4.1 Global Objective

To design, implement and empirically evaluate a budget-aware hierarchical
memory architecture for long-horizon language-model agents that reduces
context-token consumption while preserving delayed recall of task-critical
facts, and to establish which of its components account for the observed
behaviour.

### 1.4.2 Specific Objectives

1. To analyse prevailing agent-memory paradigms — flat context, retrieval
   augmentation, summarisation, operating-system-style paging, hierarchical
   working memory and plan caching — and to characterise the fidelity,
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
   memory, full context, a HiAgent-style hierarchical working memory and an
   APC-style plan cache under shared goals, tools, budget regimes and scoring.
5. To quantify the quality–cost trade-off with paired interval estimates, and
   to isolate the contribution of each component through a matched knockout
   ablation.
6. To determine whether the learned controller matches the interpretable
   teacher on held-out delayed-recall tasks without violating hard index and
   archive constraints.
7. To demonstrate transfer of the same controller seam to a live tool-using
   agent, and to document a reproduction path recording model, temperature,
   tokenizer, seeds and protocol provenance.

## 1.5 Research Contribution

This thesis makes four contributions that its artefact and measurements
support.

**A control formulation of budgeted agent memory.** Long-horizon memory
management is formulated as the minimisation of expected token consumption
subject to a delayed-recall constraint, rather than as retrieval or
summarisation alone. This reframing makes the token allowance an explicit
control signal and renders the resulting policy comparable across mechanisms.

**An implemented five-tier architecture with a shared controller seam.**
BA-HAM separates procedural reuse (plan cache) from factual delayed recall
(semantic fact index), and exposes one interface at which every competing
memory mechanism can be substituted. Because the comparators occupy the same
seam under the same goals, tools and budgets, differences between them are
attributable to memory policy rather than to orchestration.

**A dual controller with enforced guarantees, measured on held-out tasks.** An
interpretable utility policy and a learned linear-softmax policy operate over
an identical action space, with illegal actions masked, deterministic fallback,
and hard constraints that a sampled maintenance action cannot disable. The two
are compared on the same held-out protocol, establishing learnability of the
action space rather than superiority of the learned policy.

**A calibrated empirical account of the quality–cost trade-off.** The study
reports a ten-seed deterministic matrix in which both quality and cost vary,
paired bootstrap intervals for every headline contrast, a matched knockout that
localises the effect to the controller and the fact index, a decomposition
separating per-step prompt size from step count, a pre-registered live protocol
with a published deviation log, and an explicit statement of what the evidence
does *not* support. Negative and null results — a saturated live protocol, two
tiers with no measurable contribution on the tested family, and a learned
policy that matches rather than beats its teacher — are reported as such.

## 1.6 Organization of the Study

The remainder of this thesis is organised into four chapters.

**Chapter Two** reviews the state of the art in agent memory management. It
surveys flat-context and long-context methods, tool-using agent architectures,
retrieval-augmented and graph-structured memory, operating-system-style paging,
summarisation and compression, hierarchical working memory, and plan caching.
It then states the fidelity–efficiency–robustness trilemma formally and
positions BA-HAM against the mechanisms it is later compared with.

**Chapter Three** presents the research methodology. It specifies the task
suites and their construction, the five-tier store, the constrained objective
and the utility function that implements it, the budget regimes, the learned
controller and its training procedure, the experimental setup, the evaluation
metrics, and the statistical tests used to estimate contrasts. It also
documents the pre-registration, reproducibility and artefact-integrity
controls.

**Chapter Four** reports and discusses the experimental results: the ten-seed
store matrix, the quality–cost front with paired intervals, the live protocol
check, the eighteen-task live suite, the decomposition of the token saving, the
three-way mechanism comparison, the component knockout, the held-out controller
comparison, and the threats to validity that qualify each finding.

**Chapter Five** offers concluding remarks, revisits the contributions against
the evidence obtained, and sets out future work.

---

# CHAPTER TWO

# LITERATURE REVIEW

## 2.1 Approach to the Review

This review situates the proposed architecture among the principal families of
memory management for language-model agents. Several surveys map the same
design space from complementary angles: autonomous agent architectures (Wang et
al., 2024a), augmented language models (Mialon et al., 2023),
retrieval-augmented generation (Gao et al., 2024), and agent memory
specifically (Zhang et al., 2024). The review is organised by *mechanism*
rather than by publication venue or chronology, because the central argument of
this thesis concerns what a mechanism decides to keep, and at what cost, rather
than which system reported the highest score on a particular benchmark.

The stance taken is that of design science (Hevner et al., 2004): an artefact
is justified by the problem it addresses and by a comparative evaluation
against alternatives, not by novelty of taxonomy alone. Accordingly, each
family below is reviewed for the specific property this thesis measures —
whether an exact fact introduced early in an episode survives to a later step
that must restate it, and what context budget that survival consumes. Families
are then compared on common dimensions in Section 2.13, which identifies the
gap the artefact addresses.

## 2.2 Context as Agent Memory

Instruction tuning and few-shot prompting made it practical to treat a long
transcript as an agent's memory (Brown et al., 2020; Ouyang et al., 2022). The
simplest such memory is the chronological record of queries, intermediate
reasoning, tool invocations and observations, carried forward in full. Methods
that elicit explicit deliberation lengthen that record further, whether as a
linear chain (Wei et al., 2022) or as a search over branching thoughts (Yao et
al., 2023b).

The flat transcript has one decisive virtue: it is lossless with respect to
order and detail. Nothing is discarded, so no decision about relevance can be
made incorrectly. Its weaknesses are equally clear. Standard self-attention
scales quadratically in sequence length (Vaswani et al., 2017), so both cost
and latency rise as an episode proceeds, and the marginal cost of step *n* is
greater than that of step *n−1*. A substantial engineering literature attacks
this constant: sparse and windowed attention (Beltagy et al., 2020), linear
position biases that extrapolate beyond the trained length (Press et al.,
2022), IO-aware exact attention kernels (Dao et al., 2022), attention-sink
streaming for unbounded inputs (Xiao et al., 2024), and paged key-value
management for high-throughput serving (Kwon et al., 2023). These advances
materially reduce the price of a long context. Crucially, however, none of them
answers the question of *which* past observation ought to occupy the prompt;
they make a long context cheaper to process rather than deciding its contents.

A second limitation is behavioural rather than computational. Models use
information placed in the middle of a long context less reliably than
information at its beginning or end, an effect characterised as
lost-in-the-middle (Liu et al., 2024). The practical consequence is that
appending more history is not equivalent to remembering more: beyond some
length, additional context can dilute attention over the items that matter.
Flat context is therefore best understood as a high-fidelity, low-efficiency
reference point — the condition against which any memory policy must justify
its losses, and the condition this thesis uses as the upper bound on quality
and cost.

## 2.3 Tool-Using Agent Architectures

The memory problem becomes concrete only when an agent acts. ReAct established
the pattern of interleaving reasoning traces with tool calls so that each
observation informs subsequent reasoning (Yao et al., 2023a). Subsequent work
taught models to invoke tools directly (Schick et al., 2023), scaled the tool
surface to thousands of web APIs (Qin et al., 2024), and established demanding
evaluation settings in software maintenance (Jimenez et al., 2024; Yang et al.,
2024) and browser-based tasks (Zhou et al., 2024). Multi-agent conversation
frameworks coordinate several such loops within one application (Wu et al.,
2023).

These architectures are the reason memory management matters. Every tool result
is a candidate item that some later step may require, and the number of such
items grows linearly with the horizon while the usable prompt does not. The
present thesis studies the retention decision inside such a loop. It does not
propose a new tool-use benchmark, and it holds the agent loop fixed so that
differences between conditions are attributable to memory policy.

## 2.4 Retrieval-Augmented Memory

Retrieval-augmented generation indexes external text and inserts a small
retrieved subset into the prompt at inference time (Lewis et al., 2020). The
pattern was established for knowledge-intensive question answering through
pretrained retrievers (Guu et al., 2020), dense passage retrieval (Karpukhin et
al., 2020), and retrieval during pretraining (Borgeaud et al., 2022). Agent
frameworks apply the same machinery to an agent's own past observations, using
lexical ranking (Robertson & Zaragoza, 2009), sentence embeddings (Reimers &
Gurevych, 2019) and approximate nearest-neighbour indexes (Johnson et al.,
2021), typically scored by cosine similarity between a query embedding and an
item embedding.

The decisive advantage is that prompt length is decoupled from horizon length:
an episode of two hundred steps need not produce a prompt of two hundred steps.
Two limitations persist, and both are material to delayed recall. First,
semantic similarity is temporally blind. A superseded value — a stale balance,
a withdrawn instruction — may outrank its own replacement because the two are
lexically and semantically near-identical. Ranking by similarity alone
therefore provides no principled mechanism for preferring the current fact over
its predecessor. Second, retrieved fragments are unstructured with respect to
the task, so a prompt can fill with redundant or mutually irrelevant chunks
that collectively consume budget without adding evidence.

Refinements address parts of this. Self-reflective retrieval learns when to
retrieve at all and critiques retrieved passages before use (Asai et al.,
2024), and adaptive retrieval varies effort according to query complexity
(Jeong et al., 2024). Generative-agent memory is particularly relevant here: it
scores items by a combination of relevance, recency and importance (Park et
al., 2023), demonstrating that similarity need not be the sole criterion. That
multi-criteria idea directly informs the utility controller specified in
Chapter Three, which extends it with explicit token-cost, safety, tier and
novelty terms so that the token allowance itself participates in ranking.

## 2.5 Operating-System-Style Memory Management

MemGPT draws an explicit analogy to virtual memory, treating the context window
as working memory and an external store as archival memory, with the model
issuing its own read and write operations to page information between them
(Packer et al., 2023). The analogy is expressive and has proved influential: it
makes paging a first-class agent behaviour and supports conversations far
longer than the window.

The design also relocates bookkeeping into the model's action stream, which
introduces a reliability concern directly relevant to this thesis. Because the
model must emit correct memory operations, a malformed argument or a simply
omitted memory call can drop or corrupt state, and the failure is silent. More
fundamentally, the model is asked to regulate its own token budget, which is a
weak guarantee over long tool loops where attention is already contested. The
architecture proposed here retains the tiered-store insight while moving
admission, eviction and packing into a controller *outside* the model's action
stream, so that the guarantees are structural rather than dependent on the
model's compliance.

## 2.6 Summarisation and Prompt Compression

A widely used strategy bounds the prompt by periodically replacing the raw
transcript with a shorter narrative, and prompt-compression methods make the
same trade explicitly in service of faster, cheaper inference (Jiang et al.,
2023). Recursive abstractive processing builds a hierarchy of summaries that
can be retrieved at varying granularity (Sarthi et al., 2024).

These methods are effective at their stated objective and lossy in exactly the
dimension that long-horizon factual tasks test. Compression preserves gist and
discards surface form; exact numerals, identifiers, timestamps and short
evidence strings are the first casualties. A summary stating that the account
was "adequately funded" cannot satisfy a later requirement to restate the
balance to two decimal places. This specific failure mode is the reason the
present study measures delayed recall as a separate construct from task
success, rather than assuming that a successful-looking final answer implies
retention.

## 2.7 Hierarchical Working Memory

HiAgent organises in-trial working memory around subgoals rather than around a
flat turn sequence (Hu et al., 2025). The model proposes subgoals; the
trajectory of a completed subgoal may be replaced by a summary while the active
subgoal retains full action–observation detail. The authors report both higher
success and shorter contexts on long-horizon agent benchmarks, which
establishes that structuring working memory by task hierarchy is a productive
direction.

With respect to the problem posed in this thesis, the mechanism remains
budget-blind in a specific sense: the growth of retained context follows the
task's subgoal structure rather than an explicit token regime, so there is no
quantity corresponding to "the context allowance this step is permitted to
spend". The design also centres on in-trial working memory, and does not
separate a durable factual index from a procedural store of reusable plans.
The HiAgent condition evaluated in Chapter Four is accordingly a
*mechanism-level* comparator — subgoal-centred hierarchical working memory
operating inside the same agent loop and under the same budget — and is not
presented as a reproduction of the authors' complete system. The fidelity of
that comparator, and the direction in which each deviation from the authors'
published code biases the comparison, are documented in Chapter Three.

## 2.8 Procedural Memory and Plan Caching

Agentic Plan Caching extracts structured plan templates from completed
executions, matches incoming requests against the cache, and adapts a matched
template using a lighter model (Zhang et al., 2025). On agent-serving workloads
the approach reports substantial reductions in cost and latency while retaining
most of the accuracy of an uncached planner. A related family stores reusable
skills (Wang et al., 2023), induced workflows (Wang et al., 2024b), distilled
experiential lessons (Zhao et al., 2024), and verbal self-reflections (Shinn et
al., 2023).

The common property is that the reused memory is *procedural*: it encodes how a
class of tasks is accomplished. Instance-specific observations — this account's
balance, this instrument's indicator reading, this file's path — fall outside
such a cache unless a separate store holds them. A plan cache is therefore, in
the terminology adopted here, factually blind, and cannot by itself satisfy a
delayed-recall requirement. This is not a defect of plan caching but a
statement of its scope, and it motivates the architectural separation of
procedural and factual tiers adopted in Chapter Three. The APC condition in
Chapter Four implements this procedural mechanism inside the shared harness;
because no official implementation by the original authors was located, that
condition is paper-informed, a provenance matter documented in Chapter Three.

## 2.9 Self-Evolving and Graph-Structured Memory

A more recent direction constructs, links and revises memories rather than only
retrieving them. Long-term conversational stores (Zhong et al., 2024),
production memory layers (Chhikara et al., 2025), agentic self-organising notes
(Xu et al., 2025), and graph-structured indexes over a corpus (Edge et al.,
2024; Gutiérrez et al., 2024) all improve how memories are *written*, on the
reasonable premise that better-organised memory retrieves better.

These gains are purchased with additional model calls for extraction, linking
and consolidation. That cost sharpens rather than answers the question this
thesis addresses: at runtime, under a finite allowance, when is additional
memory work justified? The controller proposed here is complementary to such
writers — it can sit in front of a richer memory constructor and decide when to
invoke it — and the present evaluation deliberately does not include these
systems as comparators, because doing so would confound write-time
sophistication with the read-time budgeting under study. A layered memory has
also been applied within a trading agent (Yu et al., 2024); the present work
shares the domain of its live protocol with that line but evaluates memory
behaviour, not trading performance.

## 2.10 Memory Integrity and Poisoned Context

Indirect prompt injection demonstrates that untrusted text retrieved into a
tool-using application can redirect model behaviour (Greshake et al., 2023). A
memory store that retrieves its own accumulated notes inherits this exposure
with an additional twist: a stale, conflicting or deliberately poisoned item can
outrank the item the task actually requires, and the corruption persists across
steps because it has been written to memory. Robustness in the sense used in
this thesis therefore denotes the gating of such items at retrieval time. The
safety gates specified in Chapter Three are a response to this failure mode
within the memory layer; they are explicitly *not* offered as a defence against
application-level prompt injection, which requires controls outside the memory
subsystem.

## 2.11 Cognitive Foundations of the Tier Taxonomy

The tier names used in this thesis echo a long tradition in cognitive
psychology: the separation of short-term and long-term stores (Atkinson &
Shiffrin, 1968), the distinction between episodic and semantic memory (Tulving,
1972), and the episodic buffer within working memory (Baddeley, 2000). A
language-agent architecture has made this correspondence explicit, mapping
agent components onto a cognitive vocabulary (Sumers et al., 2024).

The position adopted here is deliberately modest. These names are used as an
engineering substrate because they describe the functional distinctions the
system actually implements — transient context, time-indexed traces, durable
facts, reusable procedures and cold storage. No claim is made that the
architecture models human memory, nor that the categories are a contribution of
this work. The claim under test is about control under budget, not about
cognitive fidelity.

## 2.12 The Memory Management Trilemma

The preceding families motivate the central analytical device of this thesis.
No reviewed mechanism simultaneously maximises three properties that
long-horizon agents require:

1. **Representational fidelity.** Precise, instance-specific details remain
   available after many intervening steps.
2. **Resource efficiency.** Token consumption, latency and monetary cost remain
   bounded as the horizon grows.
3. **Robustness.** Noisy, stale, conflicting and poisoned items are
   down-weighted or excluded from retrieval.

The positions of the families follow from the analysis above. Flat transcripts
sit near fidelity, discarding nothing and paying in quadratic cost and
mid-context dilution. Summarisation and plan caching sit near efficiency,
bounding the prompt while discarding exact values or ignoring instance facts
altogether. Retrieval and operating-system-style memory attempt to span
fidelity and robustness, and pay either in bookkeeping overhead delegated to
the model or in unbounded, similarity-ranked context.

The thesis does not claim to dissolve this tension. It claims that the tension
is best managed by an explicit controller that occupies the interior of the
space and can be *moved* within it by changing a budget regime — that is, that
the operating point should be a designed and measurable quantity rather than an
emergent property of a retrieval heuristic. Figure 2.1 depicts this
positioning.

> **Figure 2.1.** The memory management trilemma. Representational fidelity
> (flat transcripts), resource efficiency (summaries, plan caching) and
> robustness (gated retrieval) occupy the vertices. BA-HAM is positioned in the
> interior as a controller that moves the operating point among the three,
> rather than as a vertex that maximises all three simultaneously.

## 2.13 Comparative Analysis and the Research Gap

Table 2.1 compares the families on the dimensions that matter for budgeted
long-horizon operation. Entries describe design emphasis, not measured
dominance on any particular benchmark; the measured comparison is reported in
Chapter Four.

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
dominance on every metric.

Three specific gaps emerge from this comparison, and together they define the
contribution of this thesis.

First, **budgeted retrieval caps context without maintaining a hierarchy.**
Capping top-*k* and context tokens is genuinely budget-aware, and it is the
strongest simple baseline evaluated in Chapter Four. It provides no tiered
maintenance, no archive, no procedural store and no learned policy, so the
allowance is enforced but not *allocated* according to what different kinds of
memory are worth.

Second, **hierarchical working memory structures context without budgeting
it.** HiAgent demonstrates the value of organising in-trial memory by subgoal,
yet exposes neither an explicit token regime nor a controller that arbitrates
between a durable factual index and a procedural cache.

Third, **plan caching reuses procedure without guaranteeing factual recall.**
APC substantially reduces planning cost, and by construction does not index the
instance-specific evidence that delayed-recall tasks require.

The gap addressed by this work is therefore the *conjunction*: an explicit
budget regime, an architectural separation of procedural from factual memory,
and an active controller that allocates the allowance between them — evaluated
under a single agent interface so that the mechanisms are compared rather than
the orchestrations around them.

## 2.14 Chapter Summary

This chapter reviewed agent memory by mechanism: flat context and the
efficiency methods that make it cheaper without deciding its contents;
tool-using architectures that generate the retention problem;
retrieval-augmented memory and its temporal blindness; operating-system-style
paging and its delegation of bookkeeping to the model; summarisation and its
loss of exact values; hierarchical working memory and its budget-blindness;
plan caching and its factual blindness; self-evolving and graph-structured
writers and their additional call cost; and the integrity risk that a
self-retrieving store incurs. It established the
fidelity–efficiency–robustness trilemma as the analytical frame, positioned the
proposed architecture in the interior of that space, and identified the
research gap as the absence of an explicit control formulation that budgets
allocation across separated procedural and factual tiers. Chapter Three
specifies the architecture, the formulation and the methodology by which these
claims are tested.

---

# CHAPTER THREE

# RESEARCH METHODOLOGY

This chapter specifies how the architecture was built and how its claims were
tested. Because this is a systems study rather than a predictive-modelling
study, the standard methodology headings are interpreted in their systems
equivalents: the "dataset" is a pair of task suites, "preprocessing" is task
construction and instrumentation, the class-imbalance step is replaced by the
budget-regime and stress-condition design that performs the analogous role of
systematically varying operating conditions, and "feature selection" concerns
the state and item features over which the controller ranks and decides. The
numbering of the departmental template is retained so that the correspondence
remains explicit.

## 3.1 Task Suites and Evaluation Corpora

Two corpora are used, serving different inferential purposes. Separating them
is deliberate: one permits many repetitions at negligible cost but is a
simulation, while the other is a genuine agent but is expensive and noisy.
Reporting them separately prevents the cheap protocol from borrowing
credibility from the realistic one, or the reverse.

### 3.1.1 Deterministic Store Suite

The principal statistical corpus is a deterministic store suite of 18 task
generators that isolate memory logic from both broker behaviour and
language-model sampling noise. Four families are represented:

1. **Information synthesis with delayed requirement** — a fact is introduced
   early and must be restated in a final deliverable many steps later.
2. **Planning workflows with reusable structure** — tasks whose procedure
   recurs, so that a cached plan template is potentially beneficial.
3. **Adversarial memory** — instances seeded with poisoned, stale or mutually
   conflicting items, so that indiscriminate retrieval is penalised.
4. **Short semi-realistic traces** — compact tool-like interaction records.

Each generator is instantiated across seeds to yield 180 task instances. With
11 architectures and three budget regimes, the full matrix comprises 5,940
architecture–regime–instance rows. Horizons extend to approximately 32 steps.
Because the suite is deterministic, a given (task, seed, regime, architecture)
tuple reproduces exactly, which makes the matrix regenerable from the committed
artefact rather than merely reported.

A separate, matched delayed-recall subset is used for the component knockout
and for the controller comparison: 12 tasks evaluated at horizons 8, 16 and 32
under three regimes, giving 36 episodes per architecture, with seeds
10,000–10,011 reserved as held-out.

### 3.1.2 Live Forex Task Suite

The live corpus is an 18-task Forex Portfolio Manager suite, denoted T1–T18,
executed against a MetaTrader 5 terminal through an RPyC bridge. Each task is a
multi-phase workflow — establish a portfolio baseline, gather market evidence,
then issue a final report — in which facts observed in the opening phase must
appear in the closing report. Tasks T1–T17 carry a 40-step ceiling and T18 a
50-step ceiling, with the memory probe placed so that the designed memory
distances are *d* = 39 and *d* = 49 respectively.

Two provenance matters are recorded for transparency. First, the original task
file was lost during development and rebuilt; T1–T3 are the authentic
originals, while T4–T18 are reconstructions that match the documented taxonomy,
the probes named in this thesis and the per-task check counts of the originally
reported run, but not the original wording. Results obtained from the rebuilt
file are therefore not directly comparable with those from the original file,
and both are labelled accordingly in Chapter Four. Second, orders are disabled
throughout; the environment is used as a memory-and-reporting workload.

### 3.1.3 Public Benchmark Subset

To provide an anchor outside the bespoke suites, an adapter targets SWE-bench
Lite (Jimenez et al., 2024), with a deterministic 20-instance subset fixed in
advance by seed and written to disk before execution. Predictions are emitted
in the official submission format and scored by the official harness rather
than by any scorer written for this thesis. The status of this cell is reported
honestly in Chapter Four.

## 3.2 Task Construction and Instrumentation

### 3.2.1 Probe Construction

Delayed recall is operationalised by construction rather than by post hoc
inspection. For each memory-dependent task, a required fact is introduced at
step *s_m* and interrogated at step *s_q*, so the memory distance is
*d* = *s_q* − *s_m*. Success checks are deliverable checks: the final answer
must restate the required facts. Critically, label-style checks such as
"balance" or "RSI" are *bound to the values actually observed* in the episode's
tool results, so an agent cannot satisfy a check by emitting the word without
the figure. This binding was introduced after an earlier scoring scheme allowed
a word-only report to saturate delayed recall, and it is the reason recall and
success are reported as distinct constructs.

### 3.2.2 Horizon Enforcement

An agent that terminates after four steps does not instantiate a 39-step memory
distance, regardless of how the task was designed. Early runs exhibited exactly
this collapse: tasks designed as 40-step probes completed in three to five
steps because the loop finishes once its phases are satisfied. An opt-in
horizon-enforcement mode therefore refuses an early finish until the designed
step is reached, injecting genuine intervening market-monitoring observations
so that the delay elapses with real context rather than idle padding. This
mode is architecture-neutral and is enabled for the pre-registered live
protocol; results from non-enforced runs are labelled as such, because their
token columns are not long-horizon measurements.

### 3.2.3 Instrumentation and Artefacts

Every run writes a manifest recording the model identifier, provider,
temperature, tokenizer, prompt hash, seeds and condition flags, together with
per-row metrics and, where traces are retained, per-step token costs. Token
cost is recorded from provider usage where the provider returns it and from a
documented punctuation-aware approximation otherwise; which of the two applies
is recorded per row rather than assumed, because mixing the two silently would
make token columns incomparable.

## 3.3 Budget Regimes and Stress Conditions

The departmental template allocates this position to oversampling for class
imbalance, which has no counterpart in a systems study. The analogous
methodological role — systematically varying the conditions under which the
system must operate, so that results are not an artefact of one convenient
setting — is performed here by two crossed factors: budget regimes and stress
conditions.

### 3.3.1 Budget Regimes

Three named regimes instantiate the explicit allowance that the literature
leaves implicit. Each sets context capacity, retrieval width, archive
threshold, admission gates and the cost and risk weights used in ranking.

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

Strict regimes retrieve less and penalise cost and risk more heavily; generous
regimes admit more at a lower cost penalty. The admission gates remain in force
in every regime, which is why relaxing the weights does not by itself admit
poisoned material. These limits govern the deterministic store; in the live
agent the window is the model's own prompt budget, and the same controller
decides which memories enter that prompt.

### 3.3.2 Stress Conditions

Instances are additionally evaluated under five conditions — clean, noisy,
stale, conflicting and poisoned — so that robustness is measured rather than
assumed. Where a clean condition and a perturbed condition are both present,
retention is reported explicitly; where a protocol is clean-only, the retention
column is omitted rather than reported as unity, since a measure with no
perturbation to retain against is not informative.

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
relevance are fixed; the budget regime supplies the cost weight *w_c* and risk
weight *w_ρ* together with the gates. The divisor 40 places token cost on a
scale comparable with the unit-interval terms.

Safety penalises untrusted and degraded items:

> safety(*m*) = trust(*m*) − *ρ(m)* − 0.30 · 1[*m* is poisoned]
> − 0.15 · 1[*m* is stale]

The tier bonus τ(*m*) is 0.55 for semantic and plan-cache items, 0.15 for
working memory, 0.05 for the archive and 0 for episodic traces. The kind bonus
κ(*m*) is 2.25 for the fact index on a recall-style query and 0.45 otherwise,
and 0.85 for a plan-cache item. Recall-style queries are detected from cues
such as "recall", "earlier", "final deliverable" and "synthesise"; bare
step-number phrasing is excluded because every turn contains it.

An item enters the candidate pool only if all three admission conditions hold:
relevance at or above the regime's relevance gate, safety at or above the
safety gate, and positive utility. Candidates are then ordered by utility, and
a diversity filter rejects an item whose term novelty against the already
selected set falls below 0.20, which prevents the pack from filling with near
duplicates. Packing additionally stops at the regime's retrieval-width and
context-token limits.

This design extends the relevance–recency–importance scoring of
generative-agent memory (Park et al., 2023) with the three terms the research
gap identified as missing: an explicit token-cost term, safety gating, and a
tier-aware preference that distinguishes durable facts from raw traces.

### 3.4.2 Controller State Features

The learned controller observes a fixed 20-dimensional state comprising tier
occupancies, budget-regime features, query cues, step progress and availability
masks. These features were chosen to be cheap to compute, available at every
decision point without an additional model call, and sufficient to express the
conditions under which the interpretable teacher changes its own decision.

## 3.5 Experimental Setup

### 3.5.1 General Overview of the Modelling Architecture

BA-HAM organises experience into five tiers. **Working memory** holds the
active context for the current step. **Episodic memory** holds time-indexed
traces of actions and observations. **Semantic memory** holds durable facts and
maintains a compact fact index, which is the structure responsible for delayed
recall. The **plan cache** holds reusable procedural templates. The
**compressed archive** holds cold episodic material evicted from the episodic
tier under capacity pressure.

All agents, whether simulated or live, interact with the store through a single
seam consisting of two operations: *retrieve*, which assembles a pack of
memories subject to the budget, and *write*, which records new observations and
performs maintenance. Confining architectural variation to this seam is what
makes the comparison in Chapter Four a comparison of memory policies rather
than of orchestrations, because every condition shares the same goal, tool
surface, step cap and scoring.

Two guarantees are enforced on every write, outside the model's action stream.
If semantic memory is enabled, the fact index is refreshed. If the episodic
tier exceeds its capacity, the oldest episodic items are archived. A sampled
maintenance action cannot disable either guarantee, which is the structural
difference from designs that delegate bookkeeping to the model (Packer et al.,
2023).

The research target is formulated as a constrained objective rather than a
single scalar score: minimise the expected total token consumption of a memory
policy subject to delayed recall remaining at or above a floor. The floor is
set at 0.90 throughout. Agent success is deliberately left unconstrained and
always reported, because the efficient operating point is expected to trade a
small amount of raw success for a large reduction in cost, and collapsing that
trade into one number would conceal the finding.

### 3.5.2 Modelling Approach

**Retrieval policy.** Retrieval proceeds in a fixed order. A recall query
returns the fact index alone, with a generous regime permitted to append at
most one provenance source. A non-recall query returns a matched plan-cache
template together with the index when one is present, and otherwise returns an
empty pack, so that the live transcript is not replayed as episodic context —
a deliberate token-control decision justified by the fact that mid-horizon tool
observations are already present in the conversation. When neither shortcut
applies, items are scored by the utility function, the fact index is pinned
when present, and the remainder is packed by utility and novelty until the
budget is exhausted.

**Learned controller.** The learned variant selects a multi-discrete action
consisting of a retrieval route, a width *k* ∈ {1,2,3} and a maintenance
operation. The route ranges over plan cache, fact index, episodic, semantic,
archive and mixed; maintenance ranges over no-operation, update fact index and
archive old items. The resulting action space has 6 × 3 × 3 = 54 members. The
policy is a linear softmax over the 20-dimensional state, with illegal routes
masked. If no checkpoint is loaded, or the sampled action is illegal or empty,
or scoring fails, the controller falls back to the interpretable utility twin,
so the learned component can degrade but cannot produce an invalid memory
operation.

**Comparator architectures.** Six comparators occupy the same seam. *Full
context* retains the entire transcript and is the fidelity reference. *No
memory* retains nothing and is the floor. *Summary-only* replaces history with a
narrative. *Budgeted Retrieval* packs relevant items under top-*k* and
context-token caps, in the spirit of adaptive retrieval (Asai et al., 2024;
Jeong et al., 2024), and is the strongest simple baseline. *HiAgent* implements
subgoal-chunked hierarchical working memory (Hu et al., 2025). *APC* implements
keyword-keyed plan-template caching with adaptation on a hit (Zhang et al.,
2025). Ablation conditions remove individual BA-HAM components.

**Comparator fidelity and provenance.** Because a mechanism-level comparator
can be made weak by accident, provenance was verified directly against public
repositories. The HiAgent condition is informed by the authors' official code,
pinned to a specific commit. Every material deviation from that code favours
HiAgent: the authors compress completed subgoals with model-generated
summaries, whereas the comparator uses deterministic extractive summaries that
retain exact values and incur no summariser calls, and the comparator expands
summarised subgoals automatically where the authors' agent expands them only on
request. Any measured BA-HAM advantage over HiAgent is therefore conservative.
For APC, no official implementation by the authors was located; the only public
repository was created nine months after the paper by an unaffiliated author.
The APC condition is accordingly labelled *paper-informed*, and the two
engineering defaults taken from that third-party code — a single normalised
cache key and LRU eviction at 128 entries — are disclosed as not originating in
the paper.

### 3.5.3 Training, Validation and Testing

Only the learned controller is trained; all other conditions are
rule-based and require no fitting.

Training proceeds in two stages. **Behaviour cloning** imitates the utility
teacher's actions from the same state features, which establishes a policy that
is legal and roughly competent before any reward is applied. **REINFORCE**
(Williams, 1992; Sutton & Barto, 2018) then updates the policy on
delayed-recall trajectories under a shaped return that rewards task success and
delayed recall and penalises normalised token cost.

The split is strict and by seed. Training uses seeds 0–11. Evaluation uses
held-out seeds 10,000–10,011 on the same task generators, regimes and scoring,
so that the comparison with the teacher is out-of-sample with respect to seed
while holding the task family fixed. Where logged retrieve episodes from real
runs are mixed into imitation or replay, each training run records in its
manifest whether such logs were used, so that checkpoints trained on different
local trajectory sets are not compared as though identical.

The scientific role of this component is explicitly *learnability of the action
space*, not superiority over the teacher. Matching the teacher and falling
short of it are both informative outcomes, and both are reported.

### 3.5.4 Evaluation of Models

Primary effectiveness and retention metrics are reported separately rather than
collapsed into a weighted score.

**Agent success rate (ASR)** is the proportion of evaluated tasks reaching the
required final goal, where success requires that all deliverable checks pass.

**Delayed recall, DR(*d*)**, is the proportion of memory-dependent tests at
memory distance *d* for which the earlier information is correctly recalled and
used in the final answer.

**Robustness retention (RR)** is the ratio of perturbed-condition success to
clean-condition success, averaged over perturbations, and is reported only
where both conditions exist.

Secondary resource metrics comprise total token consumption per task, mean
tokens per step, and token reduction relative to the full-context reference.
Because total tokens confound step count with per-step prompt size — each
additional step is another billed call, and later steps are larger as the
transcript grows — tokens per step is recorded on every row, and where per-step
traces exist the tokens consumed through the shortest completed horizon are
reported separately from the tail. A decomposition attributing the observed
token gap to a step-count effect and a per-step-size effect is reported in
Chapter Four, so that an apparent saving arising merely from early termination
can be distinguished from a genuine reduction in context size.

### 3.5.5 Statistical Tests

**Paired cluster bootstrap.** Store-matrix contrasts are estimated by a paired
cluster bootstrap in which the resampling unit is the task instance, that is
the (task, seed) pair. All instances are resampled identically for every
architecture, and all regimes belonging to an instance are kept together. This
pairing is essential: a row-level bootstrap would understate the intervals
because regimes within an instance are correlated, and unpaired resampling
would discard the fact that every architecture faces the same instances. Two
thousand replicates are drawn with a fixed seed, and percentile intervals are
reported. Frontier membership is additionally reported as the proportion of
replicates in which an architecture lies on the cost–quality front.

**Confirmatory live analysis.** The pre-registered live protocol specifies its
tests in advance. For each baseline, the hypotheses are that BA-HAM consumes
fewer tokens; that its success is non-inferior within a margin of 0.10; and
that neither contrast reverses sign between harness arms. The first two are
judged on Bonferroni-adjusted paired cluster-bootstrap intervals across the
confirmatory family of contrasts, and the third on a difference-in-differences
between arms.

**Exclusions.** Any instance carrying an infrastructure error for any
architecture in any arm is excluded listwise from all comparisons, because
scoring an exhausted API call as a quality failure would bias the comparison
toward whichever condition happened to encounter a healthy endpoint. The number
of exclusions is reported, and a run requiring the exclusion of more than one
instance in five is declared inconclusive rather than reported as a result.

**Harness-steering ablation.** Because the live loop contains workflow
heuristics that could themselves produce an apparent memory effect, the live
design crosses every condition with those heuristics enabled and disabled. This
answers directly whether an observed ranking is a property of the memory
architecture or of the harness assisting it.

## 3.6 Reproducibility, Pre-Registration and Artefact Integrity

Four controls support verification of the reported numbers and prevent the live
protocol from being tuned after its outcome is observed.

**Pre-registration.** The live protocol fixes its hypotheses, design and
analysis in advance, with the analysis code committed alongside the
registration. A run script freezes a protocol card recording the commit hash,
the cryptographic hash of the task file, the model, the provider, the
temperature and the condition flags, and refuses to begin a confirmatory run
against an uncommitted working tree. The confirmatory stage is thereby bound to
a specific state of both the code and the tasks.

**Deviation log.** Every change made after registration is recorded with a date
and a reason before any confirmatory result is read. The deviations logged to
date are predominantly harness-infrastructure corrections surfaced by a
validation pilot: a context window that silently truncated long prompts, an
early-finish path that allowed one architecture to leave the horizon before the
others, a phase checklist that miscounted a multi-instrument tool clause, and
retry budgets for a rate-limited inference endpoint. Each was corrected,
covered by a regression test, and disclosed rather than silently absorbed.

**Artefact integrity.** The implementation ships with a unit and integration
test suite together with static type checking. Among those tests is a
consistency guard that recomputes every results table in this thesis from its
committed source artefact and fails if any cell has drifted, so that the
written document and the underlying data cannot diverge unnoticed. Each table
caption names the command that regenerates it.

**Determinism and disclosure.** The deterministic protocol is exactly
reproducible. The live protocol is not, because model sampling is stochastic at
the temperature used; for that protocol, seeds, temperature and model
identifier are recorded per run, and single-run results are labelled as point
estimates rather than presented with intervals.

## 3.7 Ethical and Safety Considerations

The study involves no human participants and no personal data, so no ethical
clearance for human-subjects research was required. Three safety matters are
nonetheless relevant.

First, the live environment is a financial trading platform. Order placement is
disabled throughout the primary runs, and the agent is used strictly as a
memory-and-reporting workload. No claim is made about profitability, trading
skill or market forecasting, and the architecture should not be construed as a
financial product.

Second, memory gating is a reliability mechanism, not a security control. The
safety gates reduce the chance that stale, conflicting or poisoned items are
retrieved, but they are not a defence against application-level prompt
injection (Greshake et al., 2023), which requires controls outside the memory
subsystem.

Third, in any high-stakes deployment the architecture would require governance
beyond what is studied here, including monitoring and human approval in front
of consequential tool calls rather than only a gate on memory selection. This
is stated as a limitation of scope, not as an implemented feature.
