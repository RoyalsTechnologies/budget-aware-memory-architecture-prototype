# Fair, controlled comparison methodology for LLM agent memory (2022–2026): novelty check for BA-HAM's methodology

Scope: the thesis compares BA-HAM against Budgeted Retrieval (RAG), HiAgent and Agentic Plan Caching (APC), using:
(a) baselines rebuilt to their papers' specifications, with "mechanism tests" (unit tests that fail when a defining mechanism is removed) and adversarial fidelity audits;
(b) a "strict comparison mode": the same agent loop and harness for every architecture, checked by tests;
(c) pre-registration (H1 cost; H2 non-inferiority with a margin; Bonferroni-adjusted paired cluster bootstrap), frozen protocol cards with commit and task-file hashes, and public deviation logs.

Verification legend. **[V]** means I fetched the arXiv or official page in this session and confirmed the metadata. **[S]** means I saw it only in a search-result summary, so treat the details as unverified. **[B]** means it comes from background knowledge and the URL was not re-fetched; check before citing.

## Q1. Do unified frameworks or benchmarks compare memory systems under one harness, and do they check that the baselines are faithful?

### Takeaway
Yes, unified memory benchmarks and libraries exist, and several hold datasets, metrics, backbone and answer model constant across memory systems. None that I found reports systematic fidelity checks of its baseline implementations: no mechanism-removal tests and no audits against the original papers. The Mem0 vs Zep LoCoMo dispute shows that baseline misconfiguration is a live, recognised problem in this field.

### Cited Findings
- **MemoryAgentBench.** "Evaluating Memory in LLM Agents via Incremental Multi-Turn Interactions", Yuanzhe Hu, Yu Wang, Julian McAuley. arXiv:2507.05257 (v1 Jul 2025, v4 Jun 2026). The arXiv page lists no venue. A UCSD-hosted review file is named "iclr26c", which suggests an ICLR 2026 submission (unconfirmed). It converts long-context datasets into incremental multi-turn interactions covering four competencies: accurate retrieval, test-time learning, long-range understanding and selective forgetting. It evaluates context-based, RAG and external-memory/tool agents. The abstract says nothing about fidelity checks, fixed prompts or significance tests. Covers part of (b): shared datasets and protocol. Does not cover (a) or (c). — [V] [arXiv](https://arxiv.org/abs/2507.05257); [review file](https://cseweb.ucsd.edu/~jmcauley/reviews/iclr26c.pdf)
- **EvoMemBench.** "EvoMemBench: Benchmarking Agent Memory from a Self-Evolving Perspective", Yuyao Wang, Zhongjian Zhang, Mo Chi, Kaichi Yu, Yuhan Li, Miao Peng, Bing Tong, Chen Zhang, Yan Zhou, Jia Li. arXiv:2605.18421 (May 2026, v2 Jun 2026), no venue. It compares 15 memory methods with long-context baselines "under a standardized protocol" and finds that long-context baselines stay highly competitive and no single memory form wins everywhere. The abstract does not say whether the methods were reimplemented, whether fidelity was checked, or whether statistics were tested. Covers part of (b). — [V] [arXiv](https://arxiv.org/abs/2605.18421)
- **MemTools.** "MemTools: A Unified Research Framework for Interoperable Agent Memory", Chengfeng Zhao, Jinhui Chen, Sirui Liang, Shizhu He, Yequan Wang, Jun Zhao, Kang Liu. arXiv:2607.21404 (Jul 2026), marked "work in progress". It standardises the memory lifecycle through declarative data contracts, separates datasets from execution protocols, and argues that existing implementations are "tightly coupled to their host architectures". The abstract mentions no fidelity verification and no statistics. This is the closest relative of the "same harness, swappable memory" idea in (b). — [V] [arXiv](https://arxiv.org/abs/2607.21404)
- **AgentMemBench.** "AgentMemBench: A Systematic Benchmark for Evaluating Long-Term Memory Management Strategies in Conversational AI Agents", arXiv:2608.00009. Five strategies (windowing, key-value store, graph, summarisation, web-augmented) are evaluated "under identical conditions", with efficiency reported alongside quality. The search tool flagged its metadata as unusual. — [S] [arXiv HTML](https://arxiv.org/html/2608.00009v1)
- **EverMind unified evaluation (Nov 2025, vendor blog).** EverOS, Mem0, MemOS, Zep and MemU were run with the same datasets, metrics and answer model. The vendor's own system is among those compared. — [S] [EverMind blog](https://evermind.ai/blogs/a-unified-evaluation-framework-for-ai-memory-systems)
- **Mem0 vs Zep dispute.** Zep's rebuttal argues that Mem0's paper misconfigured Zep. Zep reports 75.14% ± 0.17 J under a corrected setup, against the 65.99% that Mem0 reported for Zep. Mem0's own comparison page acknowledges "an active methodology dispute" over LoCoMo. This is direct evidence that baseline-fidelity failures change the conclusions of memory comparisons. — [S] [Zep blog](https://blog.getzep.com/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/); [Mem0 page](https://mem0.ai/blog/zep-vs-mem0-which-ai-memory-layer-should-you-choose)
- **Mem0 paper.** "Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory", Chhikara, Khant, Aryan, Singh, Yadav. arXiv:2504.19413 (2025). It compares Mem0 with several baselines on LoCoMo; a secondary source says it appeared at ECAI 2025. — [B] [arXiv](https://arxiv.org/abs/2504.19413)
- **LoCoMo.** "Evaluating Very Long-Term Conversational Memory of LLM Agents", Maharana, Lee, Tulyakov, Bansal, Barbieri, Fang. ACL 2024. A dataset and benchmark; not a fidelity-checked comparison of memory architectures. — [B] [arXiv 2402.17753](https://arxiv.org/abs/2402.17753)
- **LongMemEval.** "LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory", Di Wu et al. ICLR 2025. A benchmark that also proposes a design-space decomposition of memory (indexing, retrieval, reading). — [B] [arXiv 2410.10813](https://arxiv.org/abs/2410.10813)
- **MemBench.** "MemBench: Towards More Comprehensive Evaluation on the Memory of LLM-based Agents", Haoran Tan et al. Findings of ACL 2025. Evaluates several memory mechanisms on effectiveness, efficiency and capacity. — [B] [arXiv 2506.21605](https://arxiv.org/abs/2506.21605)
- **MemoryBench.** "MemoryBench: A Benchmark for Memory and Continual Learning in LLM Systems", Qingyao Ai et al. 2025. — [B] [arXiv 2510.17281](https://arxiv.org/abs/2510.17281)
- **MemEngine.** "MemEngine: A Unified and Modular Library for Developing Advanced Memory of LLM-based Agents", Zeyu Zhang et al. 2025 (WWW 2025 companion). It reimplements many published memory models (e.g. MemoryBank, Generative Agents, MemGPT-style) inside one modular library. I am not aware of any reported fidelity tests. — [B] [arXiv 2505.02099](https://arxiv.org/abs/2505.02099)
- **MemOS.** "MemOS: A Memory OS for AI System", Zhiyu Li et al. 2025. A system paper evaluated on LoCoMo against other memory systems. — [B] [arXiv 2507.03724](https://arxiv.org/abs/2507.03724)
- **Surveys.**
  - "A Survey on the Memory Mechanism of Large Language Model based Agents", Zeyu Zhang et al. 2024. — [B] [arXiv 2404.13501](https://arxiv.org/abs/2404.13501)
  - "Rethinking Memory in AI: Taxonomy, Operations, Topics, and Future Directions", Yiming Du et al. 2025. — [B] [arXiv 2505.00675](https://arxiv.org/abs/2505.00675)
  - "Memory for Autonomous LLM Agents: Mechanisms, Evaluation, and Emerging Frontiers" (2026). It notes that each benchmark uses its own datasets, metrics and protocols, which makes cross-paper comparison unreliable. — [S] [arXiv 2603.07670](https://arxiv.org/html/2603.07670v1)
- **Letta.** "Benchmarking AI Agent Memory: Is a Filesystem All You Need?" (blog, Aug 2025). A simple filesystem agent scored competitively on LoCoMo, which questions whether specialised memory tools beat simple baselines under a shared agent. — [B] [Letta blog](https://www.letta.com/blog/benchmarking-ai-agent-memory)
- **AgentBoard.** "AgentBoard: An Analytical Evaluation Board of Multi-turn LLM Agents", Chang Ma et al. NeurIPS 2024 Datasets & Benchmarks. A unified multi-turn agent evaluation with a progress-rate metric. It is not specific to memory. — [B] [arXiv 2401.13178](https://arxiv.org/abs/2401.13178)

### Inferences
- "Hold the benchmark, metrics and backbone fixed and swap the memory module" is established practice (MemoryAgentBench, EvoMemBench, MemBench, MemEngine, MemTools, vendor evaluations). The thesis cannot claim the shared-harness idea as new.
- Across the sources checked, I found no memory benchmark that verifies its reimplemented baselines. None ships tests that fail when a defining mechanism is removed, and none runs adversarial fidelity audits. The Zep/Mem0 dispute is a citable motivation for exactly this gap.
- Most unified memory benchmarks target conversational QA (LoCoMo, LongMemEval). The thesis compares agentic task-execution memory (HiAgent, APC) under budget, which is a less crowded comparison setting.

### Gaps
- I did not read the full texts of MemoryAgentBench, EvoMemBench, MemTools or MemBench. Their appendices might describe sanity checks of the baselines, so "no fidelity checks" is based on abstracts and should be checked in the full papers.
- I could not verify the AgentMemBench metadata.

## Q2. Do agent-evaluation methodology papers address harness and scaffold confounds?

### Takeaway
Yes, extensively, and by 2026 this is well established. Kapoor et al., HAL, ABC, Inspect, the lm-eval-harness lessons paper and several 2026 scaffold-sensitivity papers all show that the harness or scaffold is a major confound and recommend standardising or disclosing it. Most of this work concerns comparing *models* under one scaffold. The thesis's variant compares *memory architectures* inside one fixed loop, with a test suite enforcing invariants such as "no harness steering". That variant is a specific application, not a new principle.

### Cited Findings
- **"AI Agents That Matter"**, Sayash Kapoor, Benedikt Stroebl, Zachary S. Siegel, Nitya Nadgir, Arvind Narayanan. 2024 (TMLR). It argues for cost-controlled evaluation (Pareto accuracy vs cost), joint optimisation of cost and accuracy, and standardised, reproducible agent evaluation. This supports the thesis's cost hypothesis H1 and the use of cost as a first-class outcome. — [B] [arXiv 2407.01502](https://arxiv.org/abs/2407.01502)
- **HAL.** "Holistic Agent Leaderboard: The Missing Infrastructure for AI Agent Evaluation", Sayash Kapoor, Benedikt Stroebl, Peter Kirgis, …, Arvind Narayanan (31 authors). arXiv:2510.11977 (Oct 2025). It provides a standardised harness that runs evaluations in parallel across hundreds of VMs, with 21,730 rollouts costing about $40,000, and analyses results across models, scaffolds and benchmarks. The abstract mentions no pre-registration, reimplementation-fidelity checks or statistical tests. Covers (b) for models and scaffolds. — [V] [arXiv](https://arxiv.org/abs/2510.11977)
- **ABC.** "Establishing Best Practices for Building Rigorous Agentic Benchmarks", Yuxuan Zhu et al. (25 authors, including Daniel Kang, Percy Liang and Ion Stoica). arXiv:2507.02825 (Jul 2025, v5 Aug 2025). It introduces the Agentic Benchmark Checklist, which targets flaws in task setup and reward design. — [V] [arXiv](https://arxiv.org/abs/2507.02825). From background knowledge, the checklist is organised into task validity, outcome validity and benchmark reporting. It is about benchmark construction, not about faithful baselines or pre-registration. — [B]
- **"Stop Comparing LLM Agents Without Disclosing the Harness"**, Yunbei Zhang, Janet Wang, Yingqiang Ge, Weijie Xu, Jihun Hamm, Chandan K. Reddy. arXiv:2605.23950 (May 2026), position paper. It argues that the harness often matters more than the model on long-horizon tasks, proposes a disclosure standard and a variance-decomposition protocol, and reports harness-induced variance that exceeds model variance, including reversals in model rankings. — [V] [arXiv](https://arxiv.org/abs/2605.23950). A search summary added that Claude Opus 4.5 scored 45.9% on SWE-bench Pro under a standardised scaffold versus 55.4% under Claude Code. — [S]
- **"The Scaffold Effect in Coding Agents: Harness Choice as a Hidden Variable in Coding-Agent Evaluation"** (ICML 2026 listing). Harness choice changed tokens per solved task by up to 40×, while within-model pass-rate differences stayed within 0–8 points. — [S] [arXiv 2607.22585](https://arxiv.org/pdf/2607.22585); [ICML](https://icml.cc/virtual/2026/82739)
- **"The Double Measurement Confound in Agent Benchmarks: De-Scaffolding, Ground-Truth Scoring, and Reliability Beyond the Mean"** (2026). Changing only the scaffold on τ-bench moved one model's score by up to 0.267 and changed model rankings. The emphasis on scoring against ground truth parallels the thesis's "scoring on the model's own answer". — [S] [arXiv 2609.09218](https://arxiv.org/pdf/2609.09218)
- **An ICLR 2026 paper** (title not captured) found that only 2 of the benchmarks it examined had been run with the same scaffold across 4 or more models. — [S] [ICLR proceedings PDF](https://proceedings.iclr.cc/paper_files/paper/2026/file/a0928f924a344aaebbb7f6cd8d56e34c-Paper-Conference.pdf)
- **Inspect AI** (UK AI Security Institute). An open-source framework that standardises solvers, scorers and tools for LLM and agent evaluations. — [B] [inspect.aisi.org.uk](https://inspect.aisi.org.uk/)
- **"Lessons from the Trenches on Reproducible Evaluation of Language Models"**, Stella Biderman et al. 2024 (lm-evaluation-harness). It shows that small implementation details (prompt format, answer extraction) change scores, and argues for shared harnesses and transparent reporting. — [B] [arXiv 2405.14782](https://arxiv.org/abs/2405.14782)

### Inferences
- "Run every system in the same harness" is established, citable best practice. The thesis should cite HAL, Kapoor et al. 2024 and the 2026 harness papers as precedent rather than claim it.
- What may be specific to the thesis is treating harness equivalence as a *tested invariant* across memory architectures: tests asserting the same goal message, the same tool output, the same horizon rule, scoring on the model's own answer, and no harness steering. The papers above recommend disclosure or a standard harness. I found none that ships invariant tests proving that each compared system receives identical inputs.

### Gaps
- I did not read the full text of the ABC checklist or HAL to confirm whether either includes harness-equivalence tests.
- The 2607.xxxx and 2609.xxxx scaffold papers were seen only in search summaries.

## Q3. Is pre-registration used in NLP, ML and LLM-agent research?

### Takeaway
Yes. It is advocated (NAACL 2021, ICML 2026 position paper), it has had dedicated venues (NeurIPS 2020 and 2021 pre-registration workshops, published in PMLR), and by 2026 a growing set of LLM and agent preprints report pre-registered hypotheses, sometimes with git-based or timestamped registrations. Pre-registration is not new. Combining it with frozen protocol cards (commit and task-file hashes) and public deviation logs for an agent-memory comparison is uncommon but has close 2026 precedents.

### Cited Findings
- **"Preregistering NLP Research"**, Emiel van Miltenburg, Chris van der Lee, Emiel Krahmer. NAACL 2021. It argues for preregistration and registered reports in NLP and gives question sets for different study types. — [V via search] [arXiv 2103.06944](https://arxiv.org/abs/2103.06944); [ACL Anthology](https://aclanthology.org/2021.naacl-main.51)
- **NeurIPS 2020 Workshop on Pre-registration in Machine Learning**, editors Luca Bertinetto, João F. Henriques, Samuel Albanie, Michela Paganini, Gül Varol. PMLR vol. 148 (2021). Papers were peer-reviewed on their proposal before any results existed. — [V via search] [PMLR 148](https://proceedings.mlr.press/v148/); [preface](https://proceedings.mlr.press/v148/bertinetto21a.html)
- **NeurIPS 2021 pre-registration workshop**, preface by Albanie, Henriques, Bertinetto, Hernández-García, Doughty, Varol. PMLR vol. 181. It describes itself as building on the 2020 pilot. — [V via search] [PMLR 181 preface](https://proceedings.mlr.press/v181/albanie22a.html); [NeurIPS 2021 workshop page](https://nips.cc/virtual/2021/workshop/21885)
- **ICCV 2019 workshop** "Should We Preregister Experiments in Computer Vision?". An earlier venue for the same idea. — [S] [call for papers](https://conferences.visionbib.com/2019/prereg-iccv-10-19-call.html)
- **"Preregistration for Experiments with AI Agents"**, Michelle Vaccaro. arXiv:2606.11217 (May 2026), ICML 2026 Spotlight position paper. It catalogues researcher degrees of freedom specific to agent experiments (model selection, prompt wording, settings, outcome-contingent redesign) and proposes a preregistration template. A search summary says the template requires disclosure of pilot-testing history. This is the closest direct precedent for (c). — [V] [arXiv](https://arxiv.org/abs/2606.11217)
- **"Mitigating LLM-based p-Hacking by Preregistering for the Next LLM"** (arXiv:2606.27687). Proposes preregistering prompts, decoding parameters and the eligible-model set, then evaluating on the first model released afterwards. — [S] [arXiv HTML](https://arxiv.org/html/2606.27687v1)
- **2026 preprints reporting pre-registered LLM or agent experiments** — all [S], seen only in search summaries:
  - arXiv:2609.23270, "Specification Before Generation: A Pre-Registered, Five-Model Paired Evaluation…". Fixed hypotheses, refuters, protocol and analysis, with dated addenda. [link](https://arxiv.org/pdf/2609.23270)
  - arXiv:2608.10314. Preregistration sealed with RFC 3161 and OpenTimestamps timestamps; the preregistered conjunction came back "NOT_SUPPORTED". [link](https://arxiv.org/pdf/2608.10314)
  - arXiv:2608.12895, "Agent Behavioral Contracts II". Pre-registered in a git repository, and the authors acknowledge this is weaker than an external registry. [link](https://arxiv.org/pdf/2608.12895)
  - arXiv:2607.24339, "Gubernaut". A locked pre-registration before each run. [link](https://arxiv.org/pdf/2607.24339)
  - sciagent, a GitHub benchmark described as "deterministic, preregistered, content-addressed". [GitHub](https://github.com/ebinezer-rajaram/sciagent)
- **Related ML methodology on researcher degrees of freedom and reporting:**
  - Ulmer et al., "Experimental Standards for Deep Learning in Natural Language Processing Research", Findings of EMNLP 2022. — [B] [arXiv 2204.06251](https://arxiv.org/abs/2204.06251)
  - Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks", MLSys 2021. — [B] [arXiv 2103.03098](https://arxiv.org/abs/2103.03098)

### Inferences
- Pre-registration in ML, NLP and LLM-agent work is established as an idea and increasingly common in 2026 preprints. The thesis should present its use as *adopting* the practice, citing van Miltenburg et al. 2021, the PMLR 148/181 workshops and Vaccaro 2026.
- Hash-pinning the protocol (commit hash plus task-file hashes) is similar in spirit to the content-addressed and timestamped registrations above. A git-only registration has the weakness that ABC II acknowledges; the thesis should mention whether its registration is external (e.g. OSF) or repository-internal.

### Gaps
- I found no OSF-registered agent-*memory* study.
- I could not confirm whether Vaccaro's template includes deviation logs or harness specification fields.

## Q4. Is non-inferiority testing with a margin used in ML and LLM evaluation?

### Takeaway
It is rare, but it does appear. A few 2026 LLM-evaluation papers use pre-registered equivalence or non-inferiority designs (TOST with a fixed margin, Holm-corrected). The statistical toolkit the thesis relies on (paired designs, clustered errors, power) is well documented for LLM evals by Miller 2024. I found no agent-memory paper using a non-inferiority margin.

### Cited Findings
- **"Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations"**, Evan Miller (Anthropic). arXiv:2411.00640 (2024). It recommends clustered standard errors for non-independent questions, paired-difference tests when models share a question set, and power analysis. Anthropic's companion post reports that clustered SEs can be over 3× the naive SEs. This is direct precedent for the thesis's paired cluster bootstrap. — [V via search] [arXiv](https://arxiv.org/abs/2411.00640); [Anthropic post](https://anthropic.com/research/statistical-approach-to-model-evals)
- **"When Does Latent Communication Pay? A Causal Audit of Relayed KV Caches in Multi-Agent LLMs"** (arXiv:2608.04893). Uses a TOST equivalence design with a pre-registered ±2.8-point margin and Holm correction, and reports smaller margins only descriptively. — [S] [arXiv](https://arxiv.org/pdf/2608.04893)
- **"When Top-k Truncation Is Not the Bottleneck: An Equivalence-Test Audit of LLM Logprob Calibration"** (ICML 2026). Argues that a margin fixed in advance and paired inference are what turn LLM audits into more than "small p-value somewhere". — [S] [ICML](https://icml.cc/virtual/2026/79993)
- **"Statistical Methods for Multiple Language Model Comparison on a Shared Evaluation"** (arXiv:2608.22659). Builds on Miller's paired standard error. — [S] [arXiv](https://arxiv.org/pdf/2608.22659)
- **Margin choice.** No gold-standard rule exists; it is a domain or product decision about the largest acceptable deterioration. Sources: clinical-trial protocol practice ([NCT05603923 SAP](https://cdn.clinicaltrials.gov/large-docs/23/NCT05603923/Prot_SAP_000.pdf)) and A/B-testing guardrail practice ([Spotify Confidence glossary](https://confidence.spotify.com/glossary/non-inferiority-margin)). — [S]
- **Significance testing in NLP generally:** Dror, Baumer, Shlomov, Reichart, "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing", ACL 2018. — [B] [ACL Anthology](https://aclanthology.org/P18-1128/)

### Inferences
- Non-inferiority/equivalence testing with a pre-registered margin is an emerging but uncommon practice in LLM evaluation (2026 preprints). Applying it to "a cheaper memory architecture is not worse than baselines by more than δ" appears uncommon in agent-memory work. This is a reasonable *distinctive application*, not a methodological invention.
- The thesis should justify δ on domain grounds (an acceptable task-success loss given the cost saving), which matches clinical and A/B-testing guidance.

### Gaps
- The four 2026 LLM equivalence/NI papers were seen only via search summaries, so their exact authors are unverified.
- I found no source using Bonferroni-adjusted *cluster bootstrap* NI tests for agents specifically.

## Q5. Is there work testing that baseline implementations keep their defining mechanisms?

### Takeaway
The *problem* is well documented: implementation details change results, and careless reimplementations make baselines invalid (Henderson 2018, Engstrom 2020, Ferrari Dacrema 2019, Zep vs Mem0). The *practice* of shipping unit tests that fail when a baseline's defining mechanism is ablated ("mechanism tests"), plus adversarial fidelity audits, did not turn up in any source I found for LLM agents or agent memory. This is the most distinctive element of the thesis methodology.

### Cited Findings
- **Engstrom et al., "Implementation Matters in Deep Policy Gradients: A Case Study on PPO and TRPO"**, ICLR 2020. Code-level optimisations, not the headline algorithm, explain much of PPO's advantage. — [B] [arXiv 2005.12729](https://arxiv.org/abs/2005.12729)
- **Henderson et al., "Deep Reinforcement Learning that Matters"**, AAAI 2018. Baseline implementations and seeds produce significantly different results. — [B] [arXiv 1709.06560](https://arxiv.org/abs/1709.06560)
- **Ferrari Dacrema, Cremonesi, Jannach, "Are We Really Making Much Progress? A Worrying Analysis of Recent Neural Recommendation Approaches"**, RecSys 2019. Properly tuned simple baselines often beat the new methods, and many results could not be reproduced. — [B] [arXiv 1907.06902](https://arxiv.org/abs/1907.06902)
- **"Examining the Effect of Implementation Factors on Deep Learning Reproducibility"** (2023). Over 780 runs, accuracy varied by more than 6% on the same deterministic examples across hardware and software environments. — [V via search] [arXiv 2312.06633](https://arxiv.org/abs/2312.06633)
- **Chainer/ChainerCV** (arXiv:1908.00213). Argues that reimplementations drifting from the original logic or hyperparameters are useless as baselines. — [S] [arXiv](https://arxiv.org/pdf/1908.00213)
- **Fathom** (arXiv:1608.06581). Describes adopting, translating, or building and *validating* reference implementations from paper descriptions. — [S] [arXiv](https://arxiv.org/pdf/1608.06581)
- **Mem0 vs Zep.** The dispute over a misconfigured baseline in agent memory (see Q1). — [S] [Zep blog](https://blog.getzep.com/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/)
- **MemTools** notes that memory-method implementations are tightly coupled to their host architectures, which makes faithful transplantation into a common framework non-trivial. — [V] [arXiv](https://arxiv.org/abs/2607.21404)

### Inferences
- Mechanism tests are conceptually close to *mutation testing* from software engineering: a test suite is adequate if it "kills" mutants where a key component is removed. The thesis could cite mutation testing as the conceptual ancestor; I did not fetch a mutation-testing source this session.
- None of the unified memory frameworks (MemEngine, MemTools, EvoMemBench, MemoryAgentBench) states that it tests for preservation of mechanisms, as far as their abstracts show.

### Gaps
- My search covered only general ML reproducibility and the memory benchmarks' abstracts. A targeted search of software-engineering-for-ML venues (ICSE, FSE, MLSys) for "ablation-based tests" of reimplementations was not done.
- Full-text appendices of the memory benchmarks might contain sanity checks, so this is not confirmed absent.

## Q6. Verdict: how novel is the combination, and what wording is safe for the thesis?

### Takeaway
**Combination: partially covered, so novel only as a specific integration.** Every individual principle has precedent: the shared harness, pre-registration, paired and clustered statistics, NI margins, and concern about baseline fidelity. No source found combines (a) mechanism-tested, fidelity-audited reimplementations of agent-memory baselines, (b) a harness-equivalence mode enforced by tests, and (c) pre-registered cost and non-inferiority hypotheses with hash-frozen protocol cards and public deviation logs, in an agent-memory comparison.

### Cited Findings
| Element | What already exists | Status |
|---|---|---|
| (a) Faithful reimplementation, mechanism tests, fidelity audits | Implementation-sensitivity is well documented: [Engstrom 2020](https://arxiv.org/abs/2005.12729), [Henderson 2018](https://arxiv.org/abs/1709.06560), [Ferrari Dacrema 2019](https://arxiv.org/abs/1907.06902). Memory-specific misconfiguration dispute: [Zep blog](https://blog.getzep.com/lies-damn-lies-statistics-is-mem0-really-sota-in-agent-memory/). Unified reimplementation libraries exist ([MemEngine](https://arxiv.org/abs/2505.02099), [MemTools](https://arxiv.org/abs/2607.21404)), but none found reports mechanism-removal tests or audits. | **Distinctive / novel as a practice** (moderate confidence; full texts not checked) |
| (b) Strict comparison mode (identical loop, enforced by tests) | Shared or standardised harness: [HAL](https://arxiv.org/abs/2510.11977), [Kapoor 2024](https://arxiv.org/abs/2407.01502), [Inspect](https://inspect.aisi.org.uk/), [Biderman 2024](https://arxiv.org/abs/2405.14782). Locked or disclosed harness: [Zhang et al. 2026](https://arxiv.org/abs/2605.23950). Memory benchmarks using a standardised protocol: [MemoryAgentBench](https://arxiv.org/abs/2507.05257), [EvoMemBench](https://arxiv.org/abs/2605.18421). | **Already established in principle.** Only the test-enforced invariants are distinctive. |
| (c) Pre-registration, NI margin, paired cluster bootstrap, hashed protocol cards, deviation logs | [van Miltenburg 2021](https://arxiv.org/abs/2103.06944); [PMLR 148](https://proceedings.mlr.press/v148/) and [PMLR 181](https://proceedings.mlr.press/v181/albanie22a.html); [Vaccaro 2026 ICML](https://arxiv.org/abs/2606.11217); [Miller 2024](https://arxiv.org/abs/2411.00640); 2026 TOST/NI LLM preprints ([2608.04893](https://arxiv.org/pdf/2608.04893), [ICML 2026](https://icml.cc/virtual/2026/79993)); timestamped and git registrations ([2608.10314](https://arxiv.org/pdf/2608.10314), [2608.12895](https://arxiv.org/pdf/2608.12895)) | **Partially covered.** Each component exists. Applying it to agent-memory comparison is uncommon. |
| Combination (a)+(b)+(c) for agent memory | No source found | **Novel as an integrated protocol** (low-to-moderate confidence; absence of evidence) |

### Inferences
**Safe wording for the thesis:**
- Use: "We integrate established practices for controlled comparison: a shared evaluation harness [HAL; Kapoor et al. 2024], pre-registration [van Miltenburg et al. 2021; Vaccaro 2026], and paired, clustered inference [Miller 2024]. We add two safeguards that, to our knowledge, have not been reported for agent-memory comparisons: mechanism tests that fail when a baseline's defining mechanism is removed, and test-enforced harness equivalence across architectures."
- Use: "To our knowledge, this is the first agent-memory comparison to pre-register a non-inferiority hypothesis with a fixed margin."
- Avoid: "a new fair-comparison methodology" or "we introduce controlled comparison/pre-registration for agents". Those claims are contradicted by HAL, the harness-disclosure papers and Vaccaro 2026.
- Prefer: "a fidelity-verified, pre-registered comparison protocol for agent memory architectures", framed as a contribution of *rigour and integration*, with "to our knowledge" and a dated literature cut-off (October 2026).
- Motivate (a) explicitly with the Mem0/Zep LoCoMo dispute and implementation-sensitivity results. Motivate (b) with the harness-variance and ranking-reversal findings (Zhang et al. 2026; the scaffold-effect papers).
- State the registration's strength honestly: if it lives only in git with hashes, note that this is weaker than an external timestamped registry, as Agent Behavioral Contracts II acknowledges.

### Gaps
- The novelty verdict for (a) and for the combination rests on abstracts and search summaries. Before submission, check the full texts of MemoryAgentBench, EvoMemBench, MemTools, MemEngine and the ABC checklist for any baseline-fidelity or harness-equivalence tests.
- Authors of several 2026 preprints ([S] items) are unverified.
