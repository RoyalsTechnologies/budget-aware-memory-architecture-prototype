# Learned (RL- or imitation-trained) memory and context managers for LLM agents, 2024–2026

Verification legend used throughout:
- **[F]** = verified by fetching the arXiv abstract or HTML page in this session (2026-10-20).
- **[S]** = search-result snippet or secondary aggregator only; not confirmed against the primary paper.
- **[PK]** = from the researcher's prior knowledge; NOT verified in this session. The report writer should treat these as leads to confirm, not as facts.

Six properties being scored:
(1) learned policy (RL or imitation); (2) explicit token budget as an input or condition; (3) interpretable teacher or heuristic used for distillation or initialisation; (4) hard constraints, action masking or fallback guarantees; (5) controls the whole prompt/context (vs only memory-store operations); (6) evaluated on tool-using agents (vs conversational or long-document QA).

## What does each named system learn, does any condition on a token budget, and does any use a teacher plus a safety fallback?

### Takeaway
Almost every 2025–2026 system in this space trains, end to end with RL (usually GRPO, PPO or DAPO variants), either memory-store operations (Memory-R1, Mem-α, AgeMem, RMM) or whole-context compression or folding (MEM1, MemAgent, ReSum, SUPO, Context-Folding, MemAct, CompactionRL). Only one, ContextBudget/BACM-RL (Apr 2026), puts the remaining token budget into the policy's state. Only one, ACON (ICML 2026), distills an interpretable, natural-language "teacher" (optimized compression guidelines) into a small model. None combines a teacher, distillation, RL with a cost term and a fallback to the teacher.

### Cited Findings

**Memory-store managers (operate on an external memory bank)**
- **Memory-R1** — "Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning", Sikuan Yan, Xiufeng Yang, Zuchao Huang, Ercong Nie, Zifeng Ding, Zonggen Li, Xiaowen Ma, Jinhe Bi, Kristian Kersting, Jeff Z. Pan, Hinrich Schütze, Volker Tresp, Yunpu Ma; arXiv 2508.19828 (v1 27 Aug 2025, v5 14 Jan 2026); no venue listed. **[F]**
  - It has two RL-fine-tuned agents. A Memory Manager chooses ADD, UPDATE, DELETE or NOOP, and an Answer Agent pre-selects relevant memory entries ("memory distillation") and reasons over them. Both are trained with PPO and GRPO using outcome-driven reward. — [arXiv 2508.19828](https://arxiv.org/abs/2508.19828) [F]
  - It uses only 152 training QA pairs and is evaluated on LoCoMo, MSC and LongMemEval at 3B–14B scales. The abstract mentions no token budget, teacher or constraints. — [arXiv 2508.19828](https://arxiv.org/abs/2508.19828) [F]
- **Mem-α (MemAlpha)** — "Mem-α: Learning Memory Construction via Reinforcement Learning", Yu Wang, Ryuichi Takanobu, Zhiqi Liang, Yuzhen Mao, Yuanzhe Hu, Julian McAuley, Xiaojian Wu; arXiv 2509.25911 (30 Sep 2025); no venue listed. **[F]**
  - It learns to build a memory with core, episodic and semantic components through memory-operation tools while processing sequential chunks. The reward comes from downstream QA accuracy over the full history. Trained on instances up to 30k tokens, it generalizes to more than 400k tokens (over 13x). The abstract mentions no budget or token-cost term. — [arXiv 2509.25911](https://arxiv.org/abs/2509.25911) [F]
  - Evaluation benchmark name (MemoryAgentBench) not confirmed in the fetched abstract. [PK]
- **AgeMem** — "Agentic Memory: Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents", Yi Yu et al. (Alibaba Group / Wuhan University); arXiv 2601.01885; an ACL 2026 long-paper listing exists (2026.acl-long.981). **[S]**
  - Long-term and short-term memory operations (keep, fetch, revise, compress, drop) are exposed as tool calls inside the agent's own policy. Training uses a three-stage progressive RL schedule and a step-wise GRPO variant to cope with sparse, delayed memory rewards. It reports gains on five long-horizon benchmarks and "more efficient use of context". — [arXiv HTML 2601.01885](https://arxiv.org/html/2601.01885v1); [ACL Anthology preview](https://preview.aclanthology.org/ingest-acl/2026.acl-long.981/) [S]
- **RMM** — "In Prospect and Retrospect: Reflective Memory Management for Long-term Personalized Dialogue Agents", Zhen Tan, Jun Yan, I-Hung Hsu, Rujun Han, Zifeng Wang, Long T. Le, Yiwen Song, Yanfei Chen, Hamid Palangi, George Lee, Anand Iyer, Tianlong Chen, Huan Liu, Chen-Yu Lee, Tomas Pfister; arXiv 2503.08026; **ACL 2025**. **[F]**
  - Prospective Reflection summarizes interactions at utterance, turn and session granularity into a memory bank. Retrospective Reflection refines retrieval with online RL, using the evidence the LLM cites as the signal. It reports more than 10% accuracy gain on LongMemEval over a no-memory-management baseline. The abstract does not confirm that the learned component is specifically a reranker. — [arXiv 2503.08026](https://arxiv.org/abs/2503.08026) [F]
- **Learn to Memorize** — "Learn to Memorize: Optimizing LLM-based Agents with Adaptive Memory Framework", Zeyu Zhang, Quanyu Dai, Rui Li, Xiaohe Bo, Xu Chen, Zhenhua Dong; arXiv 2508.16629 (15 Aug 2025); no venue listed. **[F]**
  - It learns three parts of memory: retrieval (an MoE gate function), utilization (a learnable aggregation) and storage (task-specific reflection). Optimization is off-policy and on-policy, and the work is framed as replacing expert-predefined memory mechanisms. The abstract names no benchmarks. — [arXiv 2508.16629](https://arxiv.org/abs/2508.16629) [F]
- **MemGen** — "MemGen: Weaving Generative Latent Memory for Self-Evolving Agents", Guibin Zhang, Muxin Fu, Shuicheng Yan; arXiv 2509.24704 (v2 12 Oct 2025); no venue listed. **[F]**
  - A memory trigger decides when to invoke memory, and a memory weaver turns the agent state into latent token memory. It reports up to +38.22% over ExpeL and AWM and up to +13.44% over GRPO across eight unnamed benchmarks. The abstract does not state the training method of each component. — [arXiv 2509.24704](https://arxiv.org/abs/2509.24704) [F]
- **A-MEM** (Xu et al., "A-MEM: Agentic Memory for LLM Agents", arXiv 2502.12110, NeurIPS 2025): Zettelkasten-style, LLM-driven note linking and evolution. It is not RL-trained and is listed here as a heuristic/agentic baseline. **[PK — not verified this session]**
- **MemoryOS** (Kang et al., arXiv 2506.06326, EMNLP 2025) and **MemOS** (Li et al., arXiv 2507.03724, plus an earlier short version 2505.22101): OS-style hierarchical memory systems with rule- or heat-based scheduling. They are not learned controllers. **[PK — not verified this session]**

**Whole-context managers (the policy rewrites, compresses or folds its own working context)**
- **MEM1** — "MEM1: Learning to Synergize Memory and Reasoning for Efficient Long-Horizon Agents", Zijian Zhou, Ao Qu, Zhaoxuan Wu, Sunghwan Kim, Alok Prakash, Daniela Rus, Jinhua Zhao, Bryan Kian Hsiang Low, Paul Pu Liang; arXiv 2506.15841 (v1 18 Jun 2025, v2 17 Jul 2025); no venue listed. **[F]**
  - End-to-end RL gives the agent constant memory. At each turn it updates a compact internal state that merges prior memory with the new observation and discards the rest. The authors build multi-turn training environments by composing datasets. It is evaluated on internal retrieval QA, open-domain web QA and multi-turn web shopping. MEM1-7B is reported at 3.5x the performance and 3.7x less memory than Qwen2.5-14B-Instruct on 16-objective multi-hop QA. — [arXiv 2506.15841](https://arxiv.org/abs/2506.15841) [F]
  - It uses a masked-trajectory / 2D attention-mask trick for policy optimization over pruned contexts, which is a training device and not a safety mask. [PK]
- **MemAgent** — "MemAgent: Reshaping Long-Context LLM with Multi-Conv RL-based Memory Agent", Hongli Yu, Tinghong Chen, Jiangtao Feng, Jiangjie Chen, Weinan Dai, Qiying Yu, Ya-Qin Zhang, Wei-Ying Ma, Jingjing Liu, Mingxuan Wang, Hao Zhou; arXiv 2507.02259; **ICLR 2026 (Oral)**. **[F]**
  - The agent reads text in segments and maintains a fixed-length memory with an overwrite strategy, giving linear complexity. Training is an extended DAPO with independent-context multi-conversation generation. Trained at 32K text with an 8K context, it extrapolates to 3.5M-token QA with under 5% loss and scores above 95% on 512K RULER. — [arXiv 2507.02259](https://arxiv.org/abs/2507.02259) [F]
- **ACON** — "ACON: Optimizing Context Compression for Long-horizon LLM Agents", Minki Kang, Wei-Ning Chen, Dongge Han, Huseyin A. Inan, Lukas Wutschitz, Yanzhi Chen, Robert Sim, Saravan Rajmohan (Microsoft); arXiv 2510.00615 (v1 1 Oct 2025, v3 1 Jun 2026); **ICML 2026**. **[F]**
  - It optimizes natural-language compression guidelines (no gradient) by failure analysis of agent trajectories, then distills the optimized compressor into smaller models. It compresses history and observations. Evaluation covers AppWorld, OfficeBench and Multi-objective QA. It reports 26–54% lower peak token usage with improved task success over compression baselines, and up to 46% gain for small LMs as agents. The abstract mentions no budget conditioning. — [arXiv 2510.00615](https://arxiv.org/abs/2510.00615) [F]
- **ReSum** — "ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization", Xixi Wu, Kuan Li, Yida Zhao, Liwen Zhang, Litu Ou, Huifeng Yin, Zhongwang Zhang, Xinmiao Yu, Dingchu Zhang, Yong Jiang, Pengjun Xie, Fei Huang, Minhao Cheng, Shuai Wang, Hong Cheng, Jingren Zhou (Alibaba Tongyi); arXiv 2509.13313 (v3 26 Mar 2026); no venue listed. **[F]**
  - Interaction history is periodically condensed by an external summary tool. ReSum-GRPO uses "advantage broadcasting" across segmented trajectories. It reports +4.5% over ReAct without training and a further +8.2% with ReSum-GRPO, and a 30B agent trained on 1K samples is competitive with leading open models. — [arXiv 2509.13313](https://arxiv.org/abs/2509.13313) [F]
- **SUPO** — "Scaling LLM Multi-turn RL with End-to-end Summarization-based Context Management", Miao Lu, Weiwei Sun, Weihua Du, Zhan Ling, Xuesong Yao, Kang Liu, Jiecao Chen; arXiv 2510.06727 (8 Oct 2025); no venue listed. **[F]**
  - The agent periodically compresses its tool-use history into LLM-generated summaries. A derived policy-gradient form optimizes tool use and summarization end to end. Evaluation covers interactive function-calling and search tasks. It reports higher success at the same or lower working context length, and raising the maximum number of summarization rounds at test time beyond the training value improves search performance further. — [arXiv 2510.06727](https://arxiv.org/abs/2510.06727) [F]
- **Context-Folding / FoldGRPO** — "Scaling Long-Horizon LLM Agent via Context-Folding", Weiwei Sun, Miao Lu, Zhan Ling, Kang Liu, Xuesong Yao, Yiming Yang, Jiecao Chen; arXiv 2510.11967 (13 Oct 2025); no venue listed. **[F]**
  - The agent branches into a sub-trajectory for a subtask and folds it into a short outcome summary on return. FoldGRPO is end-to-end RL with process rewards for decomposition and context management. The active context is about 10x smaller than ReAct. It matches or beats ReAct and beats summarization-based context management on Deep Research and SWE tasks. — [arXiv 2510.11967](https://arxiv.org/abs/2510.11967) [F]
  - A secondary review says the method alternates a planning state, where token-heavy tools are discouraged, and an execution state, where new branches are disabled. That is a form of state-dependent action restriction. — [Moonlight review](https://www.themoonlight.io/review/scaling-long-horizon-llm-agent-via-context-folding) [S]
  - Specific benchmarks (BrowseComp-Plus, SWE-Bench Verified). [PK]
- **AgentFold** — "AgentFold: Long-Horizon Web Agents with Proactive Context Management", arXiv 2510.24699 (Alibaba Tongyi). **[S]**
  - Each step emits a fold directive, an explanation and an action. Context stays around 7k tokens after 100 turns and scales to 500 turns. — [arXiv 2510.24699](https://arxiv.org/pdf/2510.24699) [S]
  - Trained by SFT on generated trajectories, not RL. Evaluated on BrowseComp, BrowseComp-ZH, WideSearch and GAIA. [PK]
- **MemAct** — "Memory as Action: Autonomous Context Curation for Long-Horizon Agentic Tasks", Yuxiang Zhang, Jiangming Shu, Ye Ma, Xueyuan Lin, Shangxi Wu, Jitao Sang; arXiv 2510.12635 (v3 7 May 2026); no venue listed. **[F]**
  - Working-context management is a learnable action: in-place deletion and insertion edits, trained end to end with "Dynamic Context Policy Optimization". MemAct-RL-14B matches models 16x larger and cuts average context length by 51%. The abstract mentions no budget conditioning. — [arXiv 2510.12635](https://arxiv.org/abs/2510.12635) [F]
- **CompactionRL** — "CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents", Yujiang Li, Zhenyu Hou, Yi Jing, Jie Tang, Yuxiao Dong; arXiv 2607.05378 (v1 6 Jul 2026, v2 1 Oct 2026); no venue listed. **[F]**
  - It jointly optimizes task execution and summary generation under compaction, using PPO-style token-level loss normalization and cross-segment GAE. On SWE-bench Verified and Terminal-Bench 2.0, GLM-4.5-Air reaches 66.4% and 26.2% (+6.6 and +4.9 points over the base model with inference-time compaction), and GLM-4.7-Flash reaches 56.0% and 20.2%. It is reportedly used in the GLM-5.2 RL pipeline. — [arXiv 2607.05378](https://arxiv.org/abs/2607.05378) [F]

**Teacher / fallback-style precedents (outside memory management)**
- Distill-then-RL with an LLM teacher: an IJCAI 2024 paper has a small student imitate an LLM teacher through a distillation loss and then shift weight toward the environment RL loss. — [IJCAI 2024, "Large Language Model as a Policy Teacher..."](https://www.ijcai.org/proceedings/2024/0627.pdf) [S]
- Learned escalation to a stronger model: R2V Agent learns when a small model should hand a step to a stronger LLM with a risk-calibrated router. It is a cost-aware fallback, not a memory controller. — [arXiv 2605.16604](https://arxiv.org/html/2605.16604) [S]

### Inferences
- In this literature the "teacher" is almost always absent. Policies are trained from a base or instruct model directly with RL (Memory-R1, MEM1, MemAgent, Mem-α, AgeMem, SUPO, FoldGRPO, MemAct, ContextBudget). The only interpretable teacher is ACON's natural-language guideline, distilled into a small compressor. ACON does not add an RL refinement stage, and it has no cost term or budget input.
- "Hard constraints" show up only as training devices: MEM1's attention masks [PK], Context-Folding's state-dependent tool restrictions [S], and ContextBudget's zero-reward-on-overflow plus a 1,000-token safety margin. None provides a deployment-time guarantee such as an action mask plus a fallback to an interpretable policy.
- The field splits cleanly. Memory-store managers (Memory-R1, Mem-α, RMM, Learn to Memorize) are evaluated on conversational or long-memory QA. Whole-context managers (MEM1, ReSum, SUPO, Context-Folding, AgentFold, MemAct, ACON, CompactionRL, ContextBudget) are evaluated on tool-using, search, coding or web agents.
- The student's action space is different from all of these. It selects memory items, sets retrieval width and switches context blocks, which is a selector/scorer over candidates. Every surveyed whole-context method instead generates text: summaries, folds, internal states or edits. That difference is a defensible point of novelty and a reason a small, cheap policy is plausible.

### Gaps
- Full-text checks of action masking, SFT warm-starts and reward terms were done only for ContextBudget. For the others, "no budget/teacher/mask" is based on abstracts. Some, such as AgeMem's stage 1 and AgentFold, may use SFT warm-starts that only the full paper would show.
- AgeMem, AgentFold, A-MEM, MemoryOS and MemOS were not fetched. Their details are snippet [S] or prior knowledge [PK].
- MemGen's training procedure (RL vs SFT for trigger and weaver) was not confirmed.

## Is there any learned controller for agent context that conditions on a budget value at inference time?

### Takeaway
Yes, one direct precedent: **ContextBudget / BACM-RL (arXiv 2604.01664, Apr 2026)**. It puts the remaining context budget (r_t = B − |C_t|) and the pending observation's length into the RL policy's state via a "Budget State Prompt". It trains with a curriculum that tightens the budget from 8k to 4k and evaluates at 16k, 8k and 4k. Its budget is a hard capacity constraint (overflow means zero reward), not a cost-preference knob, and its reward has no token-cost term. It also uses no teacher and no fallback. In reasoning, budget-conditioned RL already exists (BudgetThinker), and budget-awareness for agents is being studied (BAGEN), but neither targets memory or context selection.

### Cited Findings
- **ContextBudget** — "ContextBudget: Budget-Aware Context Management for Long-Horizon Search Agents", Yong Wu, YanZhao Zheng, TianZe Xu, ZhenTao Zhang, YuanQiang Yu, JiHuai Zhu, Chao Ma, BinBin Lin, BaoHua Dong, HangCheng Zhu, RuoHui Huang, Gang Yu; arXiv 2604.01664 (2 Apr 2026); no venue listed. **[F, abstract + HTML]**
  - It frames context management as a sequential decision problem under a context-budget constraint, in which the agent assesses the remaining budget before adding observations and decides when and how much to compress. — [arXiv 2604.01664](https://arxiv.org/abs/2604.01664) [F]
  - The state is b_t = (s_t, r_t, |o_t|), with r_t = B − |C_t|. The pending observation's size is visible but its content is hidden until after the compression decision. A "Budget State Prompt" gives current prompt length, estimated tool-response length, remaining tokens and percent, and a usable limit (max length minus a 1,000-token safety margin). — [arXiv HTML 2604.01664v1](https://arxiv.org/html/2604.01664v1) [F]
  - Actions over a buffer of K "commit blocks": Null (no compression), Partial (a subset of blocks) or Full (all blocks) aggregation into a merged summary. Compressions are capped at 10 per task. — [arXiv HTML](https://arxiv.org/html/2604.01664v1) [F]
  - Training is multi-turn GRPO (no critic, KL β=0.001, lr 1e-6, group size 5, 300 steps) in a 5-stage curriculum with max_model_len 8192 → 7168 → 6144 → 5120 → 4096. The reward is F1, and a rollout gets zero reward if any turn exceeds the stage budget. There is no explicit token-cost term, and no SFT or teacher initialization is described. — [arXiv HTML](https://arxiv.org/html/2604.01664v1) [F]
  - The paper evaluates at 16k, 8k and 4k but does not clearly say whether a single checkpoint is used for all budgets. Code is "future work". — [arXiv HTML](https://arxiv.org/html/2604.01664v1) [F]
- **BudgetThinker** (arXiv 2508.17196) conditions reasoning length on a budget by inserting control tokens that signal the remaining budget, trained with SFT then RL. It targets reasoning output tokens, not context or memory. — [arXiv 2508.17196](https://arxiv.org/pdf/2508.17196) [S]
- **BAGEN: Are LLM Agents Budget-Aware?** (arXiv 2606.00198; a related ICML 2026 listing is titled "Towards Budget-Aware Agents") proposes budget as a live control input and asks agents to estimate remaining spend. Task performance correlates only about 0.35 with budget awareness, and models are over-optimistic. Early stopping cuts tokens on failed runs by 28–64%, and SFT+RL improves early-stop and alert behaviour, but interval coverage caps at 47%. — [arXiv 2606.00198](https://arxiv.org/pdf/2606.00198); [ICML 2026 listing](https://icml.cc/virtual/2026/77029) [S]
- **SUPO** offers only a coarse test-time knob: the maximum number of summarization rounds, which improves search when raised beyond the training value. It is not a token-budget input. — [arXiv 2510.06727](https://arxiv.org/abs/2510.06727) [F]
- Length-conditioned RL in reasoning (L1 / LCPO, Aggarwal & Welleck, arXiv 2503.04697) is the methodological precedent for "one policy, budget in the prompt, reward = correctness − length deviation". [PK — not verified this session]

### Inferences
- The student's claim "one policy, told at run time to be cheap or thorough" overlaps with ContextBudget on property (2), so the paper must cite and differentiate from it. There are at least four differences: (a) ContextBudget's budget is a capacity ceiling, while the student's is a cost preference that also shapes the reward (success − λ·tokens); (b) ContextBudget has no teacher or imitation stage; (c) it has no deployment-time fallback, only zero training reward on overflow plus a safety margin; (d) its actions are summarization granularity, while the student's are selection of memory items, retrieval width and blocks.
- ContextBudget is a natural strong baseline for the student's evaluation, alongside MEM1 and ACON. It reuses the same MOQA composition protocol as MEM1.

### Gaps
- Whether ContextBudget uses one checkpoint across budgets (true budget conditioning) or per-budget training is not explicit in the fetched content.
- No paper was found that conditions a memory-retrieval policy (top-k or retrieval width) on a budget value. Searches for budget-conditioned RAG or adaptive retrieval width were not run within the call budget.

## How are these systems evaluated (benchmarks, baselines), and what cost/accuracy trade-offs do they report?

### Takeaway
Memory-store managers report accuracy on LoCoMo, MSC and LongMemEval with little cost accounting. Whole-context managers report accuracy alongside peak or active context length on multi-objective QA (MEM1 protocol), BrowseComp(-Plus), AppWorld, OfficeBench, SWE-bench Verified and Terminal-Bench. Only ContextBudget reports accuracy as a function of budget (16k/8k/4k). Nobody reports a full Pareto curve from a single budget-conditioned policy.

### Cited Findings
- Memory-R1: LoCoMo, MSC, LongMemEval at 3B–14B; accuracy only in the abstract. — [arXiv 2508.19828](https://arxiv.org/abs/2508.19828) [F]
- MEM1: 3.5x performance and 3.7x less memory than Qwen2.5-14B-Instruct on 16-objective QA, plus web QA and WebShop. Its multi-objective composition protocol has become a standard testbed. — [arXiv 2506.15841](https://arxiv.org/abs/2506.15841) [F]
- MemAgent: RULER (95%+ at 512K) and extrapolation to 3.5M-token QA with under 5% loss. — [arXiv 2507.02259](https://arxiv.org/abs/2507.02259) [F]
- ACON: 26–54% peak-token reduction while improving success on AppWorld, OfficeBench and MOQA. — [arXiv 2510.00615](https://arxiv.org/abs/2510.00615) [F]
- MemAct: 51% lower average context, and a 14B model matches models 16x larger. — [arXiv 2510.12635](https://arxiv.org/abs/2510.12635) [F]
- Context-Folding: about 10x smaller active context than ReAct at equal or better performance. — [arXiv 2510.11967](https://arxiv.org/abs/2510.11967) [F]
- AgentFold: about 7k tokens after 100 turns, scaling to 500 turns. — [arXiv 2510.24699](https://arxiv.org/pdf/2510.24699) [S]
- ContextBudget: baselines are ReAct, Search-R1, a reactive Summary agent, MEM1 and BACM without RL. On BrowseComp-Plus at 8k, the 7B model scores 0.127 vs MEM1 0.035 and Search-R1 0.099, and the 30B model scores 0.147, above Qwen3-235B-A22B with a 128k window (0.136). On 32-objective MOQA it scores 4.545 vs MEM1 0.909 (30B) and 2.938 vs 1.210 (7B). At a 4k budget it reports 2.06 vs 1.21 for the best baseline (about 1.7x; the abstract says 1.6x, a minor inconsistency). In the curriculum ablation, a static 8k schedule gives 1.391/1.319 at 16/32 objectives vs 4.011/2.938 progressive. It "stays nearly flat" as the budget drops from 16k to 4k while baselines degrade. — [arXiv HTML 2604.01664v1](https://arxiv.org/html/2604.01664v1) [F]; flatness claim — [alphaXiv summary](https://www.alphaxiv.org/de/abs/2604.01664) [S]
- CompactionRL: Pass@1 on SWE-bench Verified and Terminal-Bench 2.0 vs the base model with inference-time compaction (+4.9 to +6.7 points). — [arXiv 2607.05378](https://arxiv.org/abs/2607.05378) [F]
- RMM: more than 10% accuracy gain on LongMemEval. — [arXiv 2503.08026](https://arxiv.org/abs/2503.08026) [F]

### Inferences
- A budget-sweep evaluation with one policy (accuracy vs tokens across, for example, 2k–16k or several λ values) and a comparison against teacher-only, a fixed-budget RL policy (ContextBudget-style) and MEM1/ACON would be novel in presentation. It would also address the gap that existing work reports single operating points, apart from ContextBudget's three budgets.
- AppWorld and OfficeBench (via ACON) and MOQA plus BrowseComp-Plus (via MEM1 and ContextBudget) are the most comparable tool-agent testbeds.

### Gaps
- Exact baseline lists for Mem-α, AgeMem, MemGen, Learn to Memorize, ReSum and SUPO were not extracted, since the abstracts omit them.
- No safety or constraint-violation metrics (for example, the rate of exceeding budget at deployment) were found in any paper except ContextBudget's training-time overflow rule.

### Property table

Y = yes, N = no or not reported, P = partial. Verification tags refer to the paper overall.

| Paper (arXiv, venue) | (1) Learned policy | (2) Token budget as input | (3) Interpretable teacher / distillation | (4) Hard constraints / mask / fallback | (5) Whole context vs memory ops | (6) Tool-using agents vs conv. QA |
|---|---|---|---|---|---|---|
| Memory-R1 (2508.19828) [F] | Y (PPO/GRPO) | N | N | N (fixed op vocabulary only) | Memory ops (+ answer-side filtering) | Conv. QA (LoCoMo, MSC, LongMemEval) |
| MEM1 (2506.15841) [F] | Y (RL) | N (constant memory, not an input) | N | P (training attention mask) [PK] | Whole context (internal state) | Both: retrieval/web QA + WebShop |
| MemAgent (2507.02259, ICLR'26 Oral) [F] | Y (DAPO ext.) | N (fixed memory length) | N | N | Working memory for long docs | Long-doc QA (RULER) |
| ACON (2510.00615, ICML'26) [F] | P (guideline optimization + distillation to small model; no RL) | N | **Y** (NL guidelines distilled) | N | Whole context (history/observation compression) | Tool agents (AppWorld, OfficeBench) + MOQA |
| Mem-α (2509.25911) [F] | Y (RL) | N | N | N | Memory ops (core/episodic/semantic) | Memory QA |
| AgeMem (2601.01885, ACL'26) [S] | Y (3-stage step-wise GRPO) | N (not reported) | N (not reported) | N | P: LTM + STM (context) via tools | Long-horizon benchmarks (unnamed) |
| MemGen (2509.24704) [F] | P/unclear (trigger + weaver) | N | N | N | Latent memory insertion | Eight benchmarks (unnamed) |
| Learn to Memorize (2508.16629) [F] | Y (off/on-policy) | N | N | N | Memory retrieval/utilization/storage | Not named in abstract |
| RMM (2503.08026, ACL'25) [F] | P (online RL on retrieval) | N | N | N | Retrieval only | Dialogue (LongMemEval) |
| A-MEM (2502.12110, NeurIPS'25) [PK] | N | N | N (heuristic itself) | N | Memory ops | Conv. QA (LoCoMo) |
| MemoryOS / MemOS [PK] | N | N | N | N | Memory system | Conv. QA |
| ReSum (2509.13313) [F] | Y (ReSum-GRPO) | N | N | N | Whole context (summary) | Web search agents |
| SUPO (2510.06727) [F] | Y (SUPO) | N (fixed limit; max summary rounds as test-time knob) | N | N | Whole context (summary) | Function calling + search |
| Context-Folding (2510.11967) [F] | Y (FoldGRPO) | N | N | P (state-dependent tool restrictions) [S] | Whole context (branch/fold) | Deep research + SWE |
| AgentFold (2510.24699) [S] | P (SFT) [PK] | N | N | N | Whole context (fold) | Web agents |
| MemAct (2510.12635) [F] | Y (DCPO) | N | N | N | Whole context (in-place edits) | Long-horizon agentic tasks |
| CompactionRL (2607.05378) [F] | Y (PPO-style) | N (fixed budget) | N | N | Whole context (compaction) | Coding agents (SWE-bench V, Terminal-Bench 2) |
| **ContextBudget / BACM-RL (2604.01664)** [F] | Y (multi-turn GRPO + budget curriculum) | **Y** (remaining budget in state/prompt; eval 16k/8k/4k) | N | P (overflow → zero reward, 1k safety margin, ≤10 compressions; no fallback) | Whole context (block aggregation) | Search agents (MOQA, BrowseComp-Plus) |
| BudgetThinker (2508.17196) [S] | Y (SFT→RL) | Y (budget control tokens) | N | N | Reasoning length, not context | Math reasoning |
| BAGEN (2606.00198) [S] | P (SFT+RL estimator) | Y (budget as live input) | N | P (early-stop / alert) | Spend estimation, not context | Agents (Sokoban, Search-R1, SWE-bench, supply chain) |
| **Proposed (student)** | Y (IL → RL) | Y (budget-conditioned, cost-preference) | Y (utility-scoring teacher) | Y (action masks + teacher fallback) | Whole prompt (items, retrieval width, blocks) | Tool-using agents |

### Verdict
No paper found combines all six properties, and in particular none combines (2), (3) and (4). The closest prior works each cover a different slice:
- **ContextBudget (arXiv 2604.01664)** is the strongest overlap. It is a learned, RL-trained, budget-aware whole-context manager on tool and search agents. It lacks a teacher and imitation stage, a token-cost term in the reward (the budget is a hard ceiling, not a cheap-vs-thorough preference), and a deployment-time mask or fallback. Its actions also generate summaries rather than select items or retrieval width.
- **ACON (arXiv 2510.00615, ICML 2026)** is the closest on the teacher side. It distills an interpretable natural-language compression policy into a small model and is evaluated on tool agents with token-reduction results. It has no RL refinement, no budget input and no fallback.
- **MEM1, MemAct, Context-Folding, SUPO and CompactionRL** establish RL-trained whole-context management for agents. Memory-R1, Mem-α, AgeMem and RMM establish RL-trained memory-store operations, mostly on conversational QA.

Positioning advice (inference): the combination looks unpublished as of this search (2026-10-20), but the novelty is in the combination and the guarantees, not in any single ingredient. The paper should:
1. Cite ContextBudget explicitly as the first budget-aware RL context manager, and contrast capacity-constraint vs cost-preference conditioning.
2. Cite ACON as precedent for teacher distillation into small context managers.
3. Present the mask-plus-teacher-fallback safety guarantee and the single-policy Pareto sweep as the main distinctive contributions.

Residual risk: coverage was limited to roughly 20 searches and fetches. A 2026 paper combining imitation of a heuristic memory scorer with budget-conditioned RL could still exist under different terminology ("adaptive retrieval budget", "cost-aware RAG policy", "context selection controller"). A targeted follow-up search on those terms is recommended before submission.
