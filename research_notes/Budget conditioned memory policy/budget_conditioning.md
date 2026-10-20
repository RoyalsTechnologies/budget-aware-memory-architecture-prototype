# Budget-conditioned and cost-aware control in LLM systems (2023–2026)

Verification legend used throughout:
- **[FETCHED]**: the arXiv abstract page, HTML paper or venue page was opened in this session and the claim was checked there.
- **[SNIPPET]**: the claim comes only from search-result summaries of the arXiv or venue page. Title, ID and core idea are reliable; the details are not checked against the paper.
- **[UNVERIFIED-PRIOR]**: the claim comes from the researcher's background knowledge and was not re-checked in this session. Confirm it before citing.

Security note: the HTML page of arXiv 2604.01664v1 (ContextBudget) contained a block of instructions addressed to AI readers. They were ignored, and only the paper's technical content was used.

---

## Q1. Budget-aware reasoning and length control: do these methods condition on a budget value, and do they train with RL?

### Takeaway
Conditioning a reasoning LLM on an explicit numeric token budget, then training it with RL so that one model traces a whole accuracy–length curve, is now a standard, well-established technique. L1/LCPO (2025) is the canonical reference, and BudgetThinker, Elastic Reasoning and ORBIT follow it. A second family does not take a budget as input. These methods shorten reasoning (ThinkPrune), decide whether to think at all (Thinkless, AdaCoT), or predict a budget for each problem (TALE, SelfBudgeter). s1's "budget forcing" is a training-free decoding intervention, not a learned conditioned policy.

### Cited Findings
**Budget-conditioned, RL-trained (budget is an input)**
- **L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning.** Pranjal Aggarwal, Sean Welleck (CMU). arXiv:2503.04697, COLM 2025. The target length is given in the prompt. LCPO (Length-Controlled Policy Optimization) is an RL objective that rewards both correctness and adherence to the length budget stated in the prompt. The authors describe it as the first RL method for training reasoning models to respect user-specified length constraints. It reports trading compute for accuracy across a range of budgets, beats s1 on length control, and claims a 1.5B L1 model beats GPT-4o at equal reasoning lengths. [SNIPPET] — [arXiv 2503.04697](https://arxiv.org/html/2503.04697v2)
- **BudgetThinker: Empowering Budget-aware LLM Reasoning with Control Tokens.** Hao Wen, Xinrui Wu, et al. (Tsinghua AIR). arXiv:2508.17196, Aug 2025. During decoding, the model periodically inserts control tokens that tell it how many tokens of budget remain. Training has two stages: SFT, then curriculum RL with a length-aware reward. Backbones are DeepSeek-R1-Distill-Qwen 1.5B and 7B, budgets range from 500 to 10,000 tokens, the baseline is ThinkPrune, and benchmarks are MATH-500, AIME24 and AMC23. [SNIPPET] — [arXiv 2508.17196](https://arxiv.org/html/2508.17196v2)
- **Scalable Chain of Thoughts via Elastic Reasoning.** Yuhui Xu, Hanze Dong, Lei Wang, Doyen Sahoo, Junnan Li, Caiming Xiong (Salesforce). arXiv:2505.05315, May 2025. It sets separate thinking and solution budgets. The thinking budget can be changed at inference, and thinking is force-terminated when it runs out. Training uses budget-constrained rollouts in GRPO so the model stays robust when its thinking is truncated. Evaluated on AIME, MATH500, LiveCodeBench and Codeforces. Here the budget is enforced externally and the model is trained to be robust to it; the budget is not a prompt input the way it is in L1. [SNIPPET] — [arXiv 2505.05315](https://arxiv.org/abs/2505.05315)
- **ORBIT: On-policy Exploration-Exploitation for Controllable Multi-Budget Reasoning.** Kun Liang, Clive Bai, Xin Xu, Chenming Tang, Sanwoo Lee, Weijie Liu, Saiyong Yang, Yunfang Wu. arXiv:2601.08310, Jan 2026 (v2 Apr 2026). Reasoning modes are triggered by the input. Multi-stage RL finds Pareto-optimal behaviour at each effort level, and on-policy distillation then fuses these into a single unified model. [FETCHED abstract] — [arXiv 2601.08310](https://arxiv.org/abs/2601.08310)

**Budget-aware but not a conditioning input (predicting, shortening or gating)**
- **Token-Budget-Aware LLM Reasoning (TALE).** Tingxu Han, Zhenting Wang, Chunrong Fang, Shiyu Zhao, Shiqing Ma, Zhenyu Chen. arXiv:2412.18547, Dec 2024 (several versions). TALE-EP estimates a budget for each problem with zero-shot prompting and puts it in the prompt. TALE-PT internalises budget awareness through post-training. Latest versions report a 67% token reduction with under 3% accuracy loss (TALE-EP) and about 50% reduction (TALE-PT). v1/v2 reported a 68.64% reduction with under 5% loss, so the numbers changed across versions. [SNIPPET] — [arXiv 2412.18547](https://arxiv.org/html/2412.18547v5)
- **SelfBudgeter.** arXiv:2505.11274. The model predicts its own token budget before reasoning. [SNIPPET] — [arXiv 2505.11274](https://arxiv.org/abs/2505.11274v1)
- **ThinkPrune: Pruning Long Chain-of-Thought of LLMs via Reinforcement Learning.** arXiv:2504.01296, Apr 2025. RL with an iterative pruning schedule that keeps tightening the token limit. It shortens reasoning but does not give a controllable knob at run time. [SNIPPET] — [arXiv 2504.01296](https://arxiv.org/html/2504.01296v1)
- "Steering LLM Thinking with Budget Guidance" (arXiv:2506.13752) explicitly distinguishes methods like ThinkPrune that *reduce* reasoning length from methods that *control* it. This is a useful framing for positioning the student's work. [SNIPPET] — [arXiv 2506.13752](https://arxiv.org/pdf/2506.13752)
- **Thinkless: LLM Learns When to Think.** arXiv:2505.13379, NeurIPS 2025. It uses `<short>` and `<think>` control tokens, warm-up distillation, then Decoupled GRPO (DeGRPO), which separates the mode-selection loss from the response loss. Reports a 50–90% reduction in long-chain usage on Minerva Algebra, MATH-500 and GSM8K. This is a binary learned gate, not a numeric budget. [SNIPPET] — [arXiv 2505.13379](https://arxiv.org/html/2505.13379v2); [NeurIPS 2025 poster](https://neurips.cc/virtual/2025/poster/117232)
- **AdaCoT: Pareto-Optimal Adaptive Chain-of-Thought Triggering via Reinforcement Learning.** arXiv:2505.11896, May 2025. RL decides whether to trigger CoT; the title frames this as a Pareto trade-off. Details were not checked. [SNIPPET] — [arXiv 2505.11896](https://arxiv.org/abs/2505.11896v2)
- **Plan and Budget** (Junhong Lin, ..., Julian Shun). arXiv:2505.16122, 2025. A test-time framework that splits a query into sub-questions and assigns each one a token budget according to its uncertainty. It introduces the E3 efficiency-aware metric. Training-free. [SNIPPET] — [arXiv 2505.16122](https://arxiv.org/pdf/2505.16122v1)
- **s1: Simple test-time scaling** (Muennighoff et al., arXiv:2501.19393, 2025). "Budget forcing" works at decoding time: it appends "Wait" to extend thinking or forces an end-of-thinking token to cut it short. It uses SFT on 1k examples and no RL, and the budget is not a learned policy input. L1 uses s1 as its length-control baseline. [UNVERIFIED-PRIOR, except that L1 compares against S1, which is SNIPPET] — [arXiv 2503.04697](https://arxiv.org/html/2503.04697v2)

### Inferences
- The reasoning-length literature has already established the pattern the student proposes: put the budget in the input, train with RL using a reward for correctness plus budget compliance, and sweep the budget at test time so one model draws a curve. Examiners will expect L1/LCPO to be cited as the template.
- The design axes that reasoning work has explored map onto memory work. Options are where the budget is given (prompt-stated target in L1, periodic remaining-budget tokens in BudgetThinker, hard truncation in Elastic Reasoning), how the reward handles the budget (penalty versus hard constraint), and whether a curriculum is used (BudgetThinker, ThinkPrune). The student should state which option they take on each axis.

### Gaps
- The exact LCPO reward forms (L1-Exact versus L1-Max) and the budget ranges used in training were not checked against the paper text in this session.
- No details of AdaCoT were checked beyond its title and ID. The "Learning when to think" query was answered by Thinkless; no separate paper with that exact title was found.

---

## Q2. Cost-aware routing and cascades: is a budget or threshold a run-time knob?

### Takeaway
In routing, the run-time cost knob is usually a **scalar threshold applied to a learned score**, such as a predicted win probability or a self-verification confidence. The budget is not an input to the learned model. Sweeping the threshold traces a cost–quality curve. RouteLLM, AutoMix, FrugalGPT and Hybrid LLM all work this way. This contrasts with the student's design, where the budget conditions the policy itself.

### Cited Findings
- **RouteLLM: Learning to Route LLMs with Preference Data.** Isaac Ong, Amjad Almahairi, et al. (UC Berkeley / Anyscale). arXiv:2406.18665, ICLR 2025. Routers trained on preference data predict the probability that the strong model wins, and a cost threshold sets the decision. Metrics are CPT (call-performance threshold) and APGR (average performance gap recovered). Reports over 2x cost reduction without loss of quality. [SNIPPET] — [arXiv 2406.18665](https://arxiv.org/html/2406.18665v2)
- **AutoMix: Automatically Mixing Language Models.** Madaan et al. arXiv:2310.12963. A few-shot self-verification score, refined by a meta-verifier, decides whether to escalate from the small model (LLaMA2-13B) to GPT-4. Reports up to 86% improvement in incremental benefit per cost. The venue is listed by one review as NeurIPS 2023; the researcher's recollection is NeurIPS 2024. Check this. [SNIPPET] — [arXiv 2310.12963](https://arxiv.org/pdf/2310.12963)
- **FrugalGPT** (Lingjiao Chen, Matei Zaharia, James Zou; arXiv:2305.05176, 2023). Proposes prompt adaptation, LLM approximation and an LLM cascade from cheapest to most capable model, with the cascade stopping on a learned scorer and threshold. [SNIPPET via MixLLM related-work; arXiv ID UNVERIFIED-PRIOR] — [MixLLM arXiv 2502.18482](https://arxiv.org/html/2502.18482v1)
- **Hybrid LLM: Cost-Efficient and Quality-Aware Query Routing** (Ding et al., ICLR 2024; arXiv:2404.14618). Trains a binary router that sends "easy" queries to the small model, with a tunable quality threshold at test time. [SNIPPET for the classifier description via MixLLM; venue and ID UNVERIFIED-PRIOR] — [MixLLM arXiv 2502.18482](https://arxiv.org/html/2502.18482v1)
- **MixLLM: Dynamic Routing in Mixed Large Language Models** (arXiv:2502.18482) separates cascades (AutoMix, FrugalGPT) from predictive routers that pick one model up front (Hybrid LLM). [SNIPPET] — [arXiv 2502.18482](https://arxiv.org/html/2502.18482v1)

### Inferences
- A useful contrast for the student: in routing, "one model, many operating points" comes from thresholding a cost-agnostic score. A budget-conditioned policy is a different mechanism, because it can change its behaviour (what to store, compress or retrieve) depending on the budget. The thresholded-scorer approach is a natural strong baseline: train a cost-agnostic utility scorer for memory items and sweep a threshold.

### Gaps
- No routing paper was found that feeds the budget into the router as an input feature, as opposed to using a threshold. None was looked for exhaustively.

---

## Q3. Cost-aware tool use and agent budgets (2025–2026)

### Takeaway
Making agents aware of their remaining budget is an active 2025–26 topic. BATS / Budget Tracker (Nov 2025) shows that agents not told their budget plateau early, and that surfacing the remaining budget in context moves the cost–performance Pareto frontier. The main mechanism is prompt-level budget conditioning. RL training is not required.

### Cited Findings
- **Budget-Aware Tool-Use Enables Effective Agent Scaling.** Tengxiao Liu et al. (UCSB, Google, NYU). arXiv:2511.17006, 21 Nov 2025. Findings: simply giving a larger tool-call budget does not help, because standard agents lack budget awareness and plateau. The *Budget Tracker* plug-in exposes the remaining budget to a ReAct agent. *BATS* (Budget Aware Test-time Scaling) uses that awareness to decide whether to dig deeper or pivot. The paper proposes a unified cost metric over tokens and tool calls, and reports better scaling curves and an expanded cost–performance Pareto frontier on web-search agents. [SNIPPET] — [arXiv 2511.17006](https://arxiv.org/html/2511.17006v1)
- **Plan and Budget** (arXiv:2505.16122) allocates token budgets to sub-questions at test time; see Q1. [SNIPPET] — [arXiv 2505.16122](https://arxiv.org/pdf/2505.16122v1)

### Inferences
- BATS is a training-free baseline for the student's work: put the budget in the prompt of an untrained or rule-based memory manager. A learned budget-conditioned policy should be shown to beat "prompt the budget to a frozen LLM."

### Gaps
- No primary sources were found for "AgentBudget" or a paper titled "agents under budget constraints". These may not exist under those names, or the searches missed them.
- Whether BATS involves any learned (RL-trained) component was not checked. The snippets describe it as a framework, apparently training-free.

---

## Q4. Classical RL: CMDPs, constraint-conditioned and preference-conditioned policies

### Takeaway
RL has well-established ways to train a single policy that adapts to a run-time constraint or trade-off. These are constraint-threshold-conditioned policies (CCPO, NeurIPS 2023) and preference-conditioned multi-objective policies (Abels et al. ICML 2019; PD-MORL; Rewards-in-Context ICML 2024 for LLMs). A budget-conditioned memory policy is an application of these ideas, and should cite them as its theoretical framing.

### Cited Findings
- **Constraint-Conditioned Policy Optimization for Versatile Safe Reinforcement Learning (CCPO).** Yihang Yao, Zuxin Liu, Zhepeng Cen, Jiacheng Zhu, Wenhao Yu, Tingnan Zhang, Ding Zhao. NeurIPS 2023, arXiv:2310.03718. The policy is conditioned on the constraint threshold, so the threshold can change at deployment without retraining. It has two modules: Versatile Value Estimation, which estimates values at thresholds not seen in training, and Conditioned Variational Inference, which encodes arbitrary thresholds. Claims zero-shot adaptation to new thresholds. This is the closest classical analogue to "the budget is an input to the policy." [SNIPPET] — [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2023/hash/29906cbd165b78991da2c4dbabc2a04b-Abstract.html); [arXiv 2310.03718](https://arxiv.org/abs/2310.03718v2)
- **Dynamic Weights in Multi-Objective Deep Reinforcement Learning.** Axel Abels, Diederik Roijers, Tom Lenaerts, Ann Nowé, Denis Steckelmacher. ICML 2019, PMLR 97:11–20. A multi-objective Q-network conditioned on objective weights, with Diverse Experience Replay to handle the non-stationarity caused by changing weights. [SNIPPET] — [PMLR](https://proceedings.mlr.press/v97/abels19a.html)
- **PD-MORL: Preference-Driven Multi-Objective Reinforcement Learning Algorithm.** Toygun Basaklar, Suat Gumussoy, Umit Ogras. arXiv:2208.07914. Venue confusion: the search shows a NeurIPS 2022 workshop version; the researcher recalls an ICLR 2023 main-conference version. Check this. A single universal network covers the whole preference space. Reports up to 25% larger hypervolume with an order of magnitude fewer parameters on continuous control. [SNIPPET] — [arXiv 2208.07914](https://arxiv.org/pdf/2208.07914)
- **Rewards-in-Context: Multi-objective Alignment of Foundation Models with Dynamic Preference Adjustment (RiC).** Rui Yang, Xiaoman Pan, Feng Luo, Shuang Qiu, Han Zhong, Dong Yu, Jianshu Chen. ICML 2024 (PMLR 235), arXiv:2402.10207. Puts the desired reward values in the prompt, then trains a single LLM with SFT so that preferences can be adjusted at inference time. Uses about 10% of the GPU hours of MORL baselines. This is the LLM version of "condition on the trade-off in the prompt." [SNIPPET] — [PMLR](https://proceedings.mlr.press/v235/yang24q.html); [arXiv 2402.10207](https://arxiv.org/html/2402.10207v5)
- Further canonical CMDP and MORL references the student will likely need, all [UNVERIFIED-PRIOR]:
  - Achiam et al., "Constrained Policy Optimization," ICML 2017, arXiv:1705.10528.
  - Tessler, Mankowitz, Mannor, "Reward Constrained Policy Optimization (RCPO)," ICLR 2019, arXiv:1805.11074. This is the Lagrangian approach.
  - Altman, *Constrained Markov Decision Processes*, 1999.
  - Yang, Sun, Narasimhan, "A Generalized Algorithm for Multi-Objective RL and Policy Adaptation" (envelope Q-learning), NeurIPS 2019, arXiv:1908.08342.

### Inferences
- The student can frame the method as a CMDP in which the budget B is part of the augmented state. This is CCPO-style threshold conditioning, or equivalently MORL preference conditioning with the trade-off weight replaced by a hard budget. The choice between a hard budget (constraint) and a soft cost weight (preference) should be stated explicitly. CCPO covers the first; RiC and PD-MORL cover the second.
- An important baseline from this literature is a family of separately trained fixed-budget policies (one per budget). The claim that "one conditioned policy matches or beats per-budget specialists" is the standard test used in CCPO, PD-MORL and FlexComp.

### Gaps
- The exact CCPO algorithmic details and benchmarks (Safety-Gym-type tasks) were not checked against the full text.

---

## Q5. Has anyone applied budget-conditioning specifically to agent memory or context-window composition?

### Takeaway
Yes, partly, and recently (2026). **ContextBudget / BACM-RL** (arXiv:2604.01664, Apr 2026) is the closest work and overlaps substantially with the proposal. It is an RL-trained (GRPO) context-management policy for agents. The remaining context budget is in the policy's state, the budget curriculum runs from 8k down to 4k, and the policy is evaluated at 4k, 8k and 16k budgets. **BudgetMem** (ICML 2026) trains an RL router that selects Low/Mid/High cost tiers for each memory module and reports accuracy–cost frontiers. **FlexComp** (Sep 2026) offers one context compressor for all ratios. Several other 2026 memory-RL papers (AgeMem, Memex, MemOCR, SWE-MeM) include a token budget in the reward or use it as a fixed constraint.

### Cited Findings
- **ContextBudget: Budget-Aware Context Management for Long-Horizon Search Agents.** Yong Wu, YanZhao Zheng, TianZe Xu, ZhenTao Zhang, YuanQiang Yu, JiHuai Zhu, Chao Ma, BinBin Lin, BaoHua Dong, HangCheng Zhu, RuoHui Huang, Gang Yu (Zhejiang Univ. / Alibaba). arXiv:2604.01664, 2 Apr 2026. [FETCHED abstract + HTML]
  - The policy's state includes the remaining budget r_t = B − |C_t| and the token length of the pending observation. The prompt shows "Remaining tokens for next turn."
  - Actions are structured into three categories: NULL (keep), PARTIAL (selective aggregation) and FULL (collapse). Under high budgets the policy keeps the full history, under moderate budgets it aggregates selectively, and under low budgets it collapses.
  - Training is GRPO with a budget curriculum of five stages of 60 steps, with the maximum length going 8192 → 7168 → 6144 → 5120 → 4096. A rollout earns reward only if every turn stays within budget, plus an overflow-sensitive regularisation term.
  - Evaluated at 16k, 8k and 4k. The main table is at 8k. Figure 2 shows F1 against context budget for different numbers of objectives, and Figure 4 is a budget ablation. The paper text says training used 8k "for fair comparison," which is slightly inconsistent with the curriculum.
  - Baselines: ReAct, Search-R1, a Summary Agent (ReSum/MemAgent-style), MEM1 and BACM without RL. Truncation is not explicitly compared.
  - Models: Qwen2.5-7B-Instruct and Qwen3-30B-A3B. Benchmarks: multi-objective QA built from the Search-R1 Wikipedia QA sets, and BrowseComp-Plus.
  - Reports more than 1.6x gains over strong baselines in high-complexity settings. Most baselines degrade as the budget shrinks, while BACM-RL keeps its advantage.
  - — [arXiv abs](https://arxiv.org/abs/2604.01664); [HTML](https://arxiv.org/html/2604.01664v1); [HF Papers](https://huggingface.co/papers/2604.01664)
- **Learning Query-Aware Budget-Tier Routing for Runtime Agent Memory (BudgetMem).** Haozhen Zhang, Haodong Yue, Tao Feng, Quanyu Long, Jianzhu Bao, Bowen Jin, Weizhi Zhang, Xiao Li, Jiaxuan You, Chengwei Qin, Wenya Wang. ICML 2026 poster (OpenReview id 5G9puwbCsu; code at github.com/ViktorAxelsen/BudgetMem; no arXiv ID shown on the page).
  - Memory processing is split into modules, each with Low/Mid/High tiers. Tiers are realised by implementation complexity, reasoning behaviour or module model size.
  - A compact RL-trained neural router picks tiers for each query, balancing performance against memory-construction cost.
  - Evaluated on LoCoMo, LongMemEval and HotpotQA. Reports gains over strong baselines at high budget and better accuracy–cost frontiers at tighter budgets.
  - The page does not say whether the budget level is an explicit router input or a cost weight in the reward.
  - [FETCHED venue page] — [ICML 2026 poster](https://icml.cc/virtual/2026/poster/66266)
- **FlexComp: One Model for Every Ratio in Context Compression.** Kaiyan Zhao, Zhongtao Miao, Akiko Aizawa, Yoshimasa Tsuruoka. arXiv:2609.11192, 10 Sep 2026.
  - Soft prompt compression into K memory tokens, with Matryoshka-style training that samples K for each instance. K is chosen by a confidence cascade or a learned K-predictor.
  - One model matches fixed-ratio specialists (ICAE, 500xCompressor, SAC) on MRQA. The cascade keeps over 98% of the accuracy of the mildest ratio at up to 266x compression. The K-predictor reaches 158–236x compression within 0.7 F1, and cuts context KV cache by 50% with 47% higher throughput.
  - This is prompt compression, not agent memory, and the abstract does not say whether training is RL or supervised.
  - [FETCHED abstract] — [arXiv 2609.11192](https://arxiv.org/abs/2609.11192)
- **Agentic Memory (AgeMem)**, arXiv:2601.01885, Jan 2026. RL-trained unified short- and long-term memory tools. The reward includes a token-budget term, and a Summary tool is used when the budget is tight. [SNIPPET] — [arXiv 2601.01885](https://arxiv.org/html/2601.01885v1)
- **MemOCR** renders memory as an image so the agent can control information density, and is trained with RL for robustness across memory budgets. **Memex(RL)** learns with RL what to summarise, archive and retrieve under a *fixed* context budget. IDs were not captured. [SNIPPET] — [HF Papers search "context budget"](https://huggingface.co/papers?q=context+budget)
- **SWE-MeM: Learning Adaptive Memory Management for Long-Horizon Coding Agents.** arXiv:2606.28434. Compression is triggered by pressure from the remaining budget. [SNIPPET] — [arXiv 2606.28434](https://arxiv.org/pdf/2606.28434)
- **Learning to Remember: End-to-End Training of Memory Agents for Long-Context Reasoning.** arXiv:2602.18493. Defines the context budget as the cumulative token budget per session. [SNIPPET] — [arXiv 2602.18493](https://arxiv.org/pdf/2602.18493)
- **BudgetBench: A Budget-Tiered Protocol and Pilot Harness for Memory Strategy Evaluation in Local LLM Agents.** arXiv:2609.13149, Sep 2026. An evaluation protocol with budget tiers for memory strategies; it names ContextBudget as the closest method paper. [SNIPPET] — [arXiv 2609.13149](https://arxiv.org/html/2609.13149)
- Earlier fixed-budget memory RL work, both [UNVERIFIED-PRIOR]: MEM1 (arXiv:2506.15841, constant-memory agent via RL) and MemAgent (arXiv:2507.02259, RL-trained overwrite memory with a fixed memory length). These use a single budget and do not condition on it. ContextBudget uses MEM1 as a baseline (FETCHED).

### Inferences
- The overlap between ContextBudget and the student's proposal is large. ContextBudget already puts the remaining budget in the RL policy's input, trains across several budgets with a curriculum, and reports performance across budgets for a context-composition policy. A claim like "first budget-conditioned learned context policy" is therefore **not defensible** as of Oct 2026.
- There are still gaps the student can fill:
  - ContextBudget's main results are at a single 8k budget. It trains with a *tightening* curriculum rather than sampling budgets uniformly, so it was not explicitly designed for any-budget-at-run-time use, and it does not frame its results as a full cost–quality Pareto curve against per-budget specialists or swept fixed rules.
  - Its cost is the context window (a hard cap), not the total token or dollar cost of the episode.
  - It targets search agents (QA and BrowseComp-Plus), not conversational or long-term memory such as LoCoMo or LongMemEval.
  - BudgetMem covers memory and cost but uses discrete tiers and a router. Whether the budget is an input was not confirmed.
- A precise contribution statement could be the following. One policy, conditioned on a *continuous user-specified budget* sampled across the full range during training (CCPO/RiC-style), for *long-term memory write/retrieve/compose* decisions. Evaluated by whether its *single* curve dominates (a) a family of tuned fixed rules, (b) per-budget-trained specialists, (c) ContextBudget-style remaining-budget-in-state policies trained at one budget, and (d) BATS-style prompting of a frozen LLM with the budget. Report hypervolume or area under the cost–quality curve.

### Gaps
- The full texts of BudgetMem, AgeMem, MemOCR, Memex and SWE-MeM were not read, so whether any of them takes a *user-specified* budget as an input and sweeps it at test time is unconfirmed. **BudgetMem is the highest-priority item to read**, because it may weaken the novelty claim further.
- The searches may have missed 2026 papers that appeared after these, given how quickly this area is moving.

---

## Synthesis: what is established, the closest work, and a novelty verdict

### Takeaway
Budget conditioning as a technique is established. It is standard in RL (CCPO 2023, preference-conditioned MORL 2019–2023), in LLM reasoning-length control (L1/LCPO 2025, BudgetThinker, ORBIT, Elastic Reasoning), and in agent tool use (BATS 2025). It has also reached agent context management (ContextBudget, Apr 2026) and memory-cost routing (BudgetMem, ICML 2026). The student's idea is therefore **not novel as a concept**. Novelty is defensible only as a narrower empirical contribution: a continuous, user-specified budget input for long-term memory policies, with a rigorous single-policy Pareto comparison against fixed rules and per-budget specialists.

### Cited Findings
- Established in reasoning: a budget in the prompt plus an RL reward for correctness and compliance gives one model that traces an accuracy–length curve — [L1, arXiv 2503.04697](https://arxiv.org/html/2503.04697v2); [BudgetThinker, arXiv 2508.17196](https://arxiv.org/html/2508.17196v2); [ORBIT, arXiv 2601.08310](https://arxiv.org/abs/2601.08310)
- Established in RL theory: a policy conditioned on the constraint threshold adapts zero-shot to new thresholds — [CCPO, NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/29906cbd165b78991da2c4dbabc2a04b-Abstract.html). A preference-conditioned single network covers the Pareto front — [Abels et al. ICML 2019](https://proceedings.mlr.press/v97/abels19a.html); [PD-MORL](https://arxiv.org/pdf/2208.07914); [RiC ICML 2024](https://proceedings.mlr.press/v235/yang24q.html)
- Established in agents: surfacing the remaining budget moves the cost–performance Pareto frontier — [BATS, arXiv 2511.17006](https://arxiv.org/html/2511.17006v1)
- Closest work: ContextBudget/BACM-RL, an RL context-management policy with the remaining budget in its state, evaluated at 4k, 8k and 16k — [arXiv 2604.01664](https://arxiv.org/html/2604.01664v1). Next closest: BudgetMem, an RL tier router for memory with accuracy–cost frontiers — [ICML 2026](https://icml.cc/virtual/2026/poster/66266). One-model-all-ratios compression: FlexComp — [arXiv 2609.11192](https://arxiv.org/abs/2609.11192)
- Routing works differently: a cost knob as a threshold on a budget-agnostic learned score — [RouteLLM](https://arxiv.org/html/2406.18665v2); [AutoMix](https://arxiv.org/pdf/2310.12963)

### Inferences
- **Verdict: incremental to moderately novel, not foundational.** "Budget-conditioned learned policy" is established. "Budget-conditioned learned context/memory policy for agents" has at least one direct precedent (ContextBudget) and one close neighbour (BudgetMem).
- The defensible novelty claim combines several elements that no single paper found here covers together:
  1. A continuous budget given by the user, randomised during training rather than set by a tightening curriculum.
  2. Applied to long-term or episodic memory composition (write, evict, retrieve, compose) rather than only search-agent context compression.
  3. Evaluated on whether one policy's curve Pareto-dominates fixed rules and per-budget specialists, measured by hypervolume or area under the curve.
  4. Framed formally as a budget-augmented CMDP, following CCPO.
- **The student must cite and benchmark against ContextBudget (or a re-implementation of it)** and should read BudgetMem in full before finalising any novelty claim.

### Gaps
- Whether BudgetMem conditions on the budget as an input is unconfirmed.
- Venues are unconfirmed for AutoMix (NeurIPS 2023 or 2024), PD-MORL (NeurIPS-W 2022 or ICLR 2023) and Hybrid LLM (ICLR 2024, from prior knowledge).
- Snippet-level claims (L1, BudgetThinker, BATS, CCPO and the others marked [SNIPPET]) should be checked against the PDFs before final citation.
