# Token anatomy of tool-using LLM agents, and reducing fixed prompt overhead (novelty check)

Thesis claim being checked: "In tool-using agents, memory content is a small share of per-step cost. The repeated system prompt and tool schemas dominate, so memory research may be optimising a small share of the bill." Thesis profile: ~1,400 prompt tokens per step; system prompt 44%; goal plus full tool catalogue 39% (goal ~120 tokens, tool specs ~430); latest tool result 9%; memory ~5%; ~40 steps per episode, 10 tools.

Search scope: arXiv / NeurIPS / ICLR / FSE 2023-2026; Anthropic, Cursor and Manus engineering posts; MCP practitioner audits. About 20 search/fetch calls were made. Items marked "(not re-fetched this session)" are well-known primary sources cited from prior knowledge. Their URLs are canonical, but their numbers should be spot-checked before final citation.

## Q1. Has per-step / per-trajectory token usage of LLM agents been broken down by component? (measurement studies)

### Takeaway
Yes, partly. Two families of measurements exist and they point in opposite directions:
- **Fixed overhead dominates.** This shows up in production harness and serving studies, and in large MCP tool catalogues. A systems paper finds system prompts, tool definitions, skills and few-shot examples make up 53-62% of all prompt tokens. Industry posts quantify tool-definition overhead at roughly 15K-134K tokens.
- **Observations / accumulated history dominate.** This shows up in long-horizon coding agents. Observations are about 84% of an average SWE-agent turn.

I found no peer-reviewed study that gives a clean per-step split of system prompt vs tool schemas vs task vs tool result vs memory for a memory-equipped agent, the way the thesis does.

### Cited Findings

**Fixed-context (system prompt + tools) share: academic**
- Zhang, Kim, Feng, Du, Liu, Zhong, Ching, Jiang, Hu, "Learning Agent Execution for KV-Cache Management in Agentic Serving" (arXiv:2608.14624, Jul 2026):
  - Recurring fixed context ("agent anchors": system prompts, tool definitions, skills, few-shot examples) accounts for 53-62% of all prompt tokens across four workloads (GSM8K, MT-Bench, GAIA, SWE-bench).
  - About a dozen turns into a median session, anchors are still 43-60% of each prompt.
  - No per-component split is given. — [arXiv 2608.14624](https://arxiv.org/html/2608.14624)
- Sadani & Kumar (Infrrd.ai), "Tool Attention Is All You Need: Dynamic Tool Gating and Lazy Schema Loading for Eliminating the MCP/Tools Tax in Scalable Agentic Workflows" (arXiv:2604.21816, Apr 2026):
  - Names the per-turn re-sending of full tool schemas the "MCP/Tools Tax". It estimates this at roughly 10k-60k tokens per turn, or 15k-55k for 4-6-server deployments, and above 150k under heavy tool sprawl.
  - A typical 4-server host uses 15-20k tool tokens (7.5-10% of a 200k window).
  - It cites FinOps audits that attribute 40-60% of agent API spend to schema tokens. That figure is second-hand, not measured in the paper.
  - Its evaluation is a simulated 120-tool testbed with no live LLM agents. — [arXiv 2604.21816](https://arxiv.org/html/2604.21816v1)
- Kutschka & Geiger, "Notation Matters: A Benchmark Study of Token-Optimized Formats in Agentic AI Systems" (arXiv:2605.29676, May 2026):
  - Splits tokens into schema / tool-call / result.
  - Describes schemas as "typically the largest single piece of structured data in the prompt", but reports no percentage shares.
  - TOON formatting compresses schemas by up to 23% and results by up to 32%. — [arXiv 2605.29676](https://arxiv.org/html/2605.29676v1)
- "Model Context Protocol (MCP) Tool Descriptions Are Smelly!" (arXiv:2602.14878, 2026): richer tool descriptions raise task success by a median of 5.85 pp but increase execution steps by 67.46%. Compact description variants keep reliability while cutting token overhead. — [arXiv 2602.14878](https://arxiv.org/pdf/2602.14878)

**Fixed-context share: industry**
- Anthropic, "Introducing advanced tool use on the Claude Developer Platform" (Bin Wu et al., 24 Nov 2025):
  - A 5-server MCP setup with 58 tools consumes about 55K tokens of definitions before work begins: GitHub 35 tools / ~26K, Slack 11 / ~21K, Sentry ~3K, Grafana ~3K, Splunk ~2K.
  - Jira alone is about 17K.
  - Anthropic saw 134K tokens of tool definitions internally before optimisation.
  - A 50+ tool setup is about 72K of definitions and about 77K in total before work. — [Anthropic Engineering](https://www.anthropic.com/engineering/advanced-tool-use)
- Anthropic, "Code execution with MCP: Building more efficient agents" (Adam Jones & Conor Kelly, 4 Nov 2025):
  - Identifies two cost sources: (1) tool definitions overloading the context, and (2) intermediate tool results passing through the model. A 2-hour transcript copied between tools adds about 50K tokens. — [Anthropic Engineering](https://www.anthropic.com/engineering/code-execution-with-mcp)
- Cursor, "Improved token efficiency for longer agent runs" (Katz, O'Keefe, Yee, 23 Sep 2026):
  - Calls the system prompt and tool definitions "one of the largest sources of spend that we fully control".
  - Its spend charts split by billing type and by component (system + tool definitions, user text, skills/MCP descriptions), but the post gives no numeric shares.
  - Each offloaded built-in tool was needed in fewer than 20% of conversations. — [Cursor blog](https://cursor.com/blog/improved-token-efficiency)
- Yichao "Peak" Ji (Manus), "Context Engineering for AI Agents: Lessons from Building Manus" (18 Jul 2025):
  - The average input:output ratio is about 100:1.
  - KV-cache hit rate is called "the single most important metric".
  - Claude Sonnet cached input costs $0.30/MTok vs $3/MTok uncached (10x). — [Manus blog](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)
- Practitioner audits (low rigour, single-user measurements):
  - Claude Code: system prompt ~2.5K tokens, tool definitions ~14-17K per request. — [claudecodecamp](https://www.claudecodecamp.com/p/inside-claude-code-s-system-prompt)
  - MCP tools took 32.6K tokens (16.3% of the window). — [Self-Service BI blog](http://selfservicebi.co.uk/series/context-window-optimization/the-hidden-cost-of-mcps-and-custom-instructions-on-your-context-window/)
  - A GitHub MCP server costs about 55,000 tokens vs about 35 for PostgreSQL. — [DEV Community](https://dev.to/kenimo49/your-mcp-server-eats-55000-tokens-before-your-agent-says-a-word-i-measured-the-real-cost-19l8)
  - An MCP spec issue estimates about 1,000 tokens per tool per session. — [MCP GitHub issue #2808](https://github.com/modelcontextprotocol/modelcontextprotocol/issues/2808)
  - A DEV post headlines "re-reads its tool list on every step — that's 32% of the bill". I saw the title only, not the calculation. — [DEV Community](https://dev.to/altrouter/your-ai-agent-re-reads-its-tool-list-on-every-step-thats-32-of-the-bill-3bmn)
  - An Agora Digest item claims "69% of input tokens are system prompts" (LangChain / Datadog). No primary source was found, so do not cite it.

**Observation / history share (the counter-evidence)**
- Lindenbauer, Slinko, Felder, Bogomolov, Zharov (JetBrains Research / TUM), "The Complexity Trap: Simple Observation Masking Is as Efficient as LLM Summarization for Agent Context Management" (arXiv:2508.21433, NeurIPS 2025 workshop listing): "observation tokens make up around 84% of an average SWE-agent turn" (SWE-bench Lite-50 preliminary runs). — [arXiv 2508.21433](https://arxiv.org/html/2508.21433v3)
- Xiao, Gao, Peng, Xiong, "Reducing Cost of LLM Agents with Trajectory Reduction" / AgentDiet (arXiv:2509.23586, FSE 2026):
  - Useless, redundant and expired information is widespread in coding-agent trajectories (Trae Agent, SWE-bench Verified). — [arXiv 2509.23586](https://arxiv.org/html/2509.23586v2)
  - A secondary source says tool results are about 63% of trajectory tokens; not verified in the paper. — [Compresr blog](https://compresr.ai/blog/agent-tool-call-token-costs-reduce-spend)
- Bai, Huang, Wang, Sun, Mihalcea, Brynjolfsson, Pentland, Pei, "How Do AI Agents Spend Your Money? Analyzing and Predicting Token Consumption in Agentic Coding Tasks" (arXiv:2604.22750, Apr 2026, v3 Oct 2026):
  - Agentic coding uses about 1000x more tokens than code chat or reasoning.
  - Input, not output, drives cost, and cache reads dominate both token volume and dollar cost.
  - Same-task runs vary by up to 30x.
  - It splits by billing type and workflow phase, not by prompt component. It gives no token count for the system prompt or tool definitions. — [arXiv 2604.22750](https://arxiv.org/html/2604.22750)
- Lu, Zhao, Chen, Wang (HUST), "Where Do the Tokens Go? Understanding and Reducing Costs in LLM Agents for Vulnerability Discovery" (arXiv:2610.11602, Oct 2026):
  - Covers 200 traces and 776.6M tokens.
  - Breaks tokens down by activity stage, not prompt component: code localisation 43.1%, vulnerability reasoning 17.3%. — [arXiv 2610.11602](https://arxiv.org/html/2610.11602v1)
- GUI-agent study, "From User Interface to Agent Interface" (arXiv:2512.13438): UI representations are 80-99% of tokens per page, while system instructions and the action space are only low hundreds of tokens. — [arXiv 2512.13438](https://arxiv.org/pdf/2512.13438)

**Cost as an evaluation axis (context, not component breakdowns)**
- Kapoor, Stroebl, Siegel, Nadgir, Narayanan, "AI Agents That Matter" (arXiv:2407.01502, 2024) argues agents must be evaluated on joint accuracy-cost Pareto fronts. It does not break cost down by prompt component. — [arXiv 2407.01502](https://arxiv.org/abs/2407.01502) (not re-fetched this session)
- The Holistic Agent Leaderboard (HAL, Princeton; Kapoor et al., 2025) reports dollar cost per benchmark run, with no component split. — [HAL](https://hal.cs.princeton.edu/) (not re-fetched this session)

### Inferences
- Which component dominates depends on the regime. The fixed prefix dominates when:
  - (a) tool catalogues are large (MCP), or
  - (b) per-step dynamic content is bounded, as in the thesis agent, whose memory is budgeted and which keeps only the latest tool result.

  Observations or history dominate when the agent appends raw tool outputs to an unbounded history (SWE-agent, ~84%).
- The thesis profile falls clearly in the "bounded dynamic context" regime. Memory is small partly *because* the memory architecture bounds it. This is circular if presented as a general property of tool-using agents.
- The thesis's absolute sizes are small: a ~430-token tool catalogue and ~1.4K-token steps. Industry figures are 15K-134K of tool definitions. So the thesis direction (fixed overhead > memory) is consistent with industry, but its magnitude is not comparable.
- Token share is not dollar share. Under prompt caching, a stable system prompt plus tool catalogue is billed at about 10% of the base input price (Anthropic) when cache hits occur. Bai et al. show cache reads dominate real agent bills. A "44% + 39% of tokens" prefix could therefore be a much smaller share of dollars if it is cacheable. Because the thesis puts the goal and tool catalogue in a user message, cacheability depends on that message being byte-identical at the same position every step.

### Gaps
- I found no paper giving a per-step component breakdown that includes a separate "memory" line item for a memory-augmented agent. This appears to be the thesis's genuinely new measurement.
- I could not verify the "40-60% of spend on schema tokens" FinOps figure (cited second-hand in arXiv 2604.21816) or the AgentDiet "63% tool results" figure from primary sources.
- Cursor's chart values are not given in the text.
- I did not open SWE-agent / OpenHands cost logs directly, and found no public per-component breakdown in them.

## Q2. What methods reduce fixed prompt overhead (tool schemas, system prompt) and dynamic context? (mitigation methods)

### Takeaway
Mitigation is a mature, crowded area with four families:
1. Tool retrieval / deferred loading, which shrinks schemas per step.
2. Prompt / KV caching, which makes the repeated prefix cheap rather than smaller.
3. Prompt compression, which shrinks any text.
4. Agent context management (observation masking, summarisation, learned compression, constant-memory RL), which shrinks history and observations.

Families 1 and 2 directly target the overhead the thesis identifies.

### Cited Findings

**1. Tool retrieval / dynamic tool loading (shrinks per-step schema tokens)**
- Anthropic Tool Search Tool (Nov 2025):
  - The upfront cost falls from about 77K to about 8.7K tokens (≈500 for the search tool plus ~3K for 3-5 loaded tools). Anthropic claims an 85% reduction; its own numbers give about 89%.
  - MCP eval accuracy rose from 49% to 74% (Opus 4) and from 79.5% to 88.1% (Opus 4.5).
  - Tool-selection accuracy "degrades significantly" beyond 30-50 tools. — [Anthropic Engineering](https://www.anthropic.com/engineering/advanced-tool-use); [Claude docs, tool search tool](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-search-tool)
- Anthropic Programmatic Tool Calling (same post): average tokens on complex research tasks fell from 43,588 to 27,297 (−37%), and 200KB of raw data was reduced to about 1KB in context. — [Anthropic Engineering](https://www.anthropic.com/engineering/advanced-tool-use)
- Anthropic, Code execution with MCP: presenting tools as code files the agent discovers on demand cut one example from about 150,000 to about 2,000 tokens (−98.7%). — [Anthropic Engineering](https://www.anthropic.com/engineering/code-execution-with-mcp)
- Claude Code deferred MCP tool loading reportedly activates when tool definitions exceed 10% of the context window. This comes from a practitioner source and is not verified against official documentation. — [search summary of practitioner posts](https://mcpplaygroundonline.com/blog/mcp-token-counter-optimize-context-window)
- Cursor (Sep 2026):
  - Moving built-in tools to dynamic context cut static tool-description tokens by 60%.
  - Moving MCP tools to dynamic context cut total tokens by 46.9% in sessions that called an MCP tool.
  - The system prompt was trimmed by about 66%, and overall user token cost fell 7%. — [Cursor blog](https://cursor.com/blog/improved-token-efficiency)
- Gan & Sun, "RAG-MCP: Mitigating Prompt Bloat in LLM Tool Selection via Retrieval-Augmented Generation" (arXiv:2505.03275, May 2025): semantic retrieval of the relevant MCPs cuts prompt tokens by more than 50% and raises tool-selection accuracy from 13.62% to 43.13% on an MCP stress test. — [arXiv 2505.03275](https://arxiv.org/html/2505.03275v1)
- Sadani & Kumar, Tool Attention (arXiv:2604.21816): ~40-token summaries are always in context, with full schemas lazily loaded for the top-k gated tools. Tool tokens per turn fall from 47.3K to 2.4K (−95%) in simulation; success gains are projected only. — [arXiv 2604.21816](https://arxiv.org/html/2604.21816v1)
- Earlier tool retrieval:
  - ToolLLM's API retriever over 16K+ RapidAPI APIs (Qin et al., ICLR 2024). — [arXiv 2307.16789](https://arxiv.org/abs/2307.16789)
  - Gorilla, retriever-aware fine-tuning for API calls (Patil et al., 2023 / NeurIPS 2024). — [arXiv 2305.15334](https://arxiv.org/abs/2305.15334)

  Both are not re-fetched this session. Their motivation is mainly scale and accuracy, not per-step cost.
- Manus: keep all tools defined and *mask logits* via a state machine instead of removing tools mid-episode, so the KV-cache prefix stays valid. This deliberately trades schema tokens for cache hits. — [Manus blog](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus)

**2. Prompt / prefix caching (makes the repeated prefix cheap)**
- Anthropic prompt caching (Aug 2024):
  - Cache reads are billed at about 0.1x the base input price and cache writes at about 1.25x.
  - Advertised "up to 90%" cost and "up to 85%" latency reduction for long prompts. — [Anthropic news](https://www.anthropic.com/news/prompt-caching); [docs](https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching) (not re-fetched this session)
- OpenAI prompt caching (Oct 2024): automatic for prompts of 1,024 tokens or more, with a 50% discount on cached input at launch. Later model generations advertise larger discounts (not verified here). — [OpenAI](https://openai.com/index/api-prompt-caching/) (not re-fetched this session)
- Manus quotes cached vs uncached Sonnet input at $0.30 vs $3 per MTok. Cursor got a 20% reduction in cold cache misses from explicit breakpoints and a stable prefix. — [Manus](https://manus.im/blog/Context-Engineering-for-AI-Agents-Lessons-from-Building-Manus); [Cursor](https://cursor.com/blog/improved-token-efficiency)
- Systems work: Prompt Cache, modular attention reuse (Gim et al., arXiv:2311.04934). — [arXiv 2311.04934](https://arxiv.org/pdf/2311.04934)
- KV-cache management for agent anchors (arXiv:2608.14624, above) reports cache-hit ratios of 84.6-99.5% in agentic workloads, per a related characterisation paper surfaced in search. — [arXiv 2608.14624](https://arxiv.org/html/2608.14624)

**3. Prompt compression (general)**
- LLMLingua (Jiang et al., EMNLP 2023): up to 20x compression. — [arXiv 2310.05736](https://arxiv.org/abs/2310.05736)
- LongLLMLingua (Jiang et al., ACL 2024). — [arXiv 2310.06839](https://arxiv.org/abs/2310.06839)
- Selective Context (Li et al., EMNLP 2023). — [arXiv 2310.06201](https://arxiv.org/abs/2310.06201)

These three are not re-fetched this session.
- Schema-format compression: TOON reduces schemas by up to 23%. But compressing schemas can *raise* total tokens by up to 21% when a task uses few schemas, because of parse failures and retries. — [arXiv 2605.29676](https://arxiv.org/html/2605.29676v1)

**4. Agent context / observation management (shrinks history and observations; this is where "memory" research sits)**
- Observation masking (The Complexity Trap): roughly halves cost vs the raw agent (−50.9% to −57.1% across 4 of 5 configs) and matches LLM summarisation's solve rate. A hybrid saves a further 7% vs masking and 11% vs summarisation. — [arXiv 2508.21433](https://arxiv.org/html/2508.21433v3)
- AgentDiet (FSE 2026): LLM-reflection trajectory pruning cuts input tokens by 39.9-59.7% and total cost by 21.1-35.9% with no performance loss. — [arXiv 2509.23586](https://arxiv.org/html/2509.23586v2)
- ACON (Kang et al., KAIST / Microsoft / Cambridge, arXiv:2510.00615, ICLR 2026): optimised compression guidelines for observations and history cut peak tokens by 26-54% on AppWorld, OfficeBench and multi-objective QA. Distilled compressors keep over 95% of the teacher's accuracy. — [arXiv 2510.00615](https://arxiv.org/abs/2510.00615v2)
- MEM1 (arXiv:2506.15841, ICLR 2026): RL-learned constant-size internal state. Against Qwen2.5-14B-Instruct it gives 3.5x performance and 3.7x lower peak memory (27.1% of peak tokens on the 16-objective task). Peak tokens stay nearly constant as objectives grow. — [arXiv 2506.15841](https://arxiv.org/pdf/2506.15841)
- Anthropic, "Writing effective tools for agents" (Sep 2025) recommends token-efficient tool responses (Claude Code caps tool responses at 25K tokens by default). "Effective context engineering for AI agents" (Sep 2025) covers compaction, note-taking and sub-agents. — [Anthropic: writing tools](https://www.anthropic.com/engineering/writing-tools-for-agents); [Anthropic: context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) (not re-fetched this session)

### Inferences
- The thesis's dominant components (system prompt plus tool catalogue, 83% of tokens) are exactly what families 1 and 2 target. Both are established, deployed industry practice (Anthropic, Cursor, Manus).
- Prompt caching in particular means a static prefix does not have to be optimised away. It only has to be kept stable. A thesis claiming that fixed overhead "dominates the bill" should either model cached pricing or state that it reports uncached token shares.
- Family 4 (memory and context management) delivers large savings (≈40-60%) *because* raw history and observations dominate unbounded agents. After such a method runs, the residual memory share is small by design, which is what the thesis observes. That is evidence the memory method worked, not evidence that memory research targets a small share.

### Gaps
- None of the mitigation papers report savings broken down by which prompt component was reduced in a memory-equipped agent.
- Exact current OpenAI cache discounts per model, and Claude Code's deferred-loading threshold, were not verified from primary docs in this session.

## Q3. Has the specific claim been stated? (memory content small vs fixed overhead, so memory-focused savings are bounded) — verdict and safe wording

### Takeaway
**Partially covered.** That repeated system prompts and tool schemas are a large, often dominant, recurring per-step cost is already established. It appears in industry engineering posts and in at least one systems measurement study (53-62% fixed "anchor" share). I found no source that states the specific corollary: memory content is a small share, so memory research optimises a small share of the bill. That corollary is also contradicted in the long-horizon regime, where observations and history are about 84% of a turn and memory/compression methods cut cost by 40-60%.

### Cited Findings
- Fixed overhead as dominant or major: anchors are 53-62% of prompt tokens. — [arXiv 2608.14624](https://arxiv.org/html/2608.14624)
- "MCP/Tools Tax" of 10k-60k tokens per turn. — [arXiv 2604.21816](https://arxiv.org/html/2604.21816v1)
- 55K-134K tokens of tool definitions. — [Anthropic](https://www.anthropic.com/engineering/advanced-tool-use)
- The system prompt and tool definitions are "one of the largest sources of spend that we fully control". — [Cursor](https://cursor.com/blog/improved-token-efficiency)
- Counter-regime: observations are about 84% of an average SWE-agent turn. — [arXiv 2508.21433](https://arxiv.org/html/2508.21433v3)
- Cache reads dominate dollar cost in agentic coding. — [arXiv 2604.22750](https://arxiv.org/html/2604.22750)
- Memory/context compression yields 26-60% savings. — [AgentDiet](https://arxiv.org/html/2509.23586v2); [ACON](https://arxiv.org/abs/2510.00615v2); [MEM1](https://arxiv.org/pdf/2506.15841)
- No source was found that explicitly argues memory-research savings are bounded by memory's small per-step share. Searches combining "memory" with "small fraction / system prompt / overhead" returned only memory-system papers that report their own token counts (e.g., AMV-L, ~650-720 tokens per request under an injection cap). — [arXiv 2603.04443](https://arxiv.org/pdf/2603.04443)

### Inferences
**Verdict: partially covered / reframe needed.**
- **Not novel:** "repeated system prompt and tool schemas are a major per-step cost in tool-using agents" (Anthropic 2025, Cursor 2026, Manus 2025, arXiv 2604.21816, arXiv 2608.14624).
- **Novel, and safe to claim:** a component-level per-step token profile of a *memory-equipped* tool-using agent that separates memory content from system prompt, goal, tool catalogue and tool result. No prior paper found reports a separate memory line item.
- **Risky (overclaim):**
  - "Memory research may be optimising a small share of the bill" as a general statement. In unbounded agents, history and observations dominate, and memory methods exist to replace them. The thesis's 5% memory share is a consequence of its own bounded-memory design.
  - "Dominates the bill" without accounting for prompt caching, which can price a stable prefix at about 10% of uncached input.

**Suggested safe wording:**
> "In our agent (≈40 steps, 10 tools, bounded memory), memory content accounted for only ~5% of per-step prompt tokens. The re-sent system prompt (44%) and goal-plus-tool-catalogue (39%) accounted for ~83%. This is consistent with industry reports that tool definitions and system prompts are among the largest controllable sources of agent spend (Anthropic, 2025; Cursor, 2026), and with serving measurements showing fixed context makes up 53-62% of prompt tokens (Zhang et al., 2026). It contrasts with long-horizon coding agents, where raw observations dominate (~84% of a SWE-agent turn; Lindenbauer et al., 2025). We therefore suggest that once memory is bounded, further memory-side optimisation has limited headroom in this regime. The remaining levers are tool-schema reduction (tool search / deferred loading) and prefix caching. Shares are uncached token counts; under prompt caching, the dollar share of the static prefix would be lower."

Also recommended:
- Report cached-price shares alongside raw token shares.
- Report a counterfactual no-memory / full-history profile, so the reader can see how large history would be without the memory architecture.

### Gaps
- An explicit prior statement of the "bounded memory savings" corollary may exist in blogs not indexed by these searches (e.g., Letta, LangChain, Cognition posts were not individually checked). The coverage verdict rests on searches only.
- No standardised cross-agent benchmark of per-component shares exists, so the thesis profile cannot be placed on a distribution of agents.
