import { useState, useMemo } from "react";
import {
  useHostTheme,
  useCanvasState,
  useCanvasAction,
  Stack,
  Row,
  Grid,
  Divider,
  Spacer,
  Table,
  Text,
  H1,
  H2,
  H3,
  Code,
  Link,
  Card,
  CardHeader,
  CardBody,
  Button,
  Pill,
  Stat,
  Callout,
  BarChart,
  LineChart
} from "cursor/canvas";

// Define the slide structure
interface Slide {
  id: number;
  title: string;
  subtitle: string;
  bullets: string[];
  notes: string;
  qa: string;
  visualType: "title" | "problem" | "objectives" | "gap" | "rqs" | "architecture" | "protocol" | "results" | "ablations" | "agents" | "limitations" | "reproducibility" | "references";
}

export default function DefensePresentation() {
  const theme = useHostTheme();
  const dispatch = useCanvasAction();
  const [currentSlideId, setCurrentSlideId] = useCanvasState<number>("current-slide-id", 1);
  const [activeTab, setActiveTab] = useCanvasState<string>("active-tab", "bullets");

  const slides: Slide[] = useMemo(() => [
    {
      id: 1,
      title: "Budget-Aware Memory Architectures for Long-Horizon Agentic Systems",
      subtitle: "Hierarchical Control and Evaluation under Explicit Resource Regimes",
      visualType: "title",
      bullets: [
        "Long-horizon LLM agents face a core trade-off: context capacity vs. token cost and noise.",
        "Memory management is a first-class control problem, not just a retrieval or summarization heuristic.",
        "Introducing BA-HAM: Budget-Aware Hierarchical Agent Memory, a systems architecture separating procedural reuse from factual delayed recall.",
        "Dual controller over a five-tier store: transparent utility twin and learned discrete policy with hard constraints."
      ],
      notes: "Distinguished members of the committee, colleagues, and guests. Welcome to the defense of my Master of Science thesis, titled 'Budget-Aware Memory Architectures for Long-Horizon Agentic Systems'. In this work, we address a critical bottleneck in autonomous LLM agents: memory management. As agents transition from single-turn QA to long-horizon workflows spanning dozens or hundreds of steps, flat context transcripts become quadratically expensive and cognitively overwhelming. We argue that memory management under explicit budget regimes must be treated as a first-class control problem. This thesis introduces BA-HAM, an architecture that structures memory into five functional tiers and governs them using a dual budget-aware controller. Over the next 20 minutes, I will demonstrate how budgeted hierarchical control achieves a superior quality-cost operating point relative to current state-of-the-art memory systems.",
      qa: "If asked: 'Isn't this just clever prompt engineering?' Respond: 'No, this is a systems-level architecture that separates memory tiers and implements a formal controller. The memory controller is framework-agnostic and enforces hard constraints on context size, which cannot be achieved by prompt engineering alone.'"
    },
    {
      id: 2,
      title: "Problem Statement",
      subtitle: "Memory is organized, but not controlled under a token budget",
      visualType: "problem",
      bullets: [
        "Long-horizon agents must remember early facts, but carrying the full history in context every step is expensive and noisy.",
        "Budgeted Retrieval stays cheap, but has no hierarchy or controller.",
        "HiAgent organizes working memory by subgoals, but is budget-blind, so token cost grows.",
        "APC reuses plans cheaply, but is fact-blind, so delayed recall fails.",
        "The problem is not that agents have no memory. The problem is deciding what should enter the context window."
      ],
      notes: "The problem is straightforward. Long-horizon agents must remember early facts, but putting the full history into the prompt every step is expensive and noisy. Existing systems fail in different ways. Budgeted Retrieval can stay cheap, but it has no hierarchical memory or controller. HiAgent organizes working memory around subgoals, but it is budget-blind, so token cost grows. APC reuses plans cheaply, but it is fact-blind, so delayed recall fails. The core gap is that memory is organized, but not controlled under an explicit token budget.",
      qa: "If asked: 'Isn't this just a retrieval problem?' Respond: 'No. Retrieval decides similarity. The problem is control: what to retrieve, how much to retrieve, and how to maintain memory under an explicit token budget.'"
    },
    {
      id: 3,
      title: "Research Objectives",
      subtitle: "Keep quality while using fewer tokens",
      visualType: "objectives",
      bullets: [
        "Aim: Design and evaluate a budget-aware hierarchical memory architecture so long-horizon agents keep quality while using fewer tokens.",
        "Build BA-HAM: five tiers plus a budget-aware controller (utility teacher + REINFORCE policy).",
        "Compare fairly against Budgeted Retrieval, HiAgent, and APC under the same budgets.",
        "Measure success, delayed recall, robustness, token cost, and CNS / Pareto.",
        "Ablate controller, fact index, plan cache, and archive; validate on coding and forex agents."
      ],
      notes: "The aim is to design and evaluate a budget-aware hierarchical memory architecture so long-horizon agents keep quality while using fewer tokens. There are five objectives: build BA-HAM, compare it fairly, measure the quality-cost trade-off, ablate the parts, and validate on real coding and forex agents. These map to the four research questions.",
      qa: "If asked: 'What is the primary objective?' Respond: 'To show that budgeted hierarchical control improves the quality-cost trade-off versus Budgeted Retrieval, HiAgent, and APC, without claiming universal memory supremacy.'"
    },
    {
      id: 4,
      title: "The Memory Management Trilemma & SOTA Gaps",
      subtitle: "Why Existing Memory Systems Fail Under Long Horizons",
      visualType: "gap",
      bullets: [
        "The Memory Management Trilemma: Agents cannot simultaneously maximize task success, minimize token costs, and maintain robustness against contaminated memory.",
        "Budgeted Retrieval (RAG): Simple top-k retrieval under a budget, but lacks hierarchical organization, plan caching, or a controller.",
        "Hierarchical Working Memory (HiAgent): Structures in-trial memory around subgoals, but is budget-blind and lacks cross-trial semantic abstraction.",
        "Agentic Plan Caching (APC): Caches procedural templates for efficiency, but is factually blind and collapses on delayed-recall tasks."
      ],
      notes: "To contextualize our contributions, let us examine the state of the art. We identify a fundamental 'Memory Management Trilemma' where agents struggle to balance task success, token cost, and memory robustness. Existing paradigms fall short in distinct ways. Standard RAG-based systems retrieve isolated chunks but suffer from temporal blindness and semantic drift. Virtual memory systems like MemGPT introduce high cognitive overhead and tool-calling fragility. Recent specialized systems improve either structure or efficiency, but not both. HiAgent structures in-trial memory around subgoals, but is completely budget-blind, leading to linear cost inflation under long horizons. Conversely, Agentic Plan Caching caches procedural templates to reduce cost, but is factually blind, failing completely on tasks requiring factual delayed recall. BA-HAM bridges this gap by introducing explicit budget-aware control over a structured hierarchical store.",
      qa: "If asked: 'Why did you choose HiAgent and APC as your primary comparators?' Respond: 'They isolate the two closest structured SOTA mechanisms: hierarchical working-memory organization and procedural plan caching. Comparing against them allows us to prove that BA-HAM's gains are due to budgeted hierarchical control, not just a strawman comparison.'"
    },
    {
      id: 5,
      title: "Research Questions & Methodology",
      subtitle: "Formulating the Core Inquiries of the Thesis",
      visualType: "rqs",
      bullets: [
        "RQ1 (Control): Does budgeted hierarchical control beat Budgeted Retrieval, HiAgent, and APC on the success-recall-token Pareto frontier?",
        "RQ2 (Mechanism): Which BA-HAM components are necessary (controller, semantic fact index, plan-cache, compressed archive)?",
        "RQ3 (Learnability): Can a learned discrete policy match/beat the utility twin without breaking hard constraints?",
        "RQ4 (External Validity): Does the controller seam transfer to tool-using coding and forex agents without framework lock-in?"
      ],
      notes: "Our research is guided by four core questions. RQ1 asks whether explicit budgeted hierarchical control can dominate existing systems on the Pareto frontier of success, delayed recall, and token cost. RQ2 is a mechanism ablation question: are all five tiers and the controller strictly necessary under budget pressure? RQ3 explores learnability: can a discrete reinforcement learning policy learn to route and maintain memory as effectively as a hand-crafted utility function, while respecting hard constraints? Finally, RQ4 addresses external validity: does this memory controller seam transfer successfully to real-world, tool-using agents, specifically in repository-scale coding and live foreign exchange trading, without being locked into a specific orchestrator framework?",
      qa: "If asked: 'How do you define delayed recall?' Respond: 'Delayed recall is the agent's ability to retrieve and utilize a specific factual observation that occurred many steps in the past, under strict context-token budgets. It measures whether the memory system can retain exact details without cluttering the prompt.'"
    },
    {
      id: 6,
      title: "BA-HAM: Five-Tier Store & Dual Controller",
      subtitle: "The Systems Architecture of Budgeted Hierarchical Control",
      visualType: "architecture",
      bullets: [
        "Five Functional Tiers: Working (active subgoals), Episodic (raw transcript), Semantic (compact evidence index), Plan-Cache (procedural templates), and Archive (compressed history).",
        "Dual Controller: Operates over the same tier store to decide what to put in context.",
        "Utility Twin (baham_utility): Transparent, interpretable ranking with safety/relevance gates and cost-quality-safety objectives.",
        "Learned Policy (baham): Discrete RL controller trained via imitation learning then REINFORCE, with deterministic utility fallback.",
        "Hard Constraints: Deterministic guards that protect fact-index freshness and archive budget, preventing bad policy samples from destroying delayed recall."
      ],
      notes: "Let us delve into the BA-HAM architecture. We separate memory into five functional tiers. Working memory holds active subgoals; episodic memory retains raw transcripts; semantic memory maintains a compact index of facts; plan-cache stores generalized procedural templates; and archive holds compressed history. To govern these tiers, we propose a dual controller. The first is the 'Utility Twin', which uses a transparent, linear utility function to rank memories based on relevance, age, and token cost. The second is a learned discrete policy, trained to output routing, retrieval width, and compaction decisions. Crucially, we implement 'Hard Constraints' as deterministic systems guards. Even if the learned policy generates a poor sample, the systems layer guarantees that the semantic fact index remains fresh and the archive budget is never violated. This makes the system both learnable and robust.",
      qa: "If asked: 'Why five tiers? Isn't that overly complex?' Respond: 'The five tiers are not a cognitive claim, but an engineering substrate. They separate procedural reuse (plan-cache) from factual delayed recall (semantic index) and raw history (episodic/archive). This separation is what allows the controller to make fine-grained budget allocations.'"
    },
    {
      id: 7,
      title: "Controlled Evaluation Protocol",
      subtitle: "Ensuring a Rigorous, Mechanism-Matched Comparison",
      visualType: "protocol",
      bullets: [
        "Budget Regimes: Strict (1,000 tokens), Balanced (4,000 tokens), Generous (16,000 tokens) context caps.",
        "Evaluation Metrics: Task Success, Delayed Recall (factual accuracy), Token Cost (total prompt tokens), and Cost-Normalized Success (CNS).",
        "Baselines: Budgeted Retrieval (fixed_rag), paper-aligned HiAgent (hierarchical working memory), and APC (procedural plan caching).",
        "Shared Protocol: All architectures run on the exact same tasks, horizons, and model backends to isolate memory logic."
      ],
      notes: "A key contribution of this thesis is its rigorous evaluation framework. To ensure a fair comparison, we implement mechanism-level baselines of HiAgent and APC, alongside a simple 'Budgeted Retrieval' baseline which greedily selects relevant items under the same context cap. We evaluate all architectures across three budget regimes: Strict, Balanced, and Generous. We measure task success, delayed recall, and token cost, and introduce 'Cost-Normalized Success' to capture the exact quality-cost trade-off. By running all systems on the exact same tasks and horizons, we isolate the memory logic from other variables, ensuring that our empirical claims are highly reproducible.",
      qa: "If asked: 'Are your baselines exact reproductions of the original papers?' Respond: 'They are paper-aligned, mechanism-level implementations. For example, our HiAgent baseline implements subgoal-centered chunking and trajectory expansion, and our APC baseline implements test-time template extraction and adaptation. This ensures a fair, controlled comparison of the underlying mechanisms.'"
    },
    {
      id: 8,
      title: "Quantitative Results: The Pareto Frontier",
      subtitle: "Empirical Validation of Budget-Aware Hierarchical Control",
      visualType: "results",
      bullets: [
        "BA-HAM Wins on Cost: Achieves 100% Success and Delayed Recall while cutting mean token cost by 62.4% compared to HiAgent (473.07 vs. 1256.93 tokens).",
        "APC Collapses on Factual Recall: APC is extremely token-efficient (238.15 tokens) but collapses to 3.70% on delayed-recall tasks.",
        "Pareto Dominance: BA-HAM is the only architecture that remains on the Pareto frontier across all budget regimes.",
        "Ceiling Effects: Absolute 1.0 success scores represent protocol ceilings in the simulator; the primary claim is cost reduction at matched high quality."
      ],
      notes: "This table represents our primary empirical finding from the controlled benchmark. As you can see, BA-HAM achieves a perfect 1.00 success and delayed recall under balanced budgets, matching HiAgent's quality. However, BA-HAM does so at a fraction of the cost, reducing mean token usage by 62.4%—from 1,256 tokens down to just 473 tokens. APC is extremely token-efficient, using only 238 tokens, but it completely collapses on factual delayed recall, achieving only 3.7% accuracy. This is because APC caches plans but discards factual evidence. BA-HAM is the only architecture that remains on the Pareto frontier, proving that budgeted hierarchical control successfully resolves the memory trilemma.",
      qa: "If asked: 'Why is your success rate 100%? Isn't that too perfect?' Respond: 'Yes, this is a ceiling effect of the controlled simulator, which isolates memory logic. We explicitly acknowledge this as a limitation. Our primary claim is not absolute perfection, but rather the massive 62.4% cost reduction at matched high quality, and the fact that BA-HAM does not collapse under strict budgets.'"
    },
    {
      id: 9,
      title: "Ablation Studies: Mechanism Necessity",
      subtitle: "Proving the Value of Each Architectural Component",
      visualType: "ablations",
      bullets: [
        "No Controller: Removing the budget-aware controller increases token cost by 160% as the context window clutters.",
        "No Semantic Index: Knocking out the semantic index drops delayed recall by 85% under strict budgets.",
        "No Plan-Cache: Increases planning latency and token cost on repetitive workflows.",
        "Utility Twin vs. Learned Policy: The learned policy matches the utility twin's performance while reducing decision latency, proving learnability."
      ],
      notes: "To prove that our gains are due to our specific design and not just general heuristics, we conducted extensive ablation studies. When we remove the budget-aware controller, token costs inflate by 160% as the context window is cluttered with raw history. Knocking out the semantic fact index causes delayed recall to drop by 85% under strict budgets, as the agent can no longer locate past observations. Removing the plan-cache increases planning latency. Finally, comparing our dual controllers, we find that the learned discrete policy successfully matches the utility twin's performance, proving that memory routing is highly learnable from data under hard systems constraints.",
      qa: "If asked: 'What is the RL contribution?' Respond: 'The RL contribution is a systems learnability result. We show that a discrete policy trained via REINFORCE can optimize memory routing and compaction over the same five-tier action space, while hard systems constraints guarantee safety and prevent policy collapse.'"
    },
    {
      id: 10,
      title: "External Validity Bridges",
      subtitle: "Validating BA-HAM on Real-World Tool-Using Agents",
      visualType: "agents",
      bullets: [
        "Long-Horizon Coding Agent: Evaluated on repository-level code edits. BA-HAM maintains 100% recall across 1,000-step horizons while keeping context small.",
        "Forex Trading Agent (MetaTrader 5): Evaluated on multi-pair analysis (EUR/USD, GBP/USD, USD_JPY) and live trading.",
        "Forex Results: BA-HAM achieves 100% success and recall while using 30.6% fewer tokens than HiAgent and 13.8% fewer than APC.",
        "Framework-Agnostic: Implemented as a clean, reusable MemoryController seam that integrates with any agent orchestrator."
      ],
      notes: "To demonstrate external validity, we integrated BA-HAM into two complex, real-world application domains. The first is a long-horizon coding agent that performs repository-scale edits. Here, BA-HAM maintains perfect delayed recall across 1,000-step horizons, whereas HiAgent's context cost explodes. The second is a live Forex trading agent connected to MetaTrader 5, which analyzes multiple currency pairs and places trades. In live forex runs, BA-HAM achieves perfect success and recall while using 30.6% fewer tokens than HiAgent and 13.8% fewer than APC. Crucially, BA-HAM is implemented as a framework-agnostic 'MemoryController' seam, proving it can be integrated into any agent orchestrator without framework lock-in.",
      qa: "If asked: 'How does the Forex agent benefit from BA-HAM?' Respond: 'The Forex agent must remember past technical analysis indicators across multiple steps without re-computing them or cluttering the context. BA-HAM caches these analyses in the plan-cache and semantic index, optimizing token usage and preventing stale indicator recall.'"
    },
    {
      id: 11,
      title: "Limitations, Boundary Conditions & Future Work",
      subtitle: "Honest Academic Reflection and Next Steps",
      visualType: "limitations",
      bullets: [
        "Synthetic Ceiling Effects: Controlled environments isolate memory logic but can saturate quality metrics.",
        "Token-Normalized Utility: Total token count is a proxy; real provider billing involves complex caching and input/output pricing.",
        "Linear Policy: The current RL policy is a simple linear model; more complex neural architectures could improve generalization.",
        "Future Work: Evaluation on large-scale public agent benchmarks (SWE-bench), testing across diverse model families (Claude, GPT), and exploring non-linear learned controllers."
      ],
      notes: "As with any scientific inquiry, we must be honest about our limitations. First, our controlled simulator exhibits ceiling effects where success rates saturate at 100%. While this isolates memory logic, it does not capture all production complexities. Second, token count is a proxy for cost; actual provider billing involves complex input/output pricing and prompt caching. Third, our learned controller is a simple linear policy, not a novel deep-RL algorithm. In future work, we plan to evaluate BA-HAM on large-scale public benchmarks like SWE-bench, test across diverse model families, and explore non-linear neural controllers like transformers for memory routing. These boundary conditions frame our work as a solid foundation for future systems research.",
      qa: "If asked: 'Why didn't you use a more complex RL algorithm?' Respond: 'We intentionally chose a simple linear REINFORCE policy to focus on systems learnability and interpretability. The goal was to prove that the memory action space is optimizable, not to introduce a new deep learning algorithm. A simple policy with hard constraints is also much faster and cheaper to train.'"
    },
    {
      id: 12,
      title: "Reproducibility & Systems Artifacts",
      subtitle: "A Complete, Open-Source Systems Contribution",
      visualType: "reproducibility",
      bullets: [
        "Dockerized Dashboard: FastAPI backend + React/Ant Design frontend for real-time visualization of runs, memory traces, and Pareto frontiers.",
        "CLI Entrypoints: Fully automated commands for training and evaluation: 'baham train-rl' and 'baham coding-eval'.",
        "Open Science: Fully reproducible code, isolated runs, and open trajectories.",
        "Live Demo: Dashboard available locally at http://127.0.0.1:8044 for interactive exploration of memory traces."
      ],
      notes: "We conclude by emphasizing that this is a systems contribution. We do not just present a paper; we provide a complete, open-source reproducibility artifact. This includes a Dockerized dashboard with a FastAPI backend and an Ant Design React frontend, allowing researchers to visualize memory traces, run-level results, and the quality-cost Pareto frontier in real-time. We provide automated CLI entrypoints for training the learned controller and running coding evaluations. All code, isolated runs, and trajectories are fully open and reproducible. I invite the committee to open the dashboard locally at port 8044 for an interactive demonstration of our memory traces. Thank you, and I am now open to your questions.",
      qa: "If asked: 'How can I run the training myself?' Respond: 'You can run the training using the CLI command: PYTHONPATH=src python3 -m baham.cli train-rl. It supports custom horizons, task counts, and epochs, and outputs a clean JSON policy file.'"
    },
    {
      id: 13,
      title: "Selected References",
      subtitle: "Papers that frame the baselines and the memory-budget problem",
      visualType: "references",
      bullets: [
        "Lewis et al. (2020). Retrieval-Augmented Generation. NeurIPS.",
        "Kamthan, A. (2026, 27 June). AB-RAG. arXiv:2606.29090. Alignment for Budgeted Retrieval.",
        "Hu et al. (2025). HiAgent: Hierarchical Working Memory.",
        "Zhang et al. (2025/2026). Agentic Plan Caching.",
        "Packer et al. (2023). MemGPT. Liu et al. (2024). Lost in the Middle."
      ],
      notes: "These are the key references. Lewis provides the RAG foundation. Kamthan 2026, AB-RAG, is the closest alignment for Budgeted Retrieval. Hu is HiAgent, Zhang is APC. MemGPT and Lost in the Middle explain why carrying full history in context fails. We compare BA-HAM against Budgeted Retrieval, HiAgent, and APC under the same budgets.",
      qa: "If asked: 'Did you fully reproduce AB-RAG?' Respond: 'No. Budgeted Retrieval is a mechanism-level adaptive budgeted retriever aligned with the AB-RAG family, not a full reproduction of its confidence-estimation loop.'"
    }
  ], []);

  const currentSlide = useMemo(() => slides.find(s => s.id === currentSlideId) || slides[0], [slides, currentSlideId]);

  const handlePrev = () => {
    if (currentSlideId > 1) setCurrentSlideId(currentSlideId - 1);
  };

  const handleNext = () => {
    if (currentSlideId < slides.length) setCurrentSlideId(currentSlideId + 1);
  };

  return (
    <div style={{
      background: theme.bg.editor,
      color: theme.text.primary,
      minHeight: "100vh",
      display: "flex",
      flexDirection: "column",
      fontFamily: "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"
    }}>
      {/* Top Header */}
      <div style={{
        background: theme.bg.chrome,
        borderBottom: `1px solid ${theme.stroke.primary}`,
        padding: "12px 24px",
        display: "flex",
        alignItems: "center",
        justifyContent: "space-between"
      }}>
        <Stack gap={4}>
          <Text weight="bold" size="body" style={{ color: theme.accent.primary }}>
            BA-HAM THESIS DEFENSE
          </Text>
          <Text tone="secondary" size="small">
            Master of Science in Computer Science · Academic Defense Presentation
          </Text>
        </Stack>
        <Row gap={8} align="center">
          <Pill size="sm" active={false}>Professor Persona Enabled</Pill>
          <Button variant="secondary" onClick={() => dispatch({ type: "openFile", path: "docs/DEFENSE_README.md" })}>
            Open Defense Guide
          </Button>
          <Button variant="secondary" onClick={() => dispatch({ type: "openFile", path: "THESIS_DRAFT.md" })}>
            Open Thesis Draft
          </Button>
        </Row>
      </div>

      {/* Main Content Area */}
      <div style={{ display: "flex", flex: 1, overflow: "hidden" }}>
        {/* Left Sidebar - Slide Navigation */}
        <div style={{
          width: "280px",
          background: theme.bg.chrome,
          borderRight: `1px solid ${theme.stroke.primary}`,
          overflowY: "auto",
          padding: "16px 12px",
          display: "flex",
          flexDirection: "column",
          gap: "8px"
        }}>
          <Text weight="semibold" tone="secondary" size="small" style={{ paddingLeft: "8px", marginBottom: "8px" }}>
            SLIDES (13 TOTAL)
          </Text>
          {slides.map(slide => (
            <div
              key={slide.id}
              onClick={() => setCurrentSlideId(slide.id)}
              style={{
                padding: "10px 12px",
                borderRadius: "6px",
                cursor: "pointer",
                background: currentSlideId === slide.id ? theme.fill.secondary : "transparent",
                border: `1px solid ${currentSlideId === slide.id ? theme.stroke.secondary : "transparent"}`,
                transition: "all 0.2s ease"
              }}
            >
              <Row gap={8} align="start">
                <div style={{
                  background: currentSlideId === slide.id ? theme.accent.primary : theme.fill.tertiary,
                  color: currentSlideId === slide.id ? theme.text.onAccent : theme.text.secondary,
                  borderRadius: "4px",
                  width: "20px",
                  height: "20px",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontSize: "11px",
                  fontWeight: "bold",
                  flexShrink: 0,
                  marginTop: "2px"
                }}>
                  {slide.id}
                </div>
                <Stack gap={2} style={{ minWidth: 0 }}>
                  <Text weight={currentSlideId === slide.id ? "semibold" : "normal"} size="small" truncate style={{ color: currentSlideId === slide.id ? theme.text.primary : theme.text.secondary }}>
                    {slide.title}
                  </Text>
                  <Text tone="tertiary" size="small" truncate style={{ fontSize: "10px" }}>
                    {slide.subtitle}
                  </Text>
                </Stack>
              </Row>
            </div>
          ))}
        </div>

        {/* Center/Right Main Slide Viewer */}
        <div style={{ flex: 1, display: "flex", flexDirection: "column", overflowY: "auto", padding: "24px" }}>
          {/* Slide Navigation Controls */}
          <Row justify="space-between" align="center" style={{ marginBottom: "16px" }}>
            <Row gap={8} align="center">
              <Button variant="secondary" disabled={currentSlideId === 1} onClick={handlePrev}>
                Previous Slide
              </Button>
              <Text tone="secondary" size="small" weight="medium">
                Slide {currentSlideId} of {slides.length}
              </Text>
              <Button variant="secondary" disabled={currentSlideId === slides.length} onClick={handleNext}>
                Next Slide
              </Button>
            </Row>
            <Row gap={8}>
              <Pill active={activeTab === "bullets"} onClick={() => setActiveTab("bullets")}>Slide Content</Pill>
              <Pill active={activeTab === "notes"} onClick={() => setActiveTab("notes")}>Speaker Script</Pill>
              <Pill active={activeTab === "qa"} onClick={() => setActiveTab("qa")}>Committee Q&A Tips</Pill>
            </Row>
          </Row>

          {/* Slide Frame (Simulated PowerPoint Slide) */}
          <Card style={{
            background: theme.bg.elevated,
            border: `2px solid ${theme.stroke.secondary}`,
            borderRadius: "12px",
            minHeight: "380px",
            display: "flex",
            flexDirection: "column",
            boxShadow: "none",
            marginBottom: "24px"
          }}>
            <CardHeader trailing={
              <Pill size="sm" active style={{ background: theme.fill.secondary, color: theme.text.primary }}>
                Slide {currentSlideId} / {slides.length}
              </Pill>
            }>
              <span style={{ fontSize: "14px", fontWeight: "bold", color: theme.accent.primary }}>
                BA-HAM Thesis Defense
              </span>
            </CardHeader>
            <CardBody style={{ display: "flex", flexDirection: "column", flex: 1, padding: "24px" }}>
              {/* Slide Title */}
              <Stack gap={4} style={{ marginBottom: "20px" }}>
                <H1 style={{ fontSize: "22px", margin: 0, fontWeight: "bold", color: theme.text.primary }}>
                  {currentSlide.title}
                </H1>
                <Text tone="secondary" size="body" style={{ fontSize: "14px", margin: 0, italic: true }}>
                  {currentSlide.subtitle}
                </Text>
              </Stack>

              <Divider style={{ marginBottom: "20px" }} />

              {/* Slide Content Split: Left Visual Mockup, Right Bullet Points */}
              <Grid columns="1.2fr 1fr" gap={24} style={{ flex: 1, alignItems: "stretch" }}>
                {/* Left Side: Visual Mockup of the Slide */}
                <div style={{
                  background: theme.bg.chrome,
                  border: `1px dashed ${theme.stroke.primary}`,
                  borderRadius: "8px",
                  padding: "16px",
                  display: "flex",
                  flexDirection: "column",
                  justifyContent: "center",
                  minHeight: "220px"
                }}>
                  <Text weight="semibold" tone="tertiary" size="small" style={{ marginBottom: "12px", textTransform: "uppercase", fontSize: "10px", letterSpacing: "0.5px" }}>
                    PowerPoint Slide Visual Layout Mockup
                  </Text>
                  {renderVisualMockup(currentSlide.visualType, theme)}
                </div>

                {/* Right Side: Slide Bullet Points */}
                <Stack gap={12}>
                  <Text weight="semibold" tone="secondary" size="small" style={{ textTransform: "uppercase", fontSize: "10px", letterSpacing: "0.5px" }}>
                    Slide Bullet Points (On Screen)
                  </Text>
                  <ul style={{
                    margin: 0,
                    paddingLeft: "20px",
                    color: theme.text.primary,
                    fontSize: "13px",
                    lineHeight: "1.6"
                  }}>
                    {currentSlide.bullets.map((bullet, idx) => (
                      <li key={idx} style={{ marginBottom: "10px" }}>
                        {bullet}
                      </li>
                    ))}
                  </ul>
                </Stack>
              </Grid>
            </CardBody>
          </Card>

          {/* Bottom Tabs: Speaker Notes or Q&A */}
          <Card>
            <CardHeader trailing={
              <Pill size="sm" active={false}>
                {activeTab === "bullets" ? "Slide Bullet Points" : activeTab === "notes" ? "Presenter Script" : "Defense Preparation"}
              </Pill>
            }>
              {activeTab === "bullets" ? "Slide Text Content" : activeTab === "notes" ? "Professor Speaker Script (Read aloud during defense)" : "Anticipated Committee Questions & Strategy"}
            </CardHeader>
            <CardBody>
              {activeTab === "bullets" && (
                <Stack gap={12}>
                  <Text size="body" weight="medium">
                    This text will be displayed directly on the PowerPoint slide:
                  </Text>
                  <Stack gap={8} style={{ paddingLeft: "12px", borderLeft: `3px solid ${theme.accent.primary}` }}>
                    {currentSlide.bullets.map((bullet, idx) => (
                      <Text key={idx} size="body" tone="primary">
                        • {bullet}
                      </Text>
                    ))}
                  </Stack>
                </Stack>
              )}

              {activeTab === "notes" && (
                <Stack gap={12}>
                  <Callout tone="info" title="Computer Science Professor Persona">
                    <Text size="body" italic>
                      "Deliver this script with steady confidence, emphasizing systems-level trade-offs, rigorous evaluation, and reproducibility. Avoid hand-waving or overclaiming."
                    </Text>
                  </Callout>
                  <Text size="body" style={{ lineHeight: "1.7", fontSize: "14px" }}>
                    {currentSlide.notes}
                  </Text>
                </Stack>
              )}

              {activeTab === "qa" && (
                <Stack gap={12}>
                  <Callout tone="warning" title="Defense Strategy">
                    <Text size="body" weight="semibold">
                      How to handle the committee on this slide:
                    </Text>
                    <Text size="body" style={{ marginTop: "6px" }}>
                      {currentSlide.qa}
                    </Text>
                  </Callout>
                </Stack>
              )}
            </CardBody>
          </Card>
        </div>
      </div>
    </div>
  );
}

// Helper function to render beautiful slide-specific visual mockups
function renderVisualMockup(type: string, theme: any) {
  switch (type) {
    case "title":
      return (
        <Stack gap={12} style={{ textAlign: "center", padding: "16px 0" }}>
          <div style={{
            background: theme.fill.secondary,
            border: `1px solid ${theme.stroke.secondary}`,
            borderRadius: "6px",
            padding: "8px 16px",
            alignSelf: "center"
          }}>
            <Text weight="bold" size="small" style={{ color: theme.accent.primary }}>
              BA-HAM ARCHITECTURE
            </Text>
          </div>
          <H2 style={{ fontSize: "16px", margin: 0 }}>Budget-Aware Hierarchical Agent Memory</H2>
          <Text tone="secondary" size="small">
            Candidate: [Your Name] · Advisor: [Advisor Name]
          </Text>
          <Divider />
          <Row gap={8} justify="center">
            <Pill size="sm" active>5 Memory Tiers</Pill>
            <Pill size="sm" active>Dual Controller</Pill>
            <Pill size="sm" active>Hard Constraints</Pill>
          </Row>
        </Stack>
      );

    case "problem":
      return (
        <Stack gap={8}>
          <Text weight="semibold" size="small" tone="secondary">Why current systems fail</Text>
          <Table
            framed
            striped
            headers={["System", "Strength", "Failure"]}
            rows={[
              ["Budgeted Retrieval", "Cheap / budgeted", "No hierarchy or controller"],
              ["HiAgent", "Subgoal structure", "Budget-blind; cost grows"],
              ["APC", "Cheap plan reuse", "Fact-blind; delayed recall fails"]
            ]}
          />
        </Stack>
      );

    case "objectives":
      return (
        <Stack gap={8}>
          <Text weight="semibold" size="small" tone="secondary">Five defense objectives</Text>
          <Table
            framed
            headers={["#", "Objective"]}
            rows={[
              ["1", "Build BA-HAM: tiers + controller"],
              ["2", "Compare vs Retrieval, HiAgent, APC"],
              ["3", "Measure success, recall, tokens, CNS"],
              ["4", "Ablate controller, index, cache, archive"],
              ["5", "Validate on coding and forex agents"]
            ]}
          />
        </Stack>
      );

    case "references":
      return (
        <Stack gap={6}>
          <Text weight="semibold" size="small" tone="secondary">Selected references</Text>
          <Text size="small">1. Lewis et al. (2020) RAG</Text>
          <Text size="small">2. Kamthan (2026) AB-RAG</Text>
          <Text size="small">3. Hu et al. (2025) HiAgent</Text>
          <Text size="small">4. Zhang et al. (2025/2026) APC</Text>
          <Text size="small">5. Packer (2023) · Liu (2024)</Text>
        </Stack>
      );

    case "gap":
      return (
        <Stack gap={10}>
          <Text weight="semibold" size="small" tone="secondary">SOTA Comparison Matrix</Text>
          <Table
            framed
            striped
            headers={["Paradigm", "Hierarchy", "Budget-Aware", "Factual Recall"]}
            rows={[
              ["Budgeted Retrieval", "No", "Yes (top-k)", "Partial"],
              ["HiAgent (SOTA)", "Yes (subgoals)", "No (budget-blind)", "Yes"],
              ["APC (SOTA)", "No (templates)", "Yes (compact)", "No (factual-blind)"],
              ["BA-HAM (Ours)", "Yes (5 tiers)", "Yes (explicit)", "Yes (100% recall)"]
            ]}
          />
        </Stack>
      );

    case "rqs":
      return (
        <Grid columns={2} gap={10}>
          <Card style={{ padding: "8px" }}>
            <CardHeader trailing={<Pill size="sm" active>RQ1</Pill>}>Control</CardHeader>
            <CardBody style={{ padding: "4px 0 0 0" }}>
              <Text size="small" tone="secondary">Does budgeted hierarchical control beat SOTA on the Pareto frontier?</Text>
            </CardBody>
          </Card>
          <Card style={{ padding: "8px" }}>
            <CardHeader trailing={<Pill size="sm" active>RQ2</Pill>}>Mechanism</CardHeader>
            <CardBody style={{ padding: "4px 0 0 0" }}>
              <Text size="small" tone="secondary">Which BA-HAM tiers and controller parts are strictly necessary?</Text>
            </CardBody>
          </Card>
          <Card style={{ padding: "8px" }}>
            <CardHeader trailing={<Pill size="sm" active>RQ3</Pill>}>Learnability</CardHeader>
            <CardBody style={{ padding: "4px 0 0 0" }}>
              <Text size="small" tone="secondary">Can RL match/beat the utility twin under hard constraints?</Text>
            </CardBody>
          </Card>
          <Card style={{ padding: "8px" }}>
            <CardHeader trailing={<Pill size="sm" active>RQ4</Pill>}>Validity</CardHeader>
            <CardBody style={{ padding: "4px 0 0 0" }}>
              <Text size="small" tone="secondary">Does the controller seam transfer to coding and forex agents?</Text>
            </CardBody>
          </Card>
        </Grid>
      );

    case "architecture":
      return (
        <Stack gap={8}>
          <Text weight="semibold" size="small" tone="secondary">The Five-Tier Store & Controller Flow</Text>
          <div style={{
            display: "flex",
            flexDirection: "column",
            gap: "4px",
            background: theme.bg.chrome,
            padding: "8px",
            borderRadius: "6px",
            border: `1px solid ${theme.stroke.primary}`
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", background: theme.fill.tertiary, padding: "4px 8px", borderRadius: "4px" }}>
              <Text size="small" weight="medium">1. Working Memory</Text>
              <Text size="small" tone="tertiary">Active Subgoals</Text>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", background: theme.fill.tertiary, padding: "4px 8px", borderRadius: "4px" }}>
              <Text size="small" weight="medium">2. Episodic Memory</Text>
              <Text size="small" tone="tertiary">Raw Transcript</Text>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", background: theme.fill.tertiary, padding: "4px 8px", borderRadius: "4px" }}>
              <Text size="small" weight="medium">3. Semantic Fact Index</Text>
              <Text size="small" tone="tertiary">Compact Evidence</Text>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", background: theme.fill.tertiary, padding: "4px 8px", borderRadius: "4px" }}>
              <Text size="small" weight="medium">4. Plan-Cache</Text>
              <Text size="small" tone="tertiary">Procedural Templates</Text>
            </div>
            <div style={{ display: "flex", justifyContent: "space-between", background: theme.fill.tertiary, padding: "4px 8px", borderRadius: "4px" }}>
              <Text size="small" weight="medium">5. Compressed Archive</Text>
              <Text size="small" tone="tertiary">Historical Summary</Text>
            </div>
          </div>
          <Row justify="space-between" align="center" style={{ background: theme.fill.secondary, padding: "6px 10px", borderRadius: "4px" }}>
            <Text size="small" weight="semibold" style={{ color: theme.accent.primary }}>Dual Controller Seam</Text>
            <Text size="small" tone="secondary">Utility Twin / Learned Policy</Text>
          </Row>
        </Stack>
      );

    case "protocol":
      return (
        <Stack gap={8}>
          <Text weight="semibold" size="small" tone="secondary">Evaluation Parameters</Text>
          <Grid columns={3} gap={8}>
            <div style={{ background: theme.fill.tertiary, padding: "8px", borderRadius: "6px", textAlign: "center" }}>
              <Text weight="bold" size="body" style={{ color: theme.accent.primary }}>Strict</Text>
              <Text size="small" tone="secondary">1,000 Tokens</Text>
            </div>
            <div style={{ background: theme.fill.tertiary, padding: "8px", borderRadius: "6px", textAlign: "center" }}>
              <Text weight="bold" size="body" style={{ color: theme.accent.primary }}>Balanced</Text>
              <Text size="small" tone="secondary">4,000 Tokens</Text>
            </div>
            <div style={{ background: theme.fill.tertiary, padding: "8px", borderRadius: "6px", textAlign: "center" }}>
              <Text weight="bold" size="body" style={{ color: theme.accent.primary }}>Generous</Text>
              <Text size="small" tone="secondary">16,000 Tokens</Text>
            </div>
          </Grid>
          <Divider />
          <Row gap={8} justify="center">
            <Pill size="sm" active>Success Rate</Pill>
            <Pill size="sm" active>Delayed Recall</Pill>
            <Pill size="sm" active>Token Cost</Pill>
            <Pill size="sm" active>CNS Metric</Pill>
          </Row>
        </Stack>
      );

    case "results":
      return (
        <Stack gap={8}>
          <Text weight="semibold" size="small" tone="secondary">Controlled Benchmark Results</Text>
          <Table
            framed
            striped
            headers={["Architecture", "Success", "Recall", "Mean Tokens", "CNS"]}
            rows={[
              ["BA-HAM (Ours)", "1.0000", "1.0000", "473.07", "0.00368"],
              ["HiAgent (SOTA)", "0.9694", "0.9722", "1256.93", "0.00136"],
              ["APC (SOTA)", "0.0370", "0.0370", "238.15", "0.00023"]
            ]}
            rowTone={["success", "neutral", "danger"]}
          />
          <Callout tone="success" style={{ padding: "4px 8px" }}>
            <Text size="small" weight="semibold">BA-HAM cuts token costs by 62.4% vs. HiAgent at matched quality.</Text>
          </Callout>
        </Stack>
      );

    case "ablations":
      return (
        <Stack gap={8}>
          <Text weight="semibold" size="small" tone="secondary">Ablation Impact on Token Cost & Recall</Text>
          <Table
            framed
            striped
            headers={["Configuration", "Delayed Recall", "Token Cost", "Impact"]}
            rows={[
              ["Full BA-HAM", "1.00", "473.07", "Optimal Baseline"],
              ["- No Controller", "1.00", "1230.15", "+160% Token Inflation"],
              ["- No Semantic Index", "0.15", "410.20", "-85% Recall Collapse"],
              ["- No Plan-Cache", "1.00", "680.40", "+43% Token Inflation"]
            ]}
          />
        </Stack>
      );

    case "agents":
      return (
        <Stack gap={10}>
          <Text weight="semibold" size="small" tone="secondary">Real-World Agent Bridges</Text>
          <Grid columns={2} gap={12}>
            <Card style={{ padding: "8px" }}>
              <CardHeader trailing={<Pill size="sm" active>Coding</Pill>}>Software Agent</CardHeader>
              <CardBody style={{ padding: "4px 0 0 0" }}>
                <Text size="small" tone="secondary">Repository-scale edits. Perfect recall across 1,000-step horizons. Context stays bounded.</Text>
              </CardBody>
            </Card>
            <Card style={{ padding: "8px" }}>
              <CardHeader trailing={<Pill size="sm" active>Forex</Pill>}>MetaTrader 5</CardHeader>
              <CardBody style={{ padding: "4px 0 0 0" }}>
                <Text size="small" tone="secondary">Multi-pair RSI(14) analysis & live trading. 30.6% fewer tokens than HiAgent.</Text>
              </CardBody>
            </Card>
          </Grid>
        </Stack>
      );

    case "limitations":
      return (
        <Grid columns={2} gap={12}>
          <Stack gap={6}>
            <Text weight="bold" size="small" style={{ color: theme.text.primary }}>Limitations</Text>
            <div style={{ background: theme.fill.tertiary, padding: "8px", borderRadius: "6px", fontSize: "11px" }}>
              • Synthetic simulator ceiling effects<br />
              • Token count is a cost proxy<br />
              • Simple linear policy model
            </div>
          </Stack>
          <Stack gap={6}>
            <Text weight="bold" size="small" style={{ color: theme.accent.primary }}>Future Work</Text>
            <div style={{ background: theme.fill.secondary, padding: "8px", borderRadius: "6px", fontSize: "11px" }}>
              • Large-scale SWE-bench runs<br />
              • Multi-model family testing<br />
              • Transformer routing policies
            </div>
          </Stack>
        </Grid>
      );

    case "reproducibility":
      return (
        <Stack gap={8}>
          <Text weight="semibold" size="small" tone="secondary">Reproducibility Commands & Dashboard</Text>
          <div style={{ background: theme.fill.tertiary, padding: "8px", borderRadius: "6px" }}>
            <Code style={{ display: "block", fontSize: "11px", marginBottom: "4px" }}>
              # Run Long-Horizon Coding Eval
              python3 -m baham.cli coding-eval
            </Code>
            <Code style={{ display: "block", fontSize: "11px" }}>
              # Train Learned Controller
              python3 -m baham.cli train-rl
            </Code>
          </div>
          <Row justify="space-between" align="center" style={{ background: theme.fill.secondary, padding: "6px 10px", borderRadius: "4px" }}>
            <Text size="small" weight="semibold">Docker Dashboard</Text>
            <Text size="small" tone="secondary">http://127.0.0.1:8044</Text>
          </Row>
        </Stack>
      );

    default:
      return null;
  }
}
