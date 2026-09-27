# Designing and Developing a Long-Horizon Agent

A practical methodology for building long-horizon agentic systems, grounded in the
**BA-HAM** reference implementation in this repository. Use it as an engineering
guide and as a defense handout: each phase links to the concrete files that
implement it.

> **Core design principle**
> A long-horizon agent is a bounded loop over a *tiered, budget-governed memory*.
> The intelligence is not only in the LLM — it is in **what you choose to remember,
> forget, and retrieve at each step under an explicit cost constraint.**

---

## What makes a task "long-horizon"?

A task is long-horizon when a decision or fact from an early step is required many
steps later, so the agent cannot succeed by reacting only to the latest
observation. This *delayed dependency* is the defining property and the reason
memory management — not just a bigger context window — is the central problem.

Three failure modes dominate as the horizon grows:

1. **Cost blowup** — naive context retention scales token cost and latency.
2. **Lost facts** — key early details get dropped or buried ("lost in the middle").
3. **Contamination** — stale, conflicting, or poisoned memory corrupts reasoning.

The rest of this document is a phased plan for building an agent that survives all
three.

---

## Phase 1 — Define the task and the horizon

Pin these down before writing code:

- **Horizon length** — how many steps until completion (10? 30? 100+)?
- **Delayed dependencies** — which early facts must survive to the end?
- **Failure modes** — which of cost / recall / contamination is most dangerous here?
- **Success criteria** — measurable end conditions (tests pass, correct answer, task done).

**In this repo:** tasks encode delayed dependencies explicitly.

- `src/baham/models.py` — `Task`, `TaskStep` (`required_facts`, `final_required`).
- `data/tasks/*.jsonl` — the real-world task sets (`long_horizon_apps.jsonl`,
  `empirical_repo_20.jsonl`, `empirical_smoke.jsonl`) with synthesis, planning, and
  long-horizon recall tasks.

---

## Phase 2 — Design the core agent loop

Every long-horizon agent is a closed loop. Keep it framework-agnostic:

```
perceive → retrieve memory → plan/decide (LLM) → act (tool) → observe → write memory → repeat
```

Design rules:

- **One decision per step** — a single structured action keeps the loop debuggable.
- **Strict output contract** — JSON with `thought` / `action` / `args` / `final_answer`.
- **Hard step ceiling** — `max_steps` guarantees termination.

**In this repo:**

- `src/baham/agents/base.py` — `RealMemoryAgent` defines the loop, the system
  prompt/output contract, and the retrieve/write seams.
- `src/baham/llm.py` — `call_chat` (live LLM call) and `parse_json_action`
  (tolerant JSON parsing for the action contract).

---

## Phase 3 — Design the memory architecture (the heart of it)

Do not use one flat buffer. Use **tiers**, each with a distinct job. For each tier
decide four policies: **write**, **abstract**, **evict**, **retrieve**.

| Tier | Holds | Purpose |
| :--- | :--- | :--- |
| Working | current step state | immediate reasoning |
| Episodic | raw interaction history | recent detail |
| Semantic | abstracted facts + evidence | compact long-term recall |
| Plan-cache | reusable procedures | avoid re-planning |
| Archive | compressed evicted traces | bounded infinite history |

**In this repo:**

- `src/baham/models.py` — `Tier`, `MemoryItem` (carries `salience`, `trust`,
  `risk`, provenance).
- `src/baham/memory.py` — `MemoryStore` and the per-architecture retrieval
  policies (`retrieve_hiagent`, `retrieve_agentic_plan_cache`, and the BA-HAM
  tiered retrieval).

---

## Phase 4 — Add a budget-aware controller

An agent that retrieves everything explodes in cost and gets lost in the middle.
Gate retrieval with an explicit utility function, and apply hard gates *before*
utility is even considered.

Utility (conceptual form):

```
U(m) = w_s·salience + w_r·relevance + w_trust·safety + tier_bonus
       − w_c·token_cost − w_risk·risk
```

Hard gates applied first:

- **Relevance gate** — drop off-topic items.
- **Safety gate** — drop untrusted / poisoned items.
- **Diversity filter** — drop near-duplicates to protect the context window.

Expose **budget regimes** so the same agent adapts to cost pressure. This is what
makes the agent *budget-aware* rather than merely hierarchical.

**In this repo:**

- `src/baham/agent.py` — `SimulatedAgent` implements the utility scoring, gating,
  and diversity filtering (see the `salience` / `trust` / `risk` assignments).
- `src/baham/budgets.py` — budget definitions per regime.
- `src/baham/models.py` — `BudgetRegime` = `STRICT` / `BALANCED` / `GENEROUS`.
- `src/baham/memory_controller.py` — `MemoryController` Protocol (`retrieve`,
  `write`): the framework-agnostic seam the loop uses so policy stays decoupled
  from orchestration.

---

## Phase 5 — Build the tools and environment interface

The agent acts through tools. Design them for safety and token-efficiency:

- **Read-only first** — list / search / read / outline are cheap and safe.
- **Write / side-effecting tools gated** behind explicit flags.
- **Allowlists** for anything that executes commands.
- **Token-aware outputs** — truncate large results; offer structured views
  (e.g. an outline) instead of dumping whole files.

**In this repo:**

- `src/baham/agents/coding.py` — repo tools: `list_files`, `search_files`, `grep`,
  `view_outline`, `read_file`, `edit_file`/`write_file` (gated by `allow_write`),
  `run_tests`/`run_command` (allowlisted).
- `src/baham/integrations/metatrader5.py` — MetaTrader 5 forex tools with a
  stateful mock mode and dry-run/`allow_orders` gating for side effects.

---

## Phase 6 — Choose orchestration

Wrap the loop in an orchestrator that gives routing, retries, and observability —
and keep a fallback so the agent still runs if the framework is unavailable.

- **State graph** — explicit nodes/edges; easy to add retry-on-bad-JSON and to log
  every transition.
- **Legacy fallback** — a plain Python loop when the graph library is missing.

**In this repo:**

- `src/baham/agents/langgraph_runner.py` — the LangGraph state graph
  (`retrieve → llm → tool → finish`, with bounded parse-error retries).
- `src/baham/agents/base.py` — `_run_legacy` fallback loop.

---

## Phase 7 — Engineer for robustness

Long horizons accumulate failure. Build defenses in from the start:

- **Bad-output recovery** — tolerant JSON parsing + bounded retries.
- **Contamination handling** — stress-test with noisy / stale / conflicting /
  **poisoned** memory; quarantine untrusted items via the safety gate.
- **Provenance** — tag every memory with its source for trust-filtering and
  evidence citation.
- **Determinism where possible** — `temperature=0` and seeded runs for
  reproducibility.

**In this repo:**

- `src/baham/llm.py` — `_parse_relaxed_action` best-effort recovery.
- `src/baham/agent.py` — `risk` / `trust` assignment and poisoned-item handling in
  the memory write path (`SimulatedAgent`).
- `src/baham/memory.py` — per-architecture retrieval and safety-aware gating.

---

## Phase 8 — Evaluate rigorously

You cannot claim "long-horizon" without measuring it. Design the evaluation before
scaling up.

- **Metrics** — task success, **delayed-recall success** (the long-horizon-specific
  metric), token cost, tokens/step, Tokens @ H / extra-step tail when traces
  exist, cost-normalized success, robustness.
- **Controlled benchmark** — deterministic simulation isolates memory logic from
  LLM stochasticity.
- **Real-world bridge** — live-LLM agents (coding, forex) for external validity.
- **Ablations** — remove each tier / the controller to prove marginal contribution.

**In this repo:**

- `src/baham/coding_evaluation.py` — `run_coding_evaluation`,
  `aggregate_by_architecture` (summary/CSV outputs).
- `src/baham/empirical.py` — `run_empirical` for real-model document-QA evaluation.
- `src/baham/scoring.py`, `src/baham/costing.py` — metric and token accounting.
- `src/baham/web/app.py` — dashboard API, including the reproduce/compare endpoints
  for isolated per-architecture runs.

---

## Phase 9 — Iterate in the order that matters

A development order that avoids wasted work:

1. **No memory** → baseline; watch it fail on delayed recall.
2. **Episodic memory** → recall improves, cost grows.
3. **Controller + budget** → cost drops, recall holds.
4. **Semantic / plan-cache / archive tiers** → long-horizon recall under tight budgets.
5. **Stress conditions** → prove robustness against contamination.
6. **Swap simulator → live LLM** → prove it is real, not a simulator artifact.

This mirrors the ablation architectures in the `Architecture` enum in
`src/baham/models.py` (`baham_no_controller`, `baham_no_semantic`,
`baham_no_plan_cache`, `baham_no_archive`), which let you measure each layer's
contribution directly.

---

## Reference: where each phase lives

| Phase | Primary files |
| :--- | :--- |
| 1. Task & horizon | `models.py`, `data/tasks/*.jsonl` |
| 2. Agent loop | `agents/base.py`, `llm.py` |
| 3. Memory tiers | `memory.py`, `models.py` |
| 4. Budget controller | `agent.py`, `budgets.py`, `memory_controller.py` |
| 5. Tools & environment | `agents/coding.py`, `integrations/metatrader5.py` |
| 6. Orchestration | `agents/langgraph_runner.py`, `agents/base.py` |
| 7. Robustness | `llm.py`, `agent.py`, `memory.py` |
| 8. Evaluation | `coding_evaluation.py`, `empirical.py`, `scoring.py`, `costing.py`, `web/app.py` |
| 9. Iteration / ablations | `models.py` (`Architecture` enum) |

---

## See also

- `THESIS_DRAFT.md` — full thesis, including the Memory Management Trilemma and the
  SOTA vs. BA-HAM benchmark.
- `docs/DEFENSE_README.md` — defense framing, likely committee questions, and
  reproduction commands.
- `mastery.md` — learning path from master to expert in agent memory management.
