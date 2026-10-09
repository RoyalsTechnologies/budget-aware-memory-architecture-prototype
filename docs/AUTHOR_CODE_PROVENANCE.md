# Author-code provenance and mechanism fidelity (verified 2026-10-09)

This record checks two things: whether the "author code" this project cites
was actually written by each paper's authors, and how closely each
shared-harness comparator follows that code. Verification used read-only
GitHub metadata and source reads. No third-party code was copied into this
repository or executed.

## Verdict

| Baseline | Official author code? | Pinned reference | License | Correct label for the thesis |
|---|---|---|---|---|
| HiAgent (Hu et al., ACL 2025) | **Yes**: `HiAgent2024/HiAgent` (created 2024-08-16, title matches the paper, 76 stars) | `cebdd8e4eacec1a532ce2c0041db8902217b90ba` (HEAD); code first released in `2e80ceee71d50e2234741b36b89353933fc76b5d` (2025-02-16) | None declared | **Author-code-informed** mechanism comparator |
| APC (Zhang, Wornow, Olukotun; arXiv 2506.14852) | **Not found.** The only public APC repository, `amangupta25/agentic-plan-cache`, was created 2026-03-02, nine months after the paper, by an account that is not one of the paper's authors (2 stars). | n/a | n/a | **Paper-informed** mechanism proxy. A third-party reimplementation was consulted for engineering defaults; it is *not* author code |
| Budgeted Retrieval | No single canonical system; anchored to adaptive retrieval (Self-RAG; Adaptive-RAG) | n/a | n/a | Mechanism-level proxy |

**Correction made with this record.** Earlier docs and code comments called
the APC comparator "author-code-informed" and referred to the third-party
repository as "the author PlanCache" or "APC author code". Those labels were
wrong and have been changed to "third-party reimplementation". The APC design
itself (keyword-keyed cache, template extraction that strips instance
specifics, adaptation on a hit) follows the paper. Two details come only from
the third-party code, not from the paper: one normalized key per entry, and LRU
eviction at 128 entries.

## HiAgent: what the author code does vs. this project's proxy

Source read: `agentboard/agents/cme_final.py` (`ContextEfficientAgentV2`) and
`agentboard/agents/summarize.py` at `cebdd8e`.

| Mechanism | Author code | This project's `hiagent` proxy | Effect of the deviation |
|---|---|---|---|
| Subgoal boundaries | The model emits `Subgoal: …` lines | Inferred from changes in the step plan | Neutral to small; boundaries may differ |
| Completed-subgoal compression | **LLM-generated** 1–2 sentence summary (`TrajectorySummarizer`); last observation used as fallback; summarization off for gripper and blocksworld | **Deterministic extractive** summary (actions plus evidence facts) | **Favours HiAgent**: keeps exact values that an abstractive summary drops, and costs no extra LLM calls |
| Summarizer cost | One extra LLM call per completed subgoal, every turn the history is re-serialised | Zero | **Favours HiAgent** on tokens. Real HiAgent costs more |
| Active subgoal | Full action-observation detail | Full detail (working chunk) | Aligned |
| `retrieve(id, …)` | Model-requested only; the set resets when a new subgoal starts | Honours explicit `retrieve(…)` **and** auto-expands summarized subgoals that the retriever selects | **Favours HiAgent** (more recall for free) |
| Context bound | Model context length only (drops oldest turns) | Shared token and retrieval budget | Required for a fair, budget-matched comparison |

**Implication.** Every material deviation makes the proxy *stronger or
cheaper* than the author's HiAgent. BA-HAM's measured advantages over HiAgent
in this harness are therefore conservative. This is the defensible direction
for a thesis claim, and it should be stated as such.

**Second provenance caveat.** `summarize.py`, the summarizer the paper's
mechanism depends on, is absent from the 2025-02-16 code release. It was
added on 2026-04-15 in a commit stating it had been "referenced by
cme_final.py but was never committed". The summarizer now in the repository
may therefore not be the one used for the paper's reported numbers.

## Running the author code (experimenter's decision)

This repository does not vendor or execute third-party code. HiAgent declares
no license, so copying it in would be redistribution. To run the author system
on its own benchmark, fetch it as a pinned submodule (a reference, not a copy)
with `scripts/fetch_author_code.sh`, then follow its README:

- Python 3.8.18 environment (`conda create -n hiagent python=3.8.18`).
- AgentBoard environment and data (the repository builds on hkust-nlp/AgentBoard).
- `agentboard/.env` with `PROJECT_PATH` and `OPENAI_API_KEY`.
- The README asks for CUDA. Plan for a Linux GPU machine; on this Mac it is
  not runnable as written.
- `bash evaluate_model.sh`.

Report native-harness numbers separately from shared-harness numbers. They
differ in prompt, model, tool interface and environment, so they are not a
controlled comparison with BA-HAM. They are a check that the proxy's behaviour
is in a plausible range.
