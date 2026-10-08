# Budget-Aware Memory Architectures Prototype

Research prototype for **Budget-Aware Memory Architectures for Long-Horizon Agentic Systems**.

The thesis topic remains broad. The implemented artifact is named **BA-HAM**: Budget-Aware Hierarchical Agent Memory. BA-HAM is the proposed architecture evaluated inside the research.

## What this prototype includes

- Five memory tiers: working, episodic, semantic, plan-cache, compressed archive.
- Budget controller using quality/relevance/safety minus cost/latency/risk utility.
- Optional learned BA-HAM RL controller trained from utility-teacher labels and logged agent trajectories.
- Benchmark architectures: Budgeted Retrieval, HiAgent-style hierarchical working memory, Agentic Plan Caching-style procedural memory, and BA-HAM.
- Three budget regimes: strict, balanced, generous.
- Synthetic long-horizon tasks with clean/noisy/stale/poisoned stress conditions.
- JSONL logs, CSV/JSON summaries, per-step token curves, tokens/step plus a shared-horizon (`Tokens @ H`) / tail split, and RL training manifests.
- Deterministic simulation is a supporting mechanism check. The primary experiment is the live MetaTrader 5 forex agent (`forex-eval` / Experiment 55). Real forex runs require an LLM backend.
- Forex agent tools include single-pair RSI/order actions and a multi-pair RSI workflow that places one capped order per requested pair when live orders are enabled.

## Quick start

```bash
cd /Users/macintosh/development/budget-aware-memory-architectures-prototype
PYTHONPATH=src python3 -m baham.cli --help
PYTHONPATH=src python3 -m baham.cli coding-eval --out outputs/coding_eval
PYTHONPATH=src python3 -m baham.cli train-rl --out outputs/rl/baham_policy.json
bash scripts/run_rq3_heldout_eval.sh
bash scripts/run_defense_forex_eval.sh
PYTHONPATH=src python3 -m unittest discover -s tests
```

`train-rl` imitates the BA-HAM utility controller, then fine-tunes the same
discrete memory-action policy with REINFORCE. `eval-rl` then compares `baham`
against `baham_utility` on held-out delayed-recall tasks (RQ3). If
`outputs/rl/trajectories/` contains logged real-agent retrieve episodes, the
train command auto-loads them for convenience and records that fact explicitly
in a sidecar manifest next to the checkpoint, e.g.
`outputs/rl/baham_policy.manifest.json`.

## RL controller training and provenance

BA-HAM's learned controller is trained from two evidence sources:

1. **Utility teacher labels** — the interpretable BA-HAM utility controller
   (`infer_expert_action`) provides expert actions over the same discrete action
   space used by the learned policy.
2. **Agent trajectory logs** — real coding/forex agent runs can log retrieve
   decisions under `outputs/rl/trajectories/`; those logs provide imitation
   examples and replayed policy actions for REINFORCE.

For reproducibility, every `train-rl` run now writes a sidecar manifest:

```bash
PYTHONPATH=src python3 -m baham.cli train-rl --out outputs/rl/baham_policy.json
cat outputs/rl/baham_policy.manifest.json
```

The manifest records whether logged trajectories were used, whether they were
auto-discovered or explicitly passed with `--trajectories`, the trajectory path,
logged episode/run IDs, logged step count, synthetic task count, seed, budget
regime, and training epochs. This is important: publication/defense results
should cite the manifest and should not compare checkpoints trained with
different hidden local trajectory sets. Use `--trajectories <path>` for an
explicit logged dataset, or point it at an empty/nonexistent directory when you
want a synthetic-only run.

## Research use

The prototype is designed to produce pilot Chapter Four/Five evidence:

- task success
- estimated token cost
- tokens per step, and when traces exist Tokens @ H (prefix through the shortest completed run) plus extra-step tail tokens
- latency proxy
- retrieval precision
- useful-memory ratio
- redundant-context ratio
- plan consistency
- robustness under noisy/stale/poisoned memory
- cost-normalized success

See `docs/BENCHMARK_BASELINE_ALIGNMENT.md`, `docs/BASELINE_PAPER_ALIGNMENT_AUDIT.md`, and `docs/AUTHOR_CODE_REPRODUCTION_STATUS.md` for how Budgeted Retrieval, HiAgent, and Agentic Plan Caching comparators are aligned with the research question, related mechanisms, paper-level baseline claims, and author-code reproduction limits. See `docs/REFINED_EVALUATION_GUIDANCE.md` for the current correctness/evidence status, `docs/LONG_HORIZON_VALIDATION.md` for long-horizon validation notes, and `docs/METHODOLOGY_HARDENING.md` for the latest oracle-leakage and reproducibility hardening. For thesis-defense preparation, committee Q&A, and publication framing, see `docs/DEFENSE_README.md`. The results should be treated as controlled prototype evidence until retrieval/cost estimation and real-model evaluation are strengthened.


## Dashboard UI

A professional FastAPI + Ant Design dashboard is available. See `docs/DASHBOARD.md`.

Quick backend/frontend development run:

```bash
pip install -e .
PYTHONPATH=src uvicorn baham.web.app:app --reload --host 127.0.0.1 --port 8000
cd frontend && npm install && npm run dev
```

Open `http://127.0.0.1:5173`.

## Docker

Run the professional FastAPI + Ant Design dashboard in Docker:

```bash
docker compose up --build
```

Open `http://127.0.0.1:8044`.

See `docs/DOCKER.md` for details.

## Thesis defense

Advisor-style review, committee Q&A, publication framing, and reproduction commands:

- `docs/DEFENSE_README.md`
- `THESIS_DRAFT.md`
- `mastery.md`

## Publication strengthening

Publication-oriented contribution claims and next-step evaluation improvements are documented in:

- `docs/PUBLICATION_CONTRIBUTION_CLAIMS.md`
- `docs/PUBLICATION_STRENGTHENING_PLAN.md`
- `docs/PUBLICATION_UPGRADE_LOG.md`
- `docs/HYBRID_RETRIEVAL_UPGRADE.md`

Current status: promising pilot evidence. Before submission, strengthen the work with tokenizer-aware cost estimation, repeated seeded task variants, stronger archive/plan-cache stress tests, confidence intervals, and publication-ready Pareto analyses.

The RQ1 statistical result is the deterministic ten-seed store matrix (manuscript Table tab:seed10). It is fully regenerable from source:

```bash
PYTHONPATH=src python3 -m baham.cli store-matrix \
  --out outputs/publication_hybrid_external_ablations_seed10
```

This runs all 11 architectures over the 18-task stress suite × 10 seeds × 3 budget regimes (5,940 rows) and writes `summary.json`, `rows.csv`, and `manifest.json`. `tests/test_manuscript_consistency.py` locks the manuscript results tables (seed-10 matrix, `step50_live`, `T1_T18`, RQ2 knockout, RQ3 held-out) to their committed artifacts, so a reported number cannot diverge from its artifact without failing CI.

Current benchmark focus: BA-HAM against Budgeted Retrieval, HiAgent, and Agentic Plan Caching.
The reported RQ4 evidence is the live forex tool loop. `coding-eval` is an implemented driver, not a reported thesis table.
Run the long-horizon coding evaluation with:

```bash
PYTHONPATH=src python3 -m baham.cli coding-eval --out outputs/coding_eval
PYTHONPATH=src python3 -m baham.cli inspect outputs/coding_eval/summary.csv
```

The thesis benchmark architecture set includes **Budgeted Retrieval**, HiAgent,
Agentic Plan Caching, and BA-HAM by default. The legacy internal key `fixed_rag`
is reported externally as **Budgeted Retrieval**: an adaptive/budgeted RAG baseline. It starts with a
small relevance-ranked pack, estimates whether that evidence is sufficient from
query coverage and relevance, and retrieves more only while the active top-k and
context-token budget allow. This reflects adaptive-retrieval work that pulls only
as much evidence as a query needs (e.g. Self-RAG, Asai et al. 2024; Adaptive-RAG,
Jeong et al. 2024), while staying a mechanism-level comparator whose sufficiency
signal is a deterministic lexical-coverage heuristic, not a learned estimator. It has no BA-HAM hierarchy maintenance, fact index,
archive, plan cache, utility controller, or learned RL policy. The `hiagent`
baseline is the deterministic proxy for hierarchical working-memory management
in long-horizon agent tasks. The `agentic_plan_caching` baseline is the
deterministic proxy for test-time procedural memory that reuses successful plans.


### Cross-domain publication matrix

To address task diversity, repeated seeds, and a second benchmark family:

```bash
PYTHONPATH=src python3 -m baham.cli publication-eval \
  --out outputs/publication_eval \
  --seeds 0,1,2,3,4 \
  --budget-regime balanced
```

The command can run forex plus coding/app-building tasks across the thesis benchmark architecture set and report means, sample standard deviations, and 95% confidence-interval half-widths. A completed coding matrix is not part of the reported RQ4 evidence.


### 126-pair RSI forex stress task

`data/tasks/forex_126_rsi_trade.jsonl` defines a full-universe RSI workflow. It analyzes up to 126 currency pairs and, only when live orders are explicitly enabled, places one capped order (`max_units=1`) on the strongest RSI signal via `order_mode=best_signal`. This is intended as a long-horizon memory/control stress task, not evidence of trading profitability.
