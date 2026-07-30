# Budget-Aware Memory Architectures Prototype

Research prototype for **Budget-Aware Memory Architectures for Long-Horizon Agentic Systems**.

The thesis topic remains broad. The implemented artifact is named **BA-HAM**: Budget-Aware Hierarchical Agent Memory. BA-HAM is the proposed architecture evaluated inside the research.

## What this prototype includes

- Five memory tiers: working, episodic, semantic, plan-cache, compressed archive.
- Budget controller using quality/relevance/safety minus cost/latency/risk utility.
- Optional learned BA-HAM RL controller trained from utility-teacher labels and logged agent trajectories.
- Benchmark architectures: HiAgent-style hierarchical working memory, Agentic Plan Caching-style procedural memory, and BA-HAM.
- Three budget regimes: strict, balanced, generous.
- Synthetic long-horizon tasks with clean/noisy/stale/poisoned stress conditions.
- JSONL logs, CSV/JSON summaries, per-step token curves, and RL training manifests.
- Deterministic simulation and unit tests run locally; real coding/forex agents require an LLM backend.

## Quick start

```bash
cd /Users/macintosh/development/budget-aware-memory-architectures-prototype
PYTHONPATH=src python3 -m baham.cli --help
PYTHONPATH=src python3 -m baham.cli coding-eval --out outputs/coding_eval
PYTHONPATH=src python3 -m baham.cli train-rl --out outputs/rl/baham_policy.json
PYTHONPATH=src python3 -m unittest discover -s tests
```

`train-rl` imitates the BA-HAM utility controller, then fine-tunes the same
discrete memory-action policy with REINFORCE. If `outputs/rl/trajectories/`
contains logged real-agent retrieve episodes, the command auto-loads them for
convenience and records that fact explicitly in a sidecar manifest next to the
checkpoint, e.g. `outputs/rl/baham_policy.manifest.json`.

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
- latency proxy
- retrieval precision
- useful-memory ratio
- redundant-context ratio
- plan consistency
- robustness under noisy/stale/poisoned memory
- cost-normalized success

See `docs/BENCHMARK_BASELINE_ALIGNMENT.md` for how the HiAgent and Agentic Plan Caching comparators are aligned with their research-paper mechanisms. See `docs/REFINED_EVALUATION_GUIDANCE.md` for the current correctness/evidence status, `docs/LONG_HORIZON_VALIDATION.md` for long-horizon validation notes, and `docs/METHODOLOGY_HARDENING.md` for the latest oracle-leakage and reproducibility hardening. For thesis-defense preparation, committee Q&A, and publication framing, see `docs/DEFENSE_README.md`. The results should be treated as controlled prototype evidence until retrieval/cost estimation and real-model evaluation are strengthened.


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

Current benchmark focus: HiAgent primary and Agentic Plan Caching secondary.
Run the current long-horizon coding evaluation with:

```bash
PYTHONPATH=src python3 -m baham.cli coding-eval --out outputs/coding_eval
PYTHONPATH=src python3 -m baham.cli inspect outputs/coding_eval/summary.csv
```

The thesis benchmark architecture set includes `hiagent`,
`agentic_plan_caching`, and `baham` by default. The `hiagent` baseline is the
primary deterministic proxy for hierarchical working-memory management in
long-horizon agent tasks. The `agentic_plan_caching` baseline is the secondary
deterministic proxy for test-time procedural memory that reuses successful
plans.
