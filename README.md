# Budget-Aware Memory Architectures Prototype

Research prototype for **Budget-Aware Memory Architectures for Long-Horizon Agentic Systems**.

The thesis topic remains broad. The implemented artifact is named **BA-HAM**: Budget-Aware Hierarchical Agent Memory. BA-HAM is the proposed architecture evaluated inside the research.

## What this prototype includes

- Five memory tiers: working, episodic, semantic, plan-cache, compressed archive.
- Budget controller using quality/relevance/safety minus cost/latency/risk utility.
- Benchmark architectures: HiAgent-style hierarchical working memory, Agentic Plan Caching-style procedural memory, and BA-HAM.
- Three budget regimes: strict, balanced, generous.
- Synthetic long-horizon tasks with clean/noisy/stale/poisoned stress conditions.
- JSONL logs and CSV/JSON summary outputs.
- Fully local deterministic simulation; no API keys required.

## Quick start

```bash
cd /Users/macintosh/development/budget-aware-memory-architectures-prototype
PYTHONPATH=src python3 -m baham.cli run --out outputs/demo
PYTHONPATH=src python3 -m baham.cli run --ablations --out outputs/demo_ablations
PYTHONPATH=src python3 -m baham.cli inspect outputs/demo/summary.csv
PYTHONPATH=src python3 -m unittest discover -s tests
```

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

Seeded thesis-analysis runs now available:

```bash
PYTHONPATH=src python3 -m baham.cli run --seeds 2 --out outputs/publication_long_seeded
PYTHONPATH=src python3 -m baham.cli run --ablations --seeds 2 --out outputs/publication_ablations_seeded
```

These runs produce `methods_manifest.json`, `statistical_summary.csv`, `paired_effects.csv`, `pareto_frontier.csv`, and `publication_analysis.json`.

Current benchmark focus: HiAgent primary and Agentic Plan Caching secondary. Hybrid retrieval and auxiliary MAGMA-style publication runs:

```bash
PYTHONPATH=src python3 -m baham.cli run --seeds 2 --out outputs/publication_hybrid_long_seeded
PYTHONPATH=src python3 -m baham.cli run --ablations --seeds 2 --out outputs/publication_hybrid_ablations_seeded
```

These thesis benchmark runs include only `hiagent`, `agentic_plan_caching`, and `baham`. The `hiagent` baseline is the primary deterministic proxy for hierarchical working-memory management in long-horizon agent tasks. The `agentic_plan_caching` baseline is the secondary deterministic proxy for test-time procedural memory that reuses successful plans.
