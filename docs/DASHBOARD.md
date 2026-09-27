# BA-HAM Professional Results Dashboard

This project includes a FastAPI + Ant Design dashboard for presenting experiment results professionally.

## Backend API

The FastAPI app is located at:

```text
src/baham/web/app.py
```

It exposes:

- `GET /api/health`
- `GET /api/runs`
- `GET /api/results/{run}`
- `GET /api/logs/{run}?task_id=...&budget_regime=...&architecture=...`

## Frontend

The Ant Design React app is located at:

```text
frontend/
```

It displays:

- experiment summary cards;
- quality-cost architecture comparison across BA-HAM, Budgeted Retrieval, HiAgent, and APC;
- long-horizon delayed-recall chart;
- architecture summary table with **Tokens / step**, **Tokens @ H** (prefix through the shortest completed run), and **extra-step tokens**;
- per-step token chart with a dashed shared-horizon line;
- run-level results table.

The Forex Agent includes a multi-pair workflow. Use the dashboard example
**Analyze multiple pairs & trade each** to analyze `EUR_USD`, `GBP_USD`, and
`USD_JPY` with RSI(14), then place one capped market order per pair. Orders are
dry-run unless **Allow Live Orders** is enabled; `Max Units Per Order` applies to
each pair independently.

Use **Analyze all MT5 currency pairs** to ask the agent to resolve
`instruments="all"` from the live MT5 currency catalog and compute RSI(14) from
real MT5 candles. The example passes `place_orders=false`, so it performs
analysis only with no live or dry-run order calls. The tool returns compact
valid JSON for large catalogs such as the current 126-pair MT5 set.

## Development mode

Terminal 1:

```bash
cd /Users/macintosh/development/budget-aware-memory-architectures-prototype
pip install -e .
PYTHONPATH=src uvicorn baham.web.app:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
cd /Users/macintosh/development/budget-aware-memory-architectures-prototype/frontend
npm install
npm run dev
```

Open:

```text
http://127.0.0.1:5173
```

## Production-style local build

```bash
cd /Users/macintosh/development/budget-aware-memory-architectures-prototype/frontend
npm install
npm run build
cd ..
PYTHONPATH=src uvicorn baham.web.app:app --host 127.0.0.1 --port 8000
```

Then open:

```text
http://127.0.0.1:8000
```

## Required experiment outputs

Run at least one experiment first:

```bash
cd /Users/macintosh/development/budget-aware-memory-architectures-prototype
PYTHONPATH=src python3 -m baham.cli coding-eval --out outputs/coding_eval
```

`coding-eval` is a dashboard/driver path. The reported RQ4 evidence is the live forex tool loop, not a coding table. The default coding evaluation includes `fixed_rag` (reported as **Budgeted Retrieval**), `hiagent`, `agentic_plan_caching`, and `baham`.
