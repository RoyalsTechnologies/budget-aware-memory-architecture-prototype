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
- quality-cost architecture comparison;
- long-horizon delayed-recall chart;
- architecture summary table;
- run-level results table.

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
PYTHONPATH=src python3 -m baham.cli run --out outputs/correctness_long
PYTHONPATH=src python3 -m baham.cli run --ablations --out outputs/correctness_ablations
```
