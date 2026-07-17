# Docker Usage

The dashboard can run entirely in Docker. The image builds the Ant Design frontend and serves it from the FastAPI backend.

## Build and run

```bash
cd /Users/macintosh/development/budget-aware-memory-architectures-prototype
docker compose up --build
```

Open:

```text
http://127.0.0.1:8044
```

## Agent API keys

Copy `.env.example` to `.env` and set at least one of `GROQ_API_KEY`, `OPENAI_API_KEY`, `OPENROUTER_API_KEY`, or `OLLAMA_API_KEY`. For local Ollama from inside Docker on macOS, use `OLLAMA_BASE_URL=http://host.docker.internal:11434/v1`. Docker Compose loads that file into the backend via `env_file: .env` on the `baham-dashboard` service.

## Refresh experiment results

The compose file mounts the local `outputs/` directory into the container:

```yaml
volumes:
  - ./outputs:/app/outputs
```

So you can generate fresh results locally and refresh the browser without rebuilding:

```bash
PYTHONPATH=src python3 -m baham.cli run --out outputs/correctness_long
PYTHONPATH=src python3 -m baham.cli run --ablations --out outputs/correctness_ablations
```

## API endpoints

Inside the container, FastAPI serves:

- `GET /api/health`
- `GET /api/runs`
- `GET /api/results/{run}`
- `GET /api/logs/{run}?task_id=...&budget_regime=...&architecture=...`

## Stop

```bash
docker compose down
```
