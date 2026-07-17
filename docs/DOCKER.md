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

## Agent API keys and LLM providers

Copy `.env.example` to `.env` and enable **exactly one** LLM provider block. Docker Compose loads `.env` into the `baham-dashboard` service via `env_file: .env`.

Provider priority (if multiple keys are accidentally set):

```text
OPENAI_API_KEY > OPENROUTER_API_KEY > GROQ_API_KEY > OLLAMA_API_KEY
```

### Recommended two-tier setup

| Tier | Provider | Model | When to use |
|------|----------|-------|-------------|
| **Primary (cloud)** | OpenRouter | `nvidia/nemotron-3-ultra-550b-a55b:free` | Agents, thesis demos, long-horizon runs |
| **Local fallback** | Ollama | `llama3.2:3b-instruct-q4_K_M` | Offline dev, no rate limits |

### OpenRouter + Nemotron 3 Ultra (recommended)

Best fit for this project: **1M context**, **tool calling**, and efficient multi-step agent loops (coding + forex).

1. Create a key at [openrouter.ai](https://openrouter.ai).
2. Enable in `.env`:

```env
OPENROUTER_API_KEY=sk-or-v1-...
AGENT_MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
MODEL=nvidia/nemotron-3-ultra-550b-a55b:free
LLM_TIMEOUT=180
```

The backend auto-uses `https://openrouter.ai/api/v1` when `OPENROUTER_API_KEY` is set.

Free-tier notes:

- `:free` models cost $0 per token
- ~50 requests/day without credits; ~1,000/day after adding $10 credits
- Agent runs use 2–15 LLM calls each — plan quota accordingly

Alternative free OpenRouter models:

| Model | Best for |
|-------|----------|
| `qwen/qwen3-coder:free` | Coding-heavy tasks (1M context) |
| `tencent/hy3:free` | General agent workflows (check availability) |
| `meta-llama/llama-3.3-70b-instruct:free` | Smaller context, reliable instruct |

### Local Ollama (offline fallback)

```env
OLLAMA_API_KEY=ollama
OLLAMA_BASE_URL=http://localhost:11434/v1
AGENT_MODEL=llama3.2:3b-instruct-q4_K_M
MODEL=llama3.2:3b-instruct-q4_K_M
LLM_TIMEOUT=600
```

Pull models once:

```bash
ollama pull llama3.2:3b-instruct-q4_K_M   # fast dev default
ollama pull llama3.1:8b-instruct-q4_K_M   # better tool-call reliability
```

From inside Docker on macOS, point at the host Ollama server:

```env
OLLAMA_BASE_URL=http://host.docker.internal:11434/v1
```

Keep models warm between agent steps (set in your shell):

```bash
export OLLAMA_KEEP_ALIVE=2h
```

Comment out OpenRouter in `.env` and uncomment the Ollama block to switch to local-only mode.

### Groq (optional)

Fast, but the free tier often rate-limits multi-step coding/forex agents. The code retries 429 responses with backoff, but sustained dev work is smoother on Ollama or OpenRouter.

```env
GROQ_API_KEY=gsk_...
AGENT_MODEL=llama-3.1-8b-instant
MODEL=llama-3.1-8b-instant
```

### Model reliability vs speed

| Model | Speed | Tool-call reliability | Context |
|-------|-------|------------------------|---------|
| `nvidia/nemotron-3-ultra-550b-a55b:free` (OpenRouter) | Medium | **Excellent** | **1M** |
| `qwen/qwen3-coder:free` (OpenRouter) | Medium | Excellent (coding) | 1M |
| `llama3.2:3b-instruct-q4_K_M` (local) | Fast | OK for dev | ~128K |
| `llama3.1:8b-instruct-q4_K_M` (local) | Medium | Good | ~128K |
| `llama-3.1-8b-instant` (Groq) | Fastest | Good (when not rate-limited) | ~128K |

For forex/coding agents, **Nemotron 3 Ultra free** is the project default when using OpenRouter.

After changing `.env`, recreate the dashboard container:

```bash
docker compose up -d baham-dashboard
```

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
