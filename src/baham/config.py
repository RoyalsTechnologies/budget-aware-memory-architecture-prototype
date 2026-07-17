from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ (without overwriting)."""
    env_path = path or PROJECT_ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("'\"")
        os.environ.setdefault(key, value)


def agent_model() -> str:
    load_dotenv()
    return os.getenv("AGENT_MODEL") or os.getenv("MODEL") or "llama3.2:1b"


def llm_credentials() -> tuple[str, str]:
    """Return (api_key, base_url) for OpenAI-compatible chat APIs."""
    load_dotenv()
    api_key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("GROQ_API_KEY")
        or os.getenv("OLLAMA_API_KEY")
    )
    base_url = os.getenv("OPENAI_BASE_URL")
    if not base_url and os.getenv("GROQ_API_KEY"):
        base_url = "https://api.groq.com/openai/v1"
    if not base_url and os.getenv("OLLAMA_API_KEY"):
        base_url = os.getenv("OLLAMA_BASE_URL") or "http://localhost:11434/v1"
    base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY, OPENROUTER_API_KEY, GROQ_API_KEY, or OLLAMA_API_KEY."
        )
    return api_key, base_url
