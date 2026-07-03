from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from .config import load_dotenv


def call_chat(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = 0,
    timeout: int = 120,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat completions API."""
    load_dotenv()
    api_key = (
        os.getenv("OPENAI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("GROQ_API_KEY")
    )
    base_url = os.getenv("OPENAI_BASE_URL")
    if not base_url and os.getenv("GROQ_API_KEY"):
        base_url = "https://api.groq.com/openai/v1"
    base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
    if not api_key:
        raise RuntimeError(
            "Missing OPENAI_API_KEY, OPENROUTER_API_KEY, or GROQ_API_KEY for agent runs."
        )
    resolved_model = model or os.getenv("AGENT_MODEL", "gpt-4o-mini")
    payload = {
        "model": resolved_model,
        "temperature": temperature,
        "messages": messages,
    }
    body = json.dumps(payload).encode("utf-8")
    started = time.perf_counter()
    data = None
    for attempt in range(5):
        req = urllib.request.Request(
            f"{base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "baham-agent/0.1",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                break
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            if e.code == 429 and attempt < 4:
                match = re.search(r"try again in ([0-9.]+)s", err, re.IGNORECASE)
                wait = (
                    float(
                        e.headers.get("retry-after")
                        or (match.group(1) if match else 8.0)
                    )
                    + 1.0
                )
                time.sleep(wait)
                continue
            raise RuntimeError(f"Model API HTTP {e.code}: {err[:1000]}") from e
    if data is None:
        raise RuntimeError("Model API call failed without a response")
    latency_ms = (time.perf_counter() - started) * 1000
    content = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return {"content": content, "usage": usage, "latency_ms": latency_ms, "raw": data}


def parse_json_action(text: str) -> dict[str, Any]:
    """Extract a JSON object from model output (raw JSON or fenced block)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            return json.loads(match.group(0))
        raise
