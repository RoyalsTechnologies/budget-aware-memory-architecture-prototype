from __future__ import annotations

import http.client
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any

from .config import agent_model, llm_credentials, llm_provider_name

# Locally served models (e.g. Ollama) are far slower than cloud APIs and have no
# per-token cost, so long-horizon steps with a growing context can take minutes
# per call. Default the socket timeout generously and let LLM_TIMEOUT override it.
DEFAULT_LLM_TIMEOUT = 600
DEFAULT_TEMPERATURE = 0.0
# Free hosted endpoints have multi-minute 5xx outages; a short retry budget
# throws away a 40-step episode, so back off for about twelve minutes in total.
MAX_ATTEMPTS = 12
MAX_BACKOFF_S = 120.0
# Mid-response drops from a hosted endpoint. ConnectionRefusedError is left out
# on purpose: a refused connection means the server is down, so fail fast.
_TRANSIENT_NETWORK_ERRORS = (
    ConnectionResetError,
    ConnectionAbortedError,
    BrokenPipeError,
    http.client.HTTPException,
)


def _resolve_timeout(timeout: int | None) -> int:
    if timeout is not None:
        return timeout
    try:
        return int(os.getenv("LLM_TIMEOUT", str(DEFAULT_LLM_TIMEOUT)))
    except ValueError:
        return DEFAULT_LLM_TIMEOUT


def extract_completion_content(data: Any, *, model: str | None = None) -> str:
    """Parse an OpenAI-compatible chat completion payload into message text."""
    resolved_model = model or agent_model()
    if not isinstance(data, dict):
        raise RuntimeError(
            f"Model API returned unexpected response type: {type(data).__name__}"
        )
    if error := data.get("error"):
        if isinstance(error, dict):
            message = str(error.get("message") or error)
            code = error.get("code")
            suffix = f" ({code})" if code is not None else ""
            raise RuntimeError(f"Model API error{suffix}: {message}")
        raise RuntimeError(f"Model API error: {error}")

    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        snippet = json.dumps(data, ensure_ascii=False)[:800]
        raise RuntimeError(
            "Model API returned no completion choices "
            f"(model={resolved_model}). The provider may be rate-limited or "
            f"temporarily unavailable. Response: {snippet}"
        )

    message = choices[0].get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        content = "\n".join(part for part in parts if part)

    if content is None or (isinstance(content, str) and not content.strip()):
        reasoning = message.get("reasoning")
        if isinstance(reasoning, str) and reasoning.strip():
            content = reasoning
        else:
            finish_reason = choices[0].get("finish_reason")
            raise RuntimeError(
                "Model API returned an empty message body "
                f"(finish_reason={finish_reason!r}, model={resolved_model})."
            )
    return str(content).strip()


def request_options() -> dict[str, Any]:
    """Experiment-wide request options, identical for every call and architecture.

    ``AGENT_MAX_TOKENS`` caps each completion (guards against runaway
    generation). ``OPENROUTER_PROVIDER`` pins OpenRouter to one hosting
    provider with fallbacks disabled, so every call is served by the same
    deployment (quantisation can differ between providers). Both are off
    unless set.
    """
    import os

    options: dict[str, Any] = {}
    max_tokens = os.getenv("AGENT_MAX_TOKENS", "").strip()
    if max_tokens.isdigit() and int(max_tokens) > 0:
        options["max_tokens"] = int(max_tokens)
    provider = os.getenv("OPENROUTER_PROVIDER", "").strip()
    if provider and llm_provider_name() == "openrouter":
        options["provider"] = {"order": [provider], "allow_fallbacks": False}
    return options


def call_chat(
    messages: list[dict[str, str]],
    model: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    timeout: int | None = None,
) -> dict[str, Any]:
    """Call an OpenAI-compatible chat completions API."""
    timeout = _resolve_timeout(timeout)
    api_key, base_url = llm_credentials()
    resolved_model = model or agent_model()
    payload: dict[str, Any] = {
        "model": resolved_model,
        "temperature": temperature,
        "messages": messages,
    }
    payload.update(request_options())
    body = json.dumps(payload).encode("utf-8")
    started = time.perf_counter()
    data = None
    for attempt in range(MAX_ATTEMPTS):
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
            if (
                isinstance(data, dict)
                and not data.get("choices")
                and attempt < MAX_ATTEMPTS - 1
            ):
                time.sleep(min(2.0 * (2**attempt), MAX_BACKOFF_S))
                continue
            break
        # HTTPError is a URLError subclass — handle it before the generic case.
        except urllib.error.HTTPError as e:
            err = e.read().decode("utf-8", errors="replace")
            if e.code == 429 and attempt < MAX_ATTEMPTS - 1:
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
            if e.code == 404:
                raise RuntimeError(
                    f"Model API HTTP 404 ({base_url}, model '{resolved_model}'): "
                    f"{err[:800] or 'Not Found'}. For Ollama, confirm the model is "
                    f"pulled (`ollama pull {resolved_model}`) and OLLAMA_BASE_URL "
                    "points at the OpenAI-compatible /v1 endpoint."
                ) from e
            # Transient upstream errors (502/503/504, and 500 from busy free
            # endpoints) are retried with exponential backoff. Without this a
            # single 503 aborts the whole task -- the 0-step failures seen on the
            # free endpoint under a rapid 18-task suite.
            if e.code in (500, 502, 503, 504) and attempt < MAX_ATTEMPTS - 1:
                retry_after = e.headers.get("retry-after")
                try:
                    wait = float(retry_after) if retry_after else 2.0 * (2**attempt)
                except (TypeError, ValueError):
                    wait = 2.0 * (2**attempt)
                time.sleep(min(wait, MAX_BACKOFF_S))
                continue
            raise RuntimeError(f"Model API HTTP {e.code}: {err[:1000]}") from e
        except _TRANSIENT_NETWORK_ERRORS as e:
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(min(2.0 * (2**attempt), MAX_BACKOFF_S))
                continue
            raise RuntimeError(
                f"Model API connection dropped ({base_url}): {e!r}"
            ) from e
        except TimeoutError as e:
            raise RuntimeError(
                f"Model API timed out after {timeout}s ({base_url}, model "
                f"'{resolved_model}'). Local models can be slow on long coding "
                "prompts; raise LLM_TIMEOUT or use a smaller/faster model."
            ) from e
        except urllib.error.URLError as e:
            if (
                isinstance(e.reason, _TRANSIENT_NETWORK_ERRORS)
                and attempt < MAX_ATTEMPTS - 1
            ):
                time.sleep(min(2.0 * (2**attempt), MAX_BACKOFF_S))
                continue
            reason = str(getattr(e, "reason", e))
            if "timed out" in reason.lower() or isinstance(e.reason, TimeoutError):
                raise RuntimeError(
                    f"Model API timed out after {timeout}s ({base_url}, model "
                    f"'{resolved_model}'). Local models are slow on long prompts; "
                    "raise LLM_TIMEOUT (seconds) or use a smaller/faster model."
                ) from e
            raise RuntimeError(
                f"Model API connection failed ({base_url}): {reason}. "
                "Check that Ollama is running and OLLAMA_BASE_URL is reachable "
                "(from Docker use http://host.docker.internal:11434/v1)."
            ) from e
    if data is None:
        raise RuntimeError("Model API call failed without a response")
    latency_ms = (time.perf_counter() - started) * 1000
    content = extract_completion_content(data, model=resolved_model)
    usage = data.get("usage", {})
    _raise_if_ollama_truncated(usage, base_url, resolved_model)
    return {"content": content, "usage": usage, "latency_ms": latency_ms, "raw": data}


# Ollama silently drops the front of any prompt longer than the model's context
# window (4096 tokens by default) and reports the clipped size as prompt_tokens,
# so the agent would run on a prompt missing its system instructions.
TRUNCATION_MARGIN = 16
_ollama_ctx_cache: dict[tuple[str, str], int | None] = {}


def _ollama_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def _ollama_context_length(base_url: str, model: str) -> int | None:
    root = base_url.rstrip("/").removesuffix("/v1")
    key = (root, model)
    if key not in _ollama_ctx_cache:
        ctx = None
        try:
            with urllib.request.urlopen(f"{root}/api/ps", timeout=5) as resp:
                loaded = json.loads(resp.read().decode("utf-8")).get("models", [])
            wanted = _ollama_tag(model)
            for entry in loaded:
                names = {_ollama_tag(str(entry.get(k, ""))) for k in ("name", "model")}
                if wanted in names:
                    ctx = int(entry["context_length"])
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            ctx = None
        _ollama_ctx_cache[key] = ctx
    return _ollama_ctx_cache[key]


def _raise_if_ollama_truncated(usage: Any, base_url: str, model: str) -> None:
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    if not prompt_tokens or llm_provider_name() != "ollama":
        return
    ctx = _ollama_context_length(base_url, model)
    if ctx and int(prompt_tokens) >= ctx - TRUNCATION_MARGIN:
        raise RuntimeError(
            f"Ollama truncated the prompt to its {ctx}-token context window "
            f"(model '{model}', prompt_tokens={prompt_tokens}); the step would run "
            "on a clipped prompt. Restart Ollama with a larger window, e.g. "
            "OLLAMA_CONTEXT_LENGTH=16384, and rerun."
        )


def parse_json_action(text: str) -> dict[str, Any]:
    """Extract a JSON object from model output (raw JSON or fenced block)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        action_obj = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{[\s\S]*\}", text)
        if match:
            try:
                action_obj = json.loads(match.group(0))
            except json.JSONDecodeError:
                action_obj = _parse_relaxed_action(text)
        else:
            action_obj = _parse_relaxed_action(text)
    return normalize_json_action(action_obj)


def _parse_relaxed_action(text: str) -> dict[str, Any]:
    """Best-effort parser for partially valid Ollama tool-call JSON."""
    tool_match = re.search(
        r'"(?:tool_name|action|tool)"\s*:\s*(?:"([^"]+)"|(\{[\s\S]*?\}))',
        text,
    )
    if not tool_match:
        raise json.JSONDecodeError("No action object found", text, 0)
    if tool_match.group(1):
        action_name = tool_match.group(1)
        args: dict[str, Any] = {}
    else:
        nested = json.loads(tool_match.group(2))
        action_name = str(
            nested.get("tool_name") or nested.get("tool") or nested.get("name") or ""
        ).strip()
        args = nested.get("args") if isinstance(nested.get("args"), dict) else {}
    args_match = re.search(r'"args"\s*:\s*(\{[\s\S]*?\})', text)
    if args_match:
        try:
            args = json.loads(args_match.group(1))
        except json.JSONDecodeError:
            pass
    final_match = re.search(r'"final_answer"\s*:\s*"([^"]*)"', text)
    thought_match = re.search(r'"thought"\s*:\s*"([^"]*)"', text)
    payload: dict[str, Any] = {
        "thought": thought_match.group(1) if thought_match else "",
        "action": action_name,
        "args": args,
    }
    if final_match:
        payload["final_answer"] = final_match.group(1)
    subgoal_match = re.search(r'"subgoal"\s*:\s*"([^"]*)"', text)
    if subgoal_match:
        # HiAgent's B.2 protocol: a lost subgoal field would turn a new
        # subgoal into a continuation.
        payload["subgoal"] = subgoal_match.group(1)
    return payload


def normalize_json_action(action_obj: dict[str, Any]) -> dict[str, Any]:
    """Accept common OpenAI/Ollama variants (tool_name, nested action objects)."""
    normalized = dict(action_obj)
    action = normalized.get("action")
    if isinstance(action, dict):
        tool = action.get("tool_name") or action.get("tool") or action.get("name")
        if tool:
            normalized["action"] = str(tool).strip()
            if not normalized.get("args") and isinstance(action.get("args"), dict):
                normalized["args"] = action["args"]
    elif not str(action or "").strip():
        tool = normalized.get("tool_name") or normalized.get("tool")
        if tool:
            normalized["action"] = str(tool).strip()
    if str(normalized.get("action", "")).strip().lower() in {
        "done",
        "complete",
        "finalize",
        "finalise",
        "end",
    }:
        normalized["action"] = "finish"
    return normalized
