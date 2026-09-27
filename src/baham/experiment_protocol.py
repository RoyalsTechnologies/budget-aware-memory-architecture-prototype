"""Shared experiment protocol card written into every eval/live manifest.

A reviewer should be able to read model, temperature, tokenizer, prompt
template, and seed list from the artifact without inspecting ``.env``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import agent_model, llm_provider_name
from .costing import TOKEN_COST_RULE, tokenizer_id
from .llm import DEFAULT_TEMPERATURE


def prompt_sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def protocol_card(
    *,
    model: str | None = None,
    temperature: float | None = None,
    tokenizer: str | None = None,
    token_cost_source: str | None = None,
    prompt_template: str | None = None,
    prompt_text: str | None = None,
    seeds: list[int] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return the fields a protocol table should cite."""
    card: dict[str, Any] = {
        "model": model or agent_model(),
        "provider": llm_provider_name(),
        "temperature": DEFAULT_TEMPERATURE if temperature is None else temperature,
        "tokenizer": tokenizer or tokenizer_id(),
        "token_cost_rule": TOKEN_COST_RULE,
        "token_cost_source": token_cost_source or tokenizer_id(),
    }
    if prompt_template:
        card["prompt_template"] = prompt_template
    if prompt_text is not None:
        card["prompt_sha256"] = prompt_sha256(prompt_text)
    if seeds is not None:
        card["seeds"] = list(seeds)
    if extra:
        card.update(extra)
    return card


def evaluation_manifest(
    *,
    kind: str,
    extra: dict[str, Any] | None = None,
    **protocol: Any,
) -> dict[str, Any]:
    card = protocol_card(**protocol)
    manifest = {**card, "kind": kind}
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
