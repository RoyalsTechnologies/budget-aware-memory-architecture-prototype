from __future__ import annotations

import os
import re
from functools import lru_cache
from typing import Any

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

TOKEN_COST_RULE = (
    "provider usage.total_tokens if present, else local tokenizer "
    "(punctuation-aware approximation by default; tiktoken cl100k_base only "
    "when BAHAM_TOKENIZER=tiktoken)"
)

TOKENIZER_ENV = "BAHAM_TOKENIZER"
APPROX_TOKENIZER = "approx:word_punct"
TIKTOKEN_TOKENIZER = "tiktoken:cl100k_base"


def _tokenizer_choice() -> str:
    """Which local tokenizer to use: ``approx`` (default) or ``tiktoken``.

    The choice is explicit, never inferred from what happens to be installed.
    Every committed results table was produced with the approximation, and the
    same experiment gives different token counts under tiktoken (the RQ2
    knockout reads 21.8 vs 61.0 mean tokens), so auto-detecting the package made
    reported numbers depend on the environment they were regenerated in.
    """
    raw = os.getenv(TOKENIZER_ENV, "approx").strip().lower() or "approx"
    if raw in {"approx", APPROX_TOKENIZER}:
        return "approx"
    if raw in {"tiktoken", TIKTOKEN_TOKENIZER}:
        return "tiktoken"
    raise ValueError(f"{TOKENIZER_ENV} must be 'approx' or 'tiktoken', got {raw!r}")


@lru_cache(maxsize=1)
def _tiktoken_encoding():
    """Load cl100k_base, failing loudly instead of silently falling back."""
    try:
        import tiktoken  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            f"{TOKENIZER_ENV}=tiktoken was requested but tiktoken is not installed"
        ) from exc
    return tiktoken.get_encoding("cl100k_base")


def _encoding():
    """Return the tiktoken encoding when explicitly selected, else ``None``."""
    return _tiktoken_encoding() if _tokenizer_choice() == "tiktoken" else None


def tokenizer_id() -> str:
    """Stable identifier for the local tokenizer in use."""
    return TIKTOKEN_TOKENIZER if _tokenizer_choice() == "tiktoken" else APPROX_TOKENIZER


def resolve_step_tokens(text: str, usage: dict[str, Any] | None) -> tuple[int, str]:
    """Return (token count, source) for one model step.

    Prefer the provider's ``usage.total_tokens`` when the API reports it so the
    cost column matches billed context. Otherwise fall back to the local
    tokenizer. Callers must record the source on the run manifest.
    """
    if usage:
        total = usage.get("total_tokens")
        if total:
            try:
                return max(0, int(total)), "provider_usage"
            except (TypeError, ValueError):
                pass
    return count_tokens(text), tokenizer_id()


def count_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _encoding()
    if enc is not None:
        return max(1, len(enc.encode(text)))
    return max(1, len(_WORD_RE.findall(text)))


def mean_tokens_per_step(token_cost: int | float, steps: int) -> float:
    """Average billed tokens per model step.

    Separates *how expensive each call was* from *how many calls* the agent
    made. Total token cost alone confounds those two levers.
    """
    return round(float(token_cost) / max(1, int(steps or 0)), 2)


def shared_horizon_steps(step_counts: list[int] | tuple[int, ...]) -> int:
    """Shortest completed step count in a matched comparison.

    Token curves and prefix sums align to this horizon so a longer run is not
    compared against a shorter one on an unequal x-axis.
    """
    positive = [int(s) for s in step_counts if int(s or 0) > 0]
    return min(positive) if positive else 0


def coerce_step_token_costs(value: Any) -> list[int] | None:
    """Accept a list, or a CSV-serialized list string, of per-step costs."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text in {"None", "null"}:
            return None
        try:
            import ast

            value = ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(value, (list, tuple)):
        return None
    costs: list[int] = []
    for item in value:
        try:
            costs.append(max(0, int(item or 0)))
        except (TypeError, ValueError):
            costs.append(0)
    return costs or None


def tokens_at_horizon(step_token_costs: list[int] | None, horizon: int) -> int | None:
    """Prefix sum of per-step tokens through ``horizon`` (1-based length)."""
    costs = coerce_step_token_costs(step_token_costs)
    if not costs or horizon <= 0:
        return None
    return int(sum(costs[:horizon]))


def decompose_run_tokens(
    *,
    token_cost: int | float,
    steps: int,
    step_token_costs: list[int] | None = None,
    shared_horizon: int | None = None,
) -> dict[str, Any]:
    """Split total tokens into per-step cost, shared-horizon prefix, and tail.

    ``tokens_at_shared_horizon`` and ``tail_tokens`` are ``None`` when no
    per-step trace exists. ``mean_tokens_per_step`` is always defined.
    """
    step_count = int(steps or 0)
    horizon = int(shared_horizon) if shared_horizon is not None else step_count
    at_h = tokens_at_horizon(step_token_costs, horizon)
    extra = max(0, step_count - max(0, horizon))
    tail = None
    if at_h is not None:
        tail = max(0, int(token_cost or 0) - at_h)
    return {
        "mean_tokens_per_step": mean_tokens_per_step(token_cost, step_count),
        "shared_horizon_steps": max(0, horizon),
        "tokens_at_shared_horizon": at_h,
        "tail_tokens": tail,
        "extra_steps": extra,
    }


def _record_get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


def comparison_group_key(row: Any) -> tuple[str, str, str]:
    """Match architectures on the same task / seed / budget cell."""
    seed = _record_get(row, "seed")
    return (
        str(_record_get(row, "task_id") or ""),
        "" if seed is None else str(seed),
        str(_record_get(row, "budget_regime") or ""),
    )


def annotate_token_step_split(rows: list[Any]) -> list[Any]:
    """Fill the step/token split on eval rows or dashboard dicts.

    Shared horizon is the shortest completed step count inside each
    ``(task_id, seed, budget_regime)`` cell. A singleton group uses its own
    step count, so the prefix equals total cost and extra steps are zero.
    """
    if not rows:
        return rows

    from dataclasses import is_dataclass, replace

    groups: dict[tuple[str, str, str], list[int]] = {}
    keys: list[tuple[str, str, str]] = []
    for row in rows:
        key = comparison_group_key(row)
        keys.append(key)
        horizon = int(
            _record_get(row, "horizon_steps") or _record_get(row, "steps") or 0
        )
        groups.setdefault(key, []).append(horizon)
    horizons = {key: shared_horizon_steps(counts) for key, counts in groups.items()}

    annotated: list[Any] = []
    for row, key in zip(rows, keys, strict=True):
        token_cost = _record_get(row, "token_cost") or 0
        steps = int(_record_get(row, "horizon_steps") or _record_get(row, "steps") or 0)
        split = decompose_run_tokens(
            token_cost=token_cost,
            steps=steps,
            step_token_costs=coerce_step_token_costs(
                _record_get(row, "step_token_costs")
            ),
            shared_horizon=horizons[key],
        )
        if isinstance(row, dict):
            row.update(split)
            annotated.append(row)
        elif is_dataclass(row) and not isinstance(row, type):
            annotated.append(replace(row, **split))
        else:
            annotated.append(row)
    return annotated
