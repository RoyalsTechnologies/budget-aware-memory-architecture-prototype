from __future__ import annotations

import json
import re
from typing import Any

_PAIR_RE = re.compile(r"\b([A-Za-z]{3})[_/\-]?([A-Za-z]{3})\b")
_PHRASE_ALIASES = {
    "open trade": (
        "open trade",
        "open trades",
        "open_trade",
        "opentradecount",
        "open trade count",
        "open_trade_count",
    ),
}


def normalize_recall_text(text: str) -> str:
    """Normalize currency/number formatting for delayed-recall matching."""
    normalized = text.lower()
    for symbol in ("$", "€", "£", "¥"):
        normalized = normalized.replace(symbol, "")
    normalized = re.sub(r"(?<=\d)[, ](?=\d{3}(\D|$))", "", normalized)
    return normalized


def _pair_aliases(token: str) -> list[str]:
    compact = re.sub(r"[\s_/\-]", "", token.lower())
    if len(compact) == 6 and compact.isalpha():
        return [compact, f"{compact[:3]}_{compact[3:]}", f"{compact[:3]}/{compact[3:]}"]
    return []


def _check_aliases(check: str) -> list[str]:
    needle = (check or "").strip().lower()
    aliases = [needle]
    aliases.extend(_pair_aliases(needle))
    aliases.extend(_PHRASE_ALIASES.get(needle, ()))
    seen: list[str] = []
    for alias in aliases:
        if alias and alias not in seen:
            seen.append(alias)
    return seen


def recall_check_matches(check: str, haystack: str) -> bool:
    hay = haystack.lower()
    norm_haystack = normalize_recall_text(haystack)
    for alias in _check_aliases(check):
        if alias in hay:
            return True
        norm_alias = normalize_recall_text(alias)
        if norm_alias and norm_alias in norm_haystack:
            return True
        compact = re.sub(r"[\s_/\-]", "", alias)
        compact_hay = re.sub(r"[\s_/\-]", "", hay)
        if len(compact) >= 6 and compact in compact_hay:
            return True
    return False


def logs_text(logs: list[Any] | None) -> str:
    """Flatten tool logs so scoring can use collected evidence, not just finish text."""
    parts: list[str] = []
    for log in logs or []:
        if hasattr(log, "action"):
            action = str(log.action or "")
            args = getattr(log, "args", {}) or {}
            observation = str(getattr(log, "observation", "") or "")
        elif isinstance(log, dict):
            action = str(log.get("action") or "")
            args = log.get("args") or {}
            observation = str(log.get("observation") or "")
        else:
            continue
        try:
            args_text = json.dumps(args, ensure_ascii=False)
        except TypeError:
            args_text = str(args)
        parts.append(f"{action} {args_text} {observation}")
    return "\n".join(parts)


def score_haystack(answer: str, logs: list[Any] | None = None, extra: str = "") -> str:
    return f"{answer}\n{extra}\n{logs_text(logs)}"


def early_recall_score(
    final_answer: str, workspace_text: str, early_checks: list[str]
) -> float:
    if not early_checks:
        return 1.0
    haystack = f"{final_answer}\n{workspace_text}"
    passed = sum(1 for check in early_checks if recall_check_matches(check, haystack))
    return passed / len(early_checks)
