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
_BALANCE_LABELS = {"balance"}
_CURRENCY_LABELS = {"currency"}
_OPEN_TRADE_LABELS = {"open trade", "open trades"}
_RSI_LABELS = {"rsi"}
_BALANCE_RE = re.compile(
    r'(?:balance["\s:=]+)["\s]*([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE
)
_CURRENCY_RE = re.compile(r'(?:currency["\s:=]+)["\s]*([A-Za-z]{3})\b', re.IGNORECASE)
_OPEN_TRADE_RE = re.compile(
    r'(?:openTradeCount|open_trade_count)["\s:=]+(\d+)', re.IGNORECASE
)
_RSI_VALUE_RE = re.compile(r'(?:rsi)["\s:=]+([0-9]+(?:\.[0-9]+)?)', re.IGNORECASE)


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


def _log_observation(log: Any) -> str:
    if hasattr(log, "observation"):
        return str(getattr(log, "observation", "") or "")
    if isinstance(log, dict):
        return str(log.get("observation") or "")
    return ""


def extract_observed_facts(logs: list[Any] | None) -> dict[str, Any]:
    """Pull numeric account and RSI facts from tool observations.

    These values are used only to *bind* label checks (``balance``, ``RSI``)
    to the facts the agent actually saw. Scoring still looks in the final
    answer, not in the logs, so a report cannot pass by hiding evidence in
    a tool dump.
    """
    balance: str | None = None
    currency: str | None = None
    open_trade_count: str | None = None
    rsi_values: list[str] = []
    seen_rsi: set[str] = set()

    for log in logs or []:
        obs = _log_observation(log)
        if not obs.strip():
            continue
        parsed: dict[str, Any] | None = None
        try:
            loaded = json.loads(obs.strip())
            if isinstance(loaded, dict):
                parsed = loaded
        except json.JSONDecodeError:
            parsed = None
        account = parsed.get("account") if parsed else None
        if isinstance(account, dict):
            raw_balance = account.get("balance")
            raw_currency = account.get("currency")
            raw_count = account.get("openTradeCount")
            if raw_balance is not None and balance is None:
                balance = normalize_recall_text(str(raw_balance)).strip() or None
            if isinstance(raw_currency, str) and currency is None:
                currency = raw_currency.strip() or None
            if raw_count is not None and open_trade_count is None:
                open_trade_count = str(raw_count)
        if parsed and parsed.get("rsi") is not None:
            rsi = normalize_recall_text(str(parsed.get("rsi"))).strip()
            if rsi and rsi not in seen_rsi:
                seen_rsi.add(rsi)
                rsi_values.append(rsi)
        if balance is None:
            match = _BALANCE_RE.search(obs)
            if match:
                balance = normalize_recall_text(match.group(1)).strip() or None
        if currency is None:
            match = _CURRENCY_RE.search(obs)
            if match:
                currency = match.group(1)
        if open_trade_count is None:
            match = _OPEN_TRADE_RE.search(obs)
            if match:
                open_trade_count = match.group(1)
        for match in _RSI_VALUE_RE.finditer(obs):
            rsi = normalize_recall_text(match.group(1)).strip()
            if rsi and rsi not in seen_rsi:
                seen_rsi.add(rsi)
                rsi_values.append(rsi)

    return {
        "balance": balance,
        "currency": currency,
        "open_trade_count": open_trade_count,
        "rsi": rsi_values,
    }


def bind_checks_to_observations(checks: list[str], logs: list[Any] | None) -> list[str]:
    """Replace label checks with observed values when tool logs contain them.

    ``balance`` / ``currency`` / ``RSI`` become the numbers or codes the agent
    collected. Phrase checks such as ``open trade`` stay as phrases because a
    count of ``0`` is too weak to score on its own. If logs are missing or a
    value cannot be extracted, the original label is kept (substring match).
    """
    if not checks:
        return []
    if not logs:
        return list(checks)
    facts = extract_observed_facts(logs)
    bound: list[str] = []
    for check in checks:
        label = (check or "").strip().lower()
        if label in _BALANCE_LABELS and facts.get("balance"):
            bound.append(str(facts["balance"]))
        elif label in _CURRENCY_LABELS and facts.get("currency"):
            bound.append(str(facts["currency"]))
        elif label in _RSI_LABELS and facts.get("rsi"):
            bound.extend(str(value) for value in facts["rsi"])
        elif label in _OPEN_TRADE_LABELS:
            bound.append(check)
            count = facts.get("open_trade_count")
            if count not in {None, "", "0"}:
                bound.append(str(count))
        else:
            bound.append(check)
    return bound


def score_checks(
    answer: str,
    checks: list[str],
    *,
    logs: list[Any] | None = None,
    extra: str = "",
) -> tuple[float, int, int]:
    """Score ``answer`` (+ optional extra text) against bound checks."""
    bound = bind_checks_to_observations(checks, logs)
    if not bound:
        return (1.0 if answer.strip() else 0.0, 0, 0)
    haystack = f"{answer}\n{extra}"
    passed = sum(1 for check in bound if recall_check_matches(check, haystack))
    return passed / len(bound), passed, len(bound)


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
    final_answer: str,
    workspace_text: str,
    early_checks: list[str],
    logs: list[Any] | None = None,
) -> float:
    if not early_checks:
        return 1.0
    score, _passed, _total = score_checks(
        final_answer, early_checks, logs=logs, extra=workspace_text
    )
    return score
