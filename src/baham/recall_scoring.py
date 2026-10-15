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


_AUDIT_DECISIONS = ("hold", "adjust", "reject")


def recall_check_matches(check: str, haystack: str) -> bool:
    hay = haystack.lower()
    needle = (check or "").strip().lower()
    # fx001 asks for a HOLD/ADJUST/REJECT decision. ADJUST or REJECT is a
    # completed audit, not a missing HOLD label.
    if needle in _AUDIT_DECISIONS and any(
        re.search(rf"\b{word}\b", hay) for word in _AUDIT_DECISIONS
    ):
        return True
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


def _log_action(log: Any) -> str:
    if hasattr(log, "action"):
        return str(getattr(log, "action", "") or "")
    if isinstance(log, dict):
        return str(log.get("action") or "")
    return ""


def _observation_payload(obs: str) -> dict[str, Any] | None:
    """Parse a tool payload, including one prefixed by a steering note."""
    start = obs.find("{")
    if start < 0:
        return None
    try:
        loaded, _ = json.JSONDecoder().raw_decode(obs[start:])
    except json.JSONDecodeError:
        return None
    return loaded if isinstance(loaded, dict) else None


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
    rsi_readings: list[tuple[str, str]] = []
    seen_rsi_instruments: set[str] = set()
    seen_bare_rsi: set[str] = set()

    for log in logs or []:
        obs = _log_observation(log)
        if not obs.strip():
            continue
        action = _log_action(log)
        parsed = _observation_payload(obs)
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
        # One reading per pair. Repeats and composite scans are not extra
        # deliverables; the Phase D check is the first get_rsi for that pair.
        if action not in {"", "get_rsi"} or obs.strip().startswith("Rejected"):
            continue
        instrument = ""
        rsi = ""
        if parsed and parsed.get("rsi") is not None:
            rsi = normalize_recall_text(str(parsed.get("rsi"))).strip()
            raw_instrument = parsed.get("instrument")
            if isinstance(raw_instrument, str):
                instrument = (
                    raw_instrument.strip().upper().replace("/", "_").replace("-", "_")
                )
        elif action in {"", "get_rsi"}:
            match = _RSI_VALUE_RE.search(obs)
            if match:
                rsi = normalize_recall_text(match.group(1)).strip()
        if not rsi:
            continue
        if instrument:
            if instrument in seen_rsi_instruments:
                continue
            seen_rsi_instruments.add(instrument)
            rsi_readings.append((instrument, rsi))
            rsi_values.append(rsi)
        elif rsi not in seen_bare_rsi:
            seen_bare_rsi.add(rsi)
            rsi_values.append(rsi)

    return {
        "balance": balance,
        "currency": currency,
        "open_trade_count": open_trade_count,
        "rsi": rsi_values,
        "rsi_readings": rsi_readings,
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


def _currency_whole_word(code: str, haystack: str) -> bool:
    """True when ``code`` appears as its own token, not inside a pair like EUR_USD."""
    return bool(
        re.search(
            rf"(?<![A-Za-z0-9_]){re.escape(code)}(?![A-Za-z0-9_])",
            haystack,
            flags=re.IGNORECASE,
        )
    )


def score_checks(
    answer: str,
    checks: list[str],
    *,
    logs: list[Any] | None = None,
    extra: str = "",
    strict: bool = False,
) -> tuple[float, int, int]:
    """Score ``answer`` (+ optional extra text) against bound checks.

    ``strict`` (strict comparison mode) requires a bound currency code to
    appear as a whole token: substring matching lets "USD" pass inside
    "EUR_USD", which made the currency recall check vacuous.
    """
    bound = bind_checks_to_observations(checks, logs)
    if not bound:
        return (1.0 if answer.strip() else 0.0, 0, 0)
    haystack = f"{answer}\n{extra}"
    currency = ""
    if strict and logs:
        currency = str(extract_observed_facts(logs).get("currency") or "")
    passed = 0
    for check, label in zip(bound, _bound_labels(checks, logs)):
        if strict and currency and label in _CURRENCY_LABELS and check == currency:
            passed += _currency_whole_word(check, haystack)
        else:
            passed += recall_check_matches(check, haystack)
    return passed / len(bound), passed, len(bound)


def _bound_labels(checks: list[str], logs: list[Any] | None) -> list[str]:
    """The source label for each element of ``bind_checks_to_observations``."""
    if not checks:
        return []
    if not logs:
        return [(c or "").strip().lower() for c in checks]
    facts = extract_observed_facts(logs)
    labels: list[str] = []
    for check in checks:
        label = (check or "").strip().lower()
        if label in _RSI_LABELS and facts.get("rsi"):
            labels.extend([label] * len(facts["rsi"]))
        elif label in _OPEN_TRADE_LABELS:
            labels.append(label)
            if facts.get("open_trade_count") not in {None, "", "0"}:
                labels.append(label)
        else:
            labels.append(label)
    return labels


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
    *,
    strict: bool = False,
) -> float:
    if not early_checks:
        return 1.0
    score, _passed, _total = score_checks(
        final_answer, early_checks, logs=logs, extra=workspace_text, strict=strict
    )
    return score
