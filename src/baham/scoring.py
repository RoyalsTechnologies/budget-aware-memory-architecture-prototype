from __future__ import annotations

import re
from collections.abc import Iterable

WORD_RE = re.compile(r"[a-zA-Z0-9_]+")


def terms(text: str) -> set[str]:
    return {w.lower() for w in WORD_RE.findall(text)}


def relevance(query: str, content: str) -> float:
    q = terms(query)
    c = terms(content)
    if not q or not c:
        return 0.0
    return len(q & c) / len(q | c)


def contains_any(content: str, facts: Iterable[str]) -> bool:
    low = content.lower()
    return any(f.lower() in low for f in facts)
