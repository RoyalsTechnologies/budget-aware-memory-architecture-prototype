from __future__ import annotations

import re
from functools import lru_cache

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@lru_cache(maxsize=1)
def _encoding():
    """Return an optional tiktoken encoding when available.

    The project remains dependency-light: if tiktoken is not installed, we use a
    punctuation-aware approximation that is closer to tokenizer behavior than a
    simple whitespace word count.
    """
    try:
        import tiktoken  # type: ignore

        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    enc = _encoding()
    if enc is not None:
        return max(1, len(enc.encode(text)))
    return max(1, len(_WORD_RE.findall(text)))
