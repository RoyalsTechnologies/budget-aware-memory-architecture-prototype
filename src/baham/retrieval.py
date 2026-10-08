from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from functools import lru_cache

from .scoring import relevance, terms

EMBEDDING_DIMS = 128


def _bucket(feature: str, dims: int = EMBEDDING_DIMS) -> int:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, "big") % dims


def _signed_weight(feature: str) -> float:
    digest = hashlib.blake2b(
        ("sign:" + feature).encode("utf-8"), digest_size=1
    ).digest()[0]
    return 1.0 if digest % 2 == 0 else -1.0


@lru_cache(maxsize=20000)
def _hashed_embedding_tuple(text: str, dims: int = EMBEDDING_DIMS) -> tuple[float, ...]:
    """Deterministic lightweight semantic proxy embedding.

    This is intentionally local and reproducible: it approximates embedding-style
    retrieval with hashed word, word-bigram, and character-trigram features. The
    interface is designed so a real embedding provider can later replace this
    function without changing the memory-controller code.
    """
    words = sorted(terms(text))
    features: defaultdict[str, float] = defaultdict(float)
    for word in words:
        features[f"w:{word}"] += 1
        padded = f"<{word}>"
        for i in range(max(0, len(padded) - 2)):
            features[f"c:{padded[i : i + 3]}"] += 0.35
    for left, right in zip(words, words[1:]):
        features[f"b:{left}_{right}"] += 0.65

    vec = [0.0] * dims
    for feature, value in features.items():
        vec[_bucket(feature, dims)] += value * _signed_weight(feature)
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0:
        return tuple(vec)
    return tuple(v / norm for v in vec)


def hashed_embedding(text: str, dims: int = EMBEDDING_DIMS) -> list[float]:
    return list(_hashed_embedding_tuple(text, dims))


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b:
        return 0.0
    return max(0.0, sum(x * y for x, y in zip(a, b)))


def embedding_similarity(query: str, content: str) -> float:
    return cosine_similarity(hashed_embedding(query), hashed_embedding(content))


def hybrid_relevance(query: str, content: str, lexical_weight: float = 0.58) -> float:
    lexical = relevance(query, content)
    semantic = embedding_similarity(query, content)
    return (lexical_weight * lexical) + ((1.0 - lexical_weight) * semantic)
