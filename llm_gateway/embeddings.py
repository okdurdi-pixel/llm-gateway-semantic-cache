"""Local, dependency-free text embeddings for the semantic cache.

A hashing bag-of-words embedding: tokens (and bigrams) are hashed into a
fixed-dimension vector with TF weighting, then L2-normalised. This is NOT a
learned embedding model -- it captures lexical overlap, which is enough to
demonstrate semantic-cache mechanics (threshold, TTL, eviction) with zero
installs and no API keys. In production you would swap ``embed`` for a real
embedding model (e.g. OpenAI / sentence-transformers) and store vectors in
pgvector or Qdrant; the cache interface would not change.
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an the is are was were be been to of in on for and or with at by from "
    "what how why when where who which can could do does did i you it this that".split()
)


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens with stopwords removed."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS]


def embed(text: str, dim: int = 256) -> list[float]:
    """Return an L2-normalised hashing embedding of ``text``.

    Unigrams get weight 1, adjacent bigrams weight 0.5 (phrase signal).
    Signed hashing (sign from a hash bit) reduces collision bias.
    """
    tokens = tokenize(text)
    features: Counter[str] = Counter(tokens)
    for a, b in zip(tokens, tokens[1:]):
        features[f"{a} {b}"] += 0  # ensure key exists; weighted below
    vec = [0.0] * dim
    for feat, count in features.items():
        weight = 0.5 if " " in feat else 1.0
        if " " in feat:
            count = sum(1 for a, b in zip(tokens, tokens[1:]) if f"{a} {b}" == feat)
        digest = hashlib.sha256(feat.encode()).digest()
        idx = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vec[idx] += sign * weight * (1.0 + math.log(count)) if count else 0.0
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Cosine similarity; inputs from :func:`embed` are already normalised."""
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)
