"""Semantic cache: return a previous answer when a new prompt is similar
enough to a cached one, instead of paying for another model call.

Design notes
------------
* Similarity threshold is the safety knob: too low serves wrong answers,
  too high never hits. Default 0.92 is deliberately conservative.
* Entries are scoped by (model_tier, system_prompt_hash) so a cheap-model
  answer is never served for a premium request, and different system
  prompts never share entries.
* TTL + LRU capacity bound staleness and memory. Thread-safe.
"""
from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from .embeddings import cosine_similarity, embed


@dataclass
class CacheEntry:
    prompt: str
    response: str
    model: str
    embedding: list[float]
    scope: str
    created_at: float
    hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class CacheStats:
    lookups: int = 0
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    expirations: int = 0

    @property
    def hit_rate(self) -> float:
        return self.hits / self.lookups if self.lookups else 0.0


def make_scope(model_tier: str, system_prompt: str = "") -> str:
    digest = hashlib.sha256(system_prompt.encode()).hexdigest()[:12]
    return f"{model_tier}:{digest}"


@dataclass
class SemanticCache:
    threshold: float = 0.92
    max_entries: int = 512
    ttl_seconds: float = 3600.0
    _entries: "OrderedDict[str, CacheEntry]" = field(default_factory=OrderedDict)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    stats: CacheStats = field(default_factory=CacheStats)
    _clock: object = time.monotonic  # injectable for tests

    def _now(self) -> float:
        return self._clock()  # type: ignore[operator]

    def lookup(self, prompt: str, scope: str) -> tuple[CacheEntry, float] | None:
        """Best in-scope entry at/above threshold, else ``None``."""
        query_vec = embed(prompt)
        now = self._now()
        with self._lock:
            self.stats.lookups += 1
            best: CacheEntry | None = None
            best_key: str | None = None
            best_sim = -1.0
            expired: list[str] = []
            for key, entry in self._entries.items():
                if now - entry.created_at > self.ttl_seconds:
                    expired.append(key)
                    continue
                if entry.scope != scope:
                    continue
                sim = cosine_similarity(query_vec, entry.embedding)
                if sim > best_sim:
                    best, best_key, best_sim = entry, key, sim
            for key in expired:
                del self._entries[key]
                self.stats.expirations += 1
            if best is not None and best_sim >= self.threshold:
                best.hits += 1
                self._entries.move_to_end(best_key)  # LRU touch
                self.stats.hits += 1
                return best, best_sim
            self.stats.misses += 1
            return None

    def store(self, prompt: str, response: str, model: str, scope: str,
              prompt_tokens: int = 0, completion_tokens: int = 0) -> None:
        key = hashlib.sha256(f"{scope}\x00{prompt}".encode()).hexdigest()
        entry = CacheEntry(prompt=prompt, response=response, model=model,
                           embedding=embed(prompt), scope=scope,
                           created_at=self._now(),
                           prompt_tokens=prompt_tokens,
                           completion_tokens=completion_tokens)
        with self._lock:
            self._entries[key] = entry
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:
                self._entries.popitem(last=False)
                self.stats.evictions += 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
