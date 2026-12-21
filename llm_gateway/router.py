"""Multi-model routing: pick a model by cost / latency / quality policy,
and produce an ordered fallback chain for retries.

A request states a minimum quality (explicit, or inferred from prompt
complexity); among models meeting it, the strategy optimises one axis:
``cheapest``, ``fastest``, or ``best`` (quality-first). ``balanced``
minimises a normalised weighted score. The fallback chain is the ranked
list, so failover naturally goes to the next-best model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .models import ModelConfig

STRATEGIES = ("cheapest", "fastest", "best", "balanced")

_COMPLEX_HINTS = re.compile(
    r"\b(prove|design|architect|debug|optimise|optimize|analyse|analyze|"
    r"step by step|trade-?off|refactor|algorithm|explain why)\b", re.I)


def infer_min_quality(prompt: str) -> float:
    """Heuristic complexity signal -> quality floor (0..1)."""
    score = 0.55
    if len(prompt) > 600:
        score += 0.15
    elif len(prompt) > 200:
        score += 0.07
    if _COMPLEX_HINTS.search(prompt):
        score += 0.2
    if prompt.count("?") >= 3:
        score += 0.05
    return min(score, 0.95)


@dataclass
class RouteDecision:
    chain: list[ModelConfig]      # primary first, then fallbacks
    strategy: str
    min_quality: float
    reason: str

    @property
    def primary(self) -> ModelConfig:
        return self.chain[0]


class Router:
    def __init__(self, models: tuple[ModelConfig, ...]):
        if not models:
            raise ValueError("at least one model required")
        self.models = list(models)

    def _rank(self, candidates: list[ModelConfig], strategy: str) -> list[ModelConfig]:
        if strategy == "cheapest":
            key = lambda m: (m.input_price_per_1k + m.output_price_per_1k, -m.quality)
        elif strategy == "fastest":
            key = lambda m: (m.typical_latency_ms, -m.quality)
        elif strategy == "best":
            key = lambda m: (-m.quality, m.input_price_per_1k)
        elif strategy == "balanced":
            max_cost = max(m.input_price_per_1k + m.output_price_per_1k for m in candidates) or 1
            max_lat = max(m.typical_latency_ms for m in candidates) or 1
            key = lambda m: (0.4 * (m.input_price_per_1k + m.output_price_per_1k) / max_cost
                             + 0.3 * m.typical_latency_ms / max_lat
                             + 0.3 * (1 - m.quality))
        else:
            raise ValueError(f"unknown strategy {strategy!r}; choose from {STRATEGIES}")
        return sorted(candidates, key=key)

    def route(self, prompt: str, strategy: str = "balanced",
              min_quality: float | None = None,
              max_cost_per_1k: float | None = None) -> RouteDecision:
        floor = infer_min_quality(prompt) if min_quality is None else min_quality
        candidates = [m for m in self.models if m.quality >= floor]
        if max_cost_per_1k is not None:
            affordable = [m for m in candidates
                          if m.input_price_per_1k + m.output_price_per_1k <= max_cost_per_1k]
            if affordable:
                candidates = affordable
        if not candidates:
            # Never fail routing: fall back to the best available model.
            candidates = [max(self.models, key=lambda m: m.quality)]
            reason = f"no model meets quality>={floor:.2f}; using best available"
        else:
            reason = (f"strategy={strategy}, quality floor={floor:.2f}, "
                      f"{len(candidates)} candidate(s)")
        return RouteDecision(chain=self._rank(candidates, strategy),
                             strategy=strategy, min_quality=floor, reason=reason)
