"""Token / cost accounting: a per-tenant, per-model ledger.

Cache hits are recorded as *avoided* cost (what the call would have
cost) so the savings of the semantic cache are measurable, not guessed.
"""
from __future__ import annotations

import threading
from collections import defaultdict
from dataclasses import dataclass, field

from .models import ModelConfig


@dataclass
class UsageRecord:
    tenant: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    cached: bool


@dataclass
class TenantTotals:
    requests: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    avoided_cost_usd: float = 0.0


def compute_cost(model: ModelConfig, prompt_tokens: int, completion_tokens: int) -> float:
    return (prompt_tokens / 1000 * model.input_price_per_1k
            + completion_tokens / 1000 * model.output_price_per_1k)


@dataclass
class Accountant:
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _tenants: dict[str, TenantTotals] = field(
        default_factory=lambda: defaultdict(TenantTotals))
    _by_model: dict[str, TenantTotals] = field(
        default_factory=lambda: defaultdict(TenantTotals))
    records: list[UsageRecord] = field(default_factory=list)

    def record(self, tenant: str, model: ModelConfig, prompt_tokens: int,
               completion_tokens: int, *, cached: bool = False) -> UsageRecord:
        cost = compute_cost(model, prompt_tokens, completion_tokens)
        rec = UsageRecord(tenant, model.name, prompt_tokens,
                          completion_tokens, 0.0 if cached else cost, cached)
        with self._lock:
            self.records.append(rec)
            for totals in (self._tenants[tenant], self._by_model[model.name]):
                totals.requests += 1
                totals.prompt_tokens += prompt_tokens
                totals.completion_tokens += completion_tokens
                if cached:
                    totals.cache_hits += 1
                    totals.avoided_cost_usd += cost
                else:
                    totals.cost_usd += cost
        return rec

    def tenant_totals(self, tenant: str) -> TenantTotals:
        with self._lock:
            return self._tenants.get(tenant, TenantTotals())

    def summary(self) -> dict:
        with self._lock:
            return {
                "tenants": {k: vars(v) for k, v in self._tenants.items()},
                "models": {k: vars(v) for k, v in self._by_model.items()},
                "total_cost_usd": sum(t.cost_usd for t in self._tenants.values()),
                "total_avoided_cost_usd": sum(
                    t.avoided_cost_usd for t in self._tenants.values()),
            }
