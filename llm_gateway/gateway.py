"""The gateway: semantic cache -> routing -> retry/fallback behind
per-model circuit breakers -> accounting + metrics.

Retry policy: each model in the routed chain gets up to
``retries_per_model`` attempts with exponential backoff (injectable
sleeper for tests); non-retryable errors abort immediately; an open
circuit skips straight to the next model. Only successful, non-cached
responses are stored in the semantic cache.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from .accounting import Accountant
from .cache import SemanticCache, make_scope
from .circuit import CircuitBreaker
from .ledger import SqliteLedger
from .metrics import Metrics
from .observability import log_request
from .models import DEFAULT_MODELS, MockProvider, ModelConfig, ProviderError
from .router import Router


class GatewayError(RuntimeError):
    """All models in the chain failed / were circuit-open."""


@dataclass
class GatewayResponse:
    text: str
    model: str
    cached: bool
    similarity: float | None      # set on cache hits
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float               # 0 on cache hit
    avoided_cost_usd: float       # >0 on cache hit
    latency_ms: float
    attempts: list[str] = field(default_factory=list)  # models tried, in order
    route_reason: str = ""


class LLMGateway:
    def __init__(self, provider=None, models: tuple[ModelConfig, ...] = DEFAULT_MODELS,
                 cache: SemanticCache | None = None,
                 retries_per_model: int = 2, backoff_base_s: float = 0.05,
                 sleeper=time.sleep, circuit_threshold: int = 3,
                 circuit_recovery_s: float = 30.0,
                 ledger: SqliteLedger | None = None,
                 logger: logging.Logger | None = None):
        self.models = {m.name: m for m in models}
        self.provider = provider or MockProvider(models)
        self.router = Router(models)
        self.cache = cache or SemanticCache()
        self.accountant = Accountant()
        self.ledger = ledger          # optional durable usage ledger
        self.logger = logger          # optional structured request log
        self.metrics = Metrics()
        self.retries_per_model = retries_per_model
        self.backoff_base_s = backoff_base_s
        self._sleep = sleeper
        self.breakers = {m.name: CircuitBreaker(circuit_threshold, circuit_recovery_s)
                         for m in models}

    def complete(self, prompt: str, *, tenant: str = "default",
                 strategy: str = "balanced", system: str = "",
                 min_quality: float | None = None,
                 use_cache: bool = True) -> GatewayResponse:
        if not prompt.strip():
            raise ValueError("prompt must not be empty")
        decision = self.router.route(prompt, strategy=strategy,
                                     min_quality=min_quality)
        scope = make_scope(decision.primary.tier, system)

        if use_cache:
            hit = self.cache.lookup(prompt, scope)
            if hit is not None:
                entry, similarity = hit
                model_cfg = self.models[entry.model]
                rec = self.accountant.record(
                    tenant, model_cfg, entry.prompt_tokens,
                    entry.completion_tokens, cached=True)
                self.metrics.inc("llm_gateway_cache_hits_total",
                                 {"model": entry.model},
                                 help_text="Semantic cache hits")
                self.metrics.inc("llm_gateway_requests_total",
                                 {"model": entry.model, "outcome": "cache_hit"})
                from .accounting import compute_cost
                avoided = compute_cost(model_cfg, entry.prompt_tokens,
                                       entry.completion_tokens)
                self._record_side_effects(
                    tenant=tenant, model=entry.model, prompt=prompt,
                    strategy=strategy, cached=True, cost_usd=0.0,
                    avoided_cost_usd=avoided,
                    prompt_tokens=entry.prompt_tokens,
                    completion_tokens=entry.completion_tokens,
                    latency_ms=0.0, attempts=0, outcome="cache_hit")
                return GatewayResponse(
                    text=entry.response, model=entry.model, cached=True,
                    similarity=round(similarity, 4),
                    prompt_tokens=entry.prompt_tokens,
                    completion_tokens=entry.completion_tokens, cost_usd=0.0,
                    avoided_cost_usd=avoided,
                    latency_ms=0.0, attempts=[], route_reason=decision.reason)
            self.metrics.inc("llm_gateway_cache_misses_total",
                             help_text="Semantic cache misses")

        attempts: list[str] = []
        last_error: Exception | None = None
        for model_cfg in decision.chain:
            breaker = self.breakers[model_cfg.name]
            for attempt in range(self.retries_per_model + 1):
                if not breaker.allow():
                    self.metrics.inc("llm_gateway_circuit_rejections_total",
                                     {"model": model_cfg.name})
                    break  # skip to next model in chain
                attempts.append(model_cfg.name)
                try:
                    resp = self.provider.complete(model_cfg.name, prompt, system)
                except ProviderError as exc:
                    breaker.record_failure()
                    last_error = exc
                    self.metrics.inc("llm_gateway_provider_errors_total",
                                     {"model": model_cfg.name})
                    if not exc.retryable:
                        raise GatewayError(str(exc)) from exc
                    if attempt < self.retries_per_model:
                        self._sleep(self.backoff_base_s * (2 ** attempt))
                    continue
                breaker.record_success()
                rec = self.accountant.record(tenant, model_cfg, resp.prompt_tokens,
                                             resp.completion_tokens)
                self.metrics.inc("llm_gateway_requests_total",
                                 {"model": model_cfg.name, "outcome": "success"})
                self.metrics.inc("llm_gateway_tokens_total",
                                 {"model": model_cfg.name, "kind": "prompt"},
                                 amount=resp.prompt_tokens)
                self.metrics.inc("llm_gateway_tokens_total",
                                 {"model": model_cfg.name, "kind": "completion"},
                                 amount=resp.completion_tokens)
                self.metrics.inc("llm_gateway_cost_usd_total",
                                 {"model": model_cfg.name}, amount=rec.cost_usd)
                if use_cache:
                    self.cache.store(prompt, resp.text, model_cfg.name, scope,
                                     resp.prompt_tokens, resp.completion_tokens)
                self._record_side_effects(
                    tenant=tenant, model=model_cfg.name, prompt=prompt,
                    strategy=strategy, cached=False, cost_usd=rec.cost_usd,
                    avoided_cost_usd=0.0, prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    latency_ms=resp.latency_ms, attempts=len(attempts))
                return GatewayResponse(
                    text=resp.text, model=model_cfg.name, cached=False,
                    similarity=None, prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    cost_usd=rec.cost_usd, avoided_cost_usd=0.0,
                    latency_ms=resp.latency_ms, attempts=attempts,
                    route_reason=decision.reason)

        self.metrics.inc("llm_gateway_requests_total",
                         {"model": decision.primary.name, "outcome": "failure"})
        raise GatewayError(
            f"all models failed (tried {attempts or 'none - circuits open'}): "
            f"{last_error}")

    # -- v1.1: durable ledger, structured log, cache invalidation -------
    def _record_side_effects(self, *, tenant, model, prompt, strategy,
                             cached, cost_usd, avoided_cost_usd,
                             prompt_tokens, completion_tokens,
                             latency_ms, attempts, outcome="success"):
        if self.ledger is not None:
            self.ledger.record(
                tenant=tenant, model=model, prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens, cost_usd=cost_usd,
                avoided_cost_usd=avoided_cost_usd, cached=cached,
                strategy=strategy)
        if self.logger is not None:
            log_request(self.logger, outcome=outcome, tenant=tenant,
                        model=model, strategy=strategy, prompt=prompt,
                        cached=cached, cost_usd=cost_usd,
                        avoided_cost_usd=avoided_cost_usd,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        latency_ms=latency_ms, attempts=attempts)

    def invalidate_cache(self, *, scope: str | None = None,
                         prompt_contains: str | None = None,
                         model: str | None = None) -> int:
        """Drop cached answers matching the filters; returns the count."""
        removed = self.cache.invalidate(scope=scope,
                                        prompt_contains=prompt_contains,
                                        model=model)
        self.metrics.inc("llm_gateway_cache_invalidations_total",
                         amount=removed,
                         help_text="Cache entries invalidated by operators")
        return removed

    def metrics_text(self) -> str:
        stats = self.cache.stats
        self.metrics.set_gauge("llm_gateway_cache_entries", len(self.cache),
                               help_text="Entries currently in semantic cache")
        self.metrics.set_gauge("llm_gateway_cache_hit_rate", round(stats.hit_rate, 4))
        for name, breaker in self.breakers.items():
            self.metrics.set_gauge(
                "llm_gateway_circuit_open",
                1 if breaker.state.value == "open" else 0, {"model": name},
                help_text="1 if the model's circuit breaker is open")
        return self.metrics.render()
