"""Model catalogue and providers.

``MockProvider`` is the default: deterministic, clearly-labelled fake
answers with simulated latency/failures, so the whole gateway runs with
no API keys. ``OpenAIProvider`` is an optional adapter (stdlib urllib,
OpenAI-compatible ``/chat/completions``) enabled only when
``OPENAI_API_KEY`` is set in the environment.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool = True, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


@dataclass(frozen=True)
class ModelConfig:
    name: str
    tier: str                 # "cheap" | "balanced" | "premium"
    input_price_per_1k: float   # USD per 1k prompt tokens
    output_price_per_1k: float  # USD per 1k completion tokens
    typical_latency_ms: float
    quality: float              # 0..1, operator-assigned routing signal
    context_window: int = 128_000


@dataclass
class ProviderResponse:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


def estimate_tokens(text: str) -> int:
    """Rough ~4 chars/token heuristic (labelled as an estimate)."""
    return max(1, (len(text) + 3) // 4)


DEFAULT_MODELS: tuple[ModelConfig, ...] = (
    ModelConfig("mock-mini", "cheap", 0.00015, 0.0006, 120, 0.62),
    ModelConfig("mock-standard", "balanced", 0.001, 0.003, 450, 0.85),
    ModelConfig("mock-premium", "premium", 0.005, 0.015, 1200, 0.97),
)


class MockProvider:
    """Deterministic fake provider. ``fail_next`` injects failures for
    testing fallback/circuit-breaker behaviour."""

    def __init__(self, models: tuple[ModelConfig, ...] = DEFAULT_MODELS,
                 sleep: bool = False):
        self.models = {m.name: m for m in models}
        self.sleep = sleep
        self.calls: list[str] = []
        self._fail_next: dict[str, int] = {}

    def fail_next(self, model: str, times: int = 1) -> None:
        self._fail_next[model] = self._fail_next.get(model, 0) + times

    def complete(self, model: str, prompt: str, system: str = "") -> ProviderResponse:
        if model not in self.models:
            raise ProviderError(f"unknown model {model!r}", retryable=False)
        self.calls.append(model)
        if self._fail_next.get(model, 0) > 0:
            self._fail_next[model] -= 1
            raise ProviderError(f"{model} simulated 503", retryable=True, status=503)
        cfg = self.models[model]
        if self.sleep:
            time.sleep(min(cfg.typical_latency_ms, 50) / 1000)
        # Extractive, clearly-labelled mock answer (not a real LLM).
        text = (f"[mock:{model}] Based on your prompt, the key point is: "
                f"{prompt.strip()[:160]}")
        return ProviderResponse(
            text=text, model=model,
            prompt_tokens=estimate_tokens(system + prompt),
            completion_tokens=estimate_tokens(text),
            latency_ms=cfg.typical_latency_ms)


class OpenAIProvider:
    """Optional real provider via any OpenAI-compatible endpoint.

    Configured purely from env: OPENAI_API_KEY (required),
    OPENAI_BASE_URL (default https://api.openai.com/v1), MODEL.
    """

    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 model: str | None = None, timeout: float = 60.0):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise ProviderError("OPENAI_API_KEY not set", retryable=False)
        self.base_url = (base_url or os.environ.get(
            "OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.environ.get("MODEL", "gpt-4o-mini")
        self.timeout = timeout

    def complete(self, model: str, prompt: str, system: str = "") -> ProviderResponse:
        messages = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
        body = json.dumps({"model": self.model, "messages": messages}).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json"})
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as exc:  # pragma: no cover - network
            raise ProviderError(f"upstream HTTP {exc.code}",
                                retryable=exc.code in (408, 429) or exc.code >= 500,
                                status=exc.code) from exc
        except OSError as exc:  # pragma: no cover - network
            raise ProviderError(f"upstream unreachable: {exc}") from exc
        usage = payload.get("usage", {})
        text = payload["choices"][0]["message"]["content"]
        return ProviderResponse(
            text=text, model=payload.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens", estimate_tokens(prompt)),
            completion_tokens=usage.get("completion_tokens", estimate_tokens(text)),
            latency_ms=(time.monotonic() - start) * 1000)
