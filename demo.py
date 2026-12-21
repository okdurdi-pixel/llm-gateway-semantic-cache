#!/usr/bin/env python3
"""Demo: routing, semantic-cache hit, fallback, accounting, /metrics.

Runs with no API keys (mock provider, clearly labelled). If
OPENAI_API_KEY is set, the real OpenAI-compatible adapter is used.
"""
import os

from llm_gateway import LLMGateway, MockProvider, OpenAIProvider


def show(label: str, resp) -> None:
    print(f"\n{label}")
    print(f"  model={resp.model} cached={resp.cached} "
          f"similarity={resp.similarity} attempts={resp.attempts}")
    print(f"  tokens prompt={resp.prompt_tokens} completion={resp.completion_tokens} "
          f"cost=${resp.cost_usd:.6f} avoided=${resp.avoided_cost_usd:.6f}")
    print(f"  route: {resp.route_reason}")
    print(f"  answer: {resp.text[:120]}")


def main() -> None:
    if os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY set -> using real OpenAI-compatible provider")
        gateway = LLMGateway(provider=OpenAIProvider())
        provider = None
    else:
        print("No API key -> mock provider (labelled [mock:...] answers)")
        provider = MockProvider()
        gateway = LLMGateway(provider=provider, sleeper=lambda _: None)

    show("1) Simple prompt, cheapest strategy:",
         gateway.complete("What is a token bucket rate limiter?",
                          tenant="acme", strategy="cheapest", min_quality=0.5))
    show("2) Near-duplicate prompt (semantic cache should hit):",
         gateway.complete("What is token bucket rate limiter?",
                          tenant="acme", strategy="cheapest", min_quality=0.5))
    show("3) Complex prompt, balanced strategy (quality floor rises):",
         gateway.complete("Design and analyse the trade-offs of a distributed "
                          "rate limiter; explain why sliding windows differ "
                          "from token buckets, step by step.",
                          tenant="acme", strategy="balanced"))

    if provider is not None:
        provider.fail_next("mock-mini", times=5)
        show("4) Cheapest model failing -> retry then fallback:",
             gateway.complete("Summarise idempotency keys in payments",
                              tenant="globex", strategy="cheapest", min_quality=0.5))

    print("\n--- accounting summary ---")
    import json
    print(json.dumps(gateway.accountant.summary(), indent=2))
    print("\n--- GET /metrics (Prometheus text) ---")
    print(gateway.metrics_text())


if __name__ == "__main__":
    main()
