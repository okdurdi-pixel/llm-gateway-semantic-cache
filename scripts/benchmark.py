#!/usr/bin/env python3
"""Local, synthetic benchmarks for Switchboard. No network, mock provider.

Measures the parts that are actually this code (not a real model):
semantic-cache lookup cost as entries grow (linear scan), end-to-end
gateway throughput on cache hits vs misses, and ledger write cost.
Numbers are this machine, this run — see docs/BENCHMARKS.md.

    python3 scripts/benchmark.py
"""
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from llm_gateway import LLMGateway, SqliteLedger  # noqa: E402
from llm_gateway.cache import SemanticCache, make_scope  # noqa: E402

TOPICS = ["rate limiting", "vector search", "idempotency keys", "saga pattern",
          "token buckets", "circuit breakers", "outbox pattern", "jwt auth",
          "load balancing", "connection pooling"]


def bench(fn, repeats=3):
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def cache_lookup_scaling():
    print("semantic cache lookup (linear scan, 256-dim hashing embedding)")
    scope = make_scope("cheap", "")
    for size in (10, 100, 512, 2000):
        cache = SemanticCache(max_entries=size)
        for i in range(size):
            cache.store(f"Explain {TOPICS[i % len(TOPICS)]} variant {i} in detail",
                        "answer", "mock-mini", scope, 10, 20)
        lookups = {10: 200, 100: 100, 512: 30, 2000: 10}[size]
        elapsed = bench(lambda: [cache.lookup(
            f"Explain {TOPICS[i % len(TOPICS)]} variant {i} in detail", scope)
            for i in range(lookups)], repeats=2)
        print(f"  entries={size:>5}  {elapsed / lookups * 1000:7.3f} ms/lookup"
              f"  ({lookups / elapsed:,.0f} lookups/s)")


def gateway_throughput():
    print("gateway end-to-end (mock provider, in-process)")
    gateway = LLMGateway(sleeper=lambda _: None)
    prompt = "What is a token bucket rate limiter?"
    gateway.complete(prompt, tenant="bench", strategy="cheapest",
                     min_quality=0.5)
    n = 500
    hit = bench(lambda: [gateway.complete(
        prompt, tenant="bench", strategy="cheapest", min_quality=0.5)
        for _ in range(n)])
    print(f"  cache hit : {hit / n * 1000:7.3f} ms/req  ({n / hit:,.0f} req/s)")
    m = 200
    miss = bench(lambda: [gateway.complete(
        f"Unique question number {i} about {TOPICS[i % len(TOPICS)]} internals",
        tenant="bench", strategy="cheapest", min_quality=0.5)
        for i in range(m)], repeats=2)
    print(f"  cache miss: {miss / m * 1000:7.3f} ms/req  ({m / miss:,.0f} req/s)")


def ledger_writes():
    print("sqlite usage ledger (WAL, one commit per row)")
    with tempfile.TemporaryDirectory() as tmp:
        ledger = SqliteLedger(Path(tmp) / "usage.db")
        n = 500
        elapsed = bench(lambda: [ledger.record(
            tenant="bench", model="mock-mini", prompt_tokens=100,
            completion_tokens=200, cost_usd=0.000135) for _ in range(n)],
            repeats=2)
        print(f"  append    : {elapsed / n * 1000:7.3f} ms/row  ({n / elapsed:,.0f} rows/s)")
        totals = ledger.totals(tenant="bench")
        print(f"  rows={ledger.count()} total_cost=${totals.cost_usd:.4f}")
        ledger.close()


if __name__ == "__main__":
    cache_lookup_scaling()
    gateway_throughput()
    ledger_writes()
