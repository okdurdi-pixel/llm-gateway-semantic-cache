# Switchboard

An LLM gateway that routes each prompt to the cheapest model that is good enough, serves near-duplicates from a semantic cache, fails over behind circuit breakers, and accounts for every token.

[![CI](https://github.com/okdurdi-pixel/llm-gateway-semantic-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/okdurdi-pixel/llm-gateway-semantic-cache/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/tests-35%20passing-informational.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-informational.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-informational.svg)](pyproject.toml)

**Interactive demo:** open [`web/index.html`](web/index.html) in a browser (or `make web`). It reimplements the routing, cache-threshold, pricing, and circuit-breaker logic in the browser: run a prompt twice to see a semantic-cache hit, inject an outage to watch retry and fallback, invalidate cache entries, and inspect the cost ledger.

The Python core is standard-library only and runs with no API keys: a deterministic, clearly labelled mock provider stands in for real models. Set `OPENAI_API_KEY` (optionally `OPENAI_BASE_URL`, `MODEL`) to use any OpenAI-compatible endpoint through the optional adapter.

## Why this exists

Calling one model for every prompt overpays twice: easy prompts go to an expensive model, and rephrased repeats of the same question are paid for again. A gateway fixes both, but introduces its own failure modes — a cache that serves a cheap model's answer to a premium request, a router that sends hard prompts to weak models, a failing provider that every request retries. Switchboard is those mechanisms implemented plainly, with the safety knobs explicit and tested: cache scoping, quality floors, circuit breakers, and cost accounting where cache savings are a measured ledger figure, not a claim.

## Features

| Capability | Implementation |
| --- | --- |
| Semantic cache | Hashing bag-of-words embeddings + cosine similarity, threshold 0.92, TTL, LRU capacity, scoped by model tier and system-prompt hash |
| Cache invalidation | By scope, model, or prompt substring — library call and `POST /cache/invalidate` |
| Routing | `cheapest` / `fastest` / `best` / `balanced` over a model catalogue, quality floor inferred from prompt complexity |
| Fallback | Ordered chain from the router; per-model retries with exponential backoff; non-retryable errors abort |
| Circuit breaker | Per model; opens after consecutive failures, single half-open probe, fast rejection while open |
| Accounting | Per-tenant and per-model token/cost totals; cache hits recorded as avoided cost |
| Durable ledger | Optional SQLite usage ledger (micro-USD integers), time-range/per-day queries, CSV export |
| Observability | Prometheus text exposition; JSON-lines request log with prompt fingerprints, never prompt text |
| HTTP API | Optional FastAPI adapter; contract checked in at [`docs/openapi.json`](docs/openapi.json) |

## Architecture

```mermaid
flowchart LR
    Client --> Gateway
    Gateway --> Router["Router<br/>quality floor, then strategy"]
    Router --> Cache{"Semantic cache<br/>similarity ≥ 0.92?"}
    Cache -->|hit| Client
    Cache -->|miss| Chain["Fallback chain"]
    Chain --> CB1["Circuit breaker"] --> M1["mock-mini"]
    Chain --> CB2["Circuit breaker"] --> M2["mock-standard"]
    Chain --> CB3["Circuit breaker"] --> M3["mock-premium / OpenAI-compatible"]
    Gateway --> Ledger[("SQLite usage ledger")]
    Gateway --> Metrics["Prometheus /metrics"]
    Gateway --> Log["JSON request log"]
```

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant S as Semantic cache
    participant P as Provider chain
    C->>G: complete(prompt, tenant, strategy)
    G->>G: route → ranked chain, scope = tier + system hash
    G->>S: lookup(prompt, scope)
    alt hit (similarity ≥ 0.92)
        S-->>G: cached answer
        G-->>C: cached=true, cost=0, avoided_cost recorded
    else miss
        G->>P: try models with retries, breakers guarding each
        P-->>G: answer + token usage
        G->>S: store(prompt, answer, scope)
        G-->>C: model, attempts, cost
    end
```

Component detail, failure modes, and the scaling path: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Decisions: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## Quickstart

```bash
git clone https://github.com/okdurdi-pixel/llm-gateway-semantic-cache
cd llm-gateway-semantic-cache
python3 demo.py                              # no installs, no API keys
python3 -m unittest discover -s tests -v     # 35 tests
make web                                     # demo UI on :8080
```

Optional HTTP API:

```bash
pip install -r requirements.txt
uvicorn llm_gateway.api:app --port 8000
curl -s localhost:8000/complete -H 'content-type: application/json' \
  -d '{"prompt": "Explain rate limiting", "strategy": "cheapest"}'
curl -s localhost:8000/metrics
curl -s localhost:8000/usage?tenant=acme
curl -s localhost:8000/cache/invalidate -H 'content-type: application/json' \
  -d '{"prompt_contains": "rate limiting"}'
```

As a library, with the durable ledger and structured logging switched on:

```python
from llm_gateway import LLMGateway, SqliteLedger, get_logger

gateway = LLMGateway(ledger=SqliteLedger("usage.db"), logger=get_logger())
resp = gateway.complete("What is a token bucket rate limiter?",
                        tenant="acme", strategy="cheapest", min_quality=0.5)
print(resp.model, resp.cached, resp.cost_usd, resp.attempts)
print(gateway.ledger.totals(tenant="acme"))   # survives restarts
gateway.invalidate_cache(prompt_contains="token bucket")
```

## Example run

Actual output from `python3 demo.py` (mock provider, abridged):

```text
No API key -> mock provider (labelled [mock:...] answers)

1) Simple prompt, cheapest strategy:
  model=mock-mini cached=False similarity=None attempts=['mock-mini']
  tokens prompt=9 completion=24 cost=$0.000016 avoided=$0.000000
  route: strategy=cheapest, quality floor=0.50, 3 candidate(s)

2) Near-duplicate prompt (semantic cache should hit):
  model=mock-mini cached=True similarity=1.0 attempts=[]
  tokens prompt=9 completion=24 cost=$0.000000 avoided=$0.000016

3) Complex prompt, balanced strategy (quality floor rises):
  model=mock-standard cached=False similarity=None attempts=['mock-standard']
  route: strategy=balanced, quality floor=0.75, 2 candidate(s)

4) Cheapest model failing -> retry then fallback:
  model=mock-standard cached=False attempts=['mock-mini', 'mock-mini', 'mock-mini', 'mock-standard']
```

The same run's `/metrics` exposition includes `llm_gateway_cache_hit_rate 0.25` and `llm_gateway_circuit_open{model="mock-mini"} 1`.

## API reference

Library: `LLMGateway.complete(prompt, *, tenant, strategy, system, min_quality, use_cache)` returns `GatewayResponse(text, model, cached, similarity, prompt_tokens, completion_tokens, cost_usd, avoided_cost_usd, latency_ms, attempts, route_reason)`. Raises `GatewayError` when every model in the chain fails or is circuit-open, `ValueError` on an empty prompt or unknown strategy.

| Method | Purpose |
| --- | --- |
| `gateway.invalidate_cache(scope=None, model=None, prompt_contains=None)` | Drop matching cached answers; returns count removed |
| `gateway.metrics_text()` | Prometheus exposition (requests, hits/misses, tokens, cost, circuit state) |
| `SqliteLedger.totals(tenant, model, since, until)` | Aggregated requests/hits/tokens/cost/avoided cost |
| `SqliteLedger.by_tenant()` / `daily_cost()` / `export_csv()` | Billing-shaped queries over the durable ledger |

HTTP (optional adapter): `POST /complete`, `POST /cache/invalidate`, `GET /usage?tenant=`, `GET /metrics`, `GET /health`. Full contract: [`docs/openapi.json`](docs/openapi.json).

## Design decisions and trade-offs

| Decision | Why | Cost |
| --- | --- | --- |
| Cache threshold 0.92, scoped by tier + system hash | A wrong cached answer is worse than a paid call; scoping stops quality downgrade and cross-persona leaks | Lower hit rate; threshold needs retuning per embedding model |
| Quality floor before strategy ranking | Cheapest-first alone routes hard prompts to weak models | Quality scores are operator constants, not measured evals |
| Fallback chain = ranked list | Failover follows the same policy as routing, no hard-coded backup | Chain length is bounded by catalogue size |
| Lexical (hashing) embeddings, labelled | Zero installs, deterministic tests, cache mechanics fully exercisable | Captures token overlap, not meaning; disjoint-vocabulary paraphrases miss |
| Durable ledger, volatile cache | Money records survive deploys; a cold cache costs a few calls | Hit rate dips after restart; replicas each hold their own cache |
| No prompt text in logs/metrics | Prompts contain user data; log pipelines have wider access | Debugging needs the client to supply the prompt (fingerprint correlates) |

Full ADRs: [`docs/DECISIONS.md`](docs/DECISIONS.md).

## How this maps to production

Honest swaps — none of these are in the code; each replaces a named seam:

- Real embedding model (OpenAI / sentence-transformers) with vectors in pgvector or Qdrant and an ANN index instead of the linear scan.
- Redis for a shared cache and breaker state across gateway replicas; Postgres for the accounting ledger (same schema).
- Streaming responses (SSE) with cache-on-complete; request hedging for tail latency.
- Per-tenant budgets and hard spend caps enforced before dispatch, once the ledger is shared.
- Quality scores from an eval harness per task type, shadow routing on live traffic.
- Same shape as LiteLLM / Portkey-style gateways; no LangChain or vector-database code is used here.

## Performance

Local, synthetic, mock provider, shared-CPU VM, Python 3.12 — reproduce with `python3 scripts/benchmark.py`; detail in [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

| Measurement | Result |
| --- | --- |
| Cache lookup, 10 / 100 / 512 / 2,000 entries | 0.67 / 4.6 / 33.8 / 72.3 ms |
| Gateway cache hit, end-to-end | 0.15 ms/req |
| Gateway cache miss (cache filling to cap) | 7.4 ms/req |
| SQLite ledger append (WAL, commit per row) | 0.19 ms/row |

The linear similarity scan is the bottleneck and the numbers say so: at the default 512-entry capacity a lookup costs ~34 ms before any model call. That is the measured argument for an ANN index in production, not a hidden weakness.

## Security considerations

- API keys come from the environment only (`OPENAI_API_KEY`); nothing secret is logged or returned.
- Request logs carry a prompt fingerprint (SHA-256 prefix), tenant, model, and cost — never prompt or response text. Metric labels exclude tenant to bound cardinality.
- Cache scoping by system-prompt hash prevents answers leaking across personas/policies; invalidation removes a bad entry immediately instead of waiting for TTL.
- The HTTP adapter has no auth of its own: put it behind your existing gateway/auth layer, and treat `/cache/invalidate` and `/usage` as operator endpoints.
- Mock answers are labelled `[mock:...]` so demo output can never be mistaken for a real model response.

## Roadmap

- Per-tenant budget enforcement (soft warn / hard cap) on top of the ledger.
- Streaming (SSE) with cache-on-complete.
- Pluggable embedding backend interface with a sentence-transformers example.
- Cache stampede protection (request coalescing on identical misses).
- Eval-driven quality scores feeding the router.

## Interview talking points

**Why a semantic cache instead of an exact-match cache?**
Users rephrase the same question constantly; exact match misses all of it. Semantic matching trades a similarity threshold (and false-hit risk) for a much higher hit rate. Threshold, scoping, TTL, and invalidation are how you control that risk.

**How do you stop the cache serving a cheap answer to a premium request?**
Scope keys include the routed model tier and a hash of the system prompt, so entries only match requests that would have routed the same way with the same instructions. Routing therefore happens before lookup.

**Retry or fall back — which first?**
Retry the same model briefly for transient errors with exponential backoff, then fall back to the next model in the ranked chain. The circuit breaker sits above both: once a model fails consistently, stop spending latency on it and probe periodically.

**How is routing quality estimated?**
Here, a heuristic floor from prompt complexity plus operator-assigned model quality. In production that becomes measured: eval scores per task category from sampled live traffic, heuristic only as cold start.

**Where does this break at scale?**
The linear similarity scan is O(entries) per lookup — measured, not theorised — and in-memory state does not survive replicas. The interfaces (`embed`, `lookup`, `store`, ledger) are the seams where pgvector/Qdrant, Redis, and Postgres slot in.

**Why persist the ledger but not the cache?**
Billing records must survive deploys; a cold cache costs a few model calls. Persisting the cache would add staleness and invalidation problems for little gain (ADR-4).

## Repository layout

```text
llm_gateway/   embeddings, cache, router, circuit, accounting, ledger,
               observability, metrics, gateway, api (optional FastAPI)
tests/         35 unittest tests (cache, routing, breaker, accounting,
               ledger, invalidation, structured logging, OpenAPI)
docs/          ARCHITECTURE.md, DECISIONS.md, BENCHMARKS.md, openapi.json
scripts/       benchmark.py (local, synthetic)
web/           self-contained interactive demo (no build step)
demo.py        CLI walkthrough: routing, cache hit, fallback, metrics
```

## License

MIT — see [LICENSE](LICENSE). Built by [Om Durdi](https://github.com/okdurdi-pixel).
