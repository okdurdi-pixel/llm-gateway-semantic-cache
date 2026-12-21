# Switchboard

An LLM gateway with semantic caching, cost/latency/quality routing, fallback with circuit breakers, and per-tenant cost accounting.

[![CI](https://github.com/okdurdi-pixel/llm-gateway-semantic-cache/actions/workflows/ci.yml/badge.svg)](https://github.com/okdurdi-pixel/llm-gateway-semantic-cache/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-informational.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-informational.svg)](pyproject.toml)

**Interactive demo:** open [`web/index.html`](web/index.html) in a browser (or serve it with `make web`). It runs the same routing, cache-threshold and pricing logic in the browser: run a prompt twice to see a semantic-cache hit, or enable the simulated outage to watch retry and fallback.

The Python core is standard-library only and runs with no API keys: a deterministic, clearly labelled mock provider stands in for real models. Set `OPENAI_API_KEY` (optionally `OPENAI_BASE_URL`, `MODEL`) to use any OpenAI-compatible endpoint through the optional adapter.

## What it does

| Capability | Implementation |
| --- | --- |
| Semantic cache | Hashing bag-of-words embeddings + cosine similarity, threshold 0.92, TTL, LRU capacity, scoped by model tier and system-prompt hash |
| Routing | `cheapest` / `fastest` / `best` / `balanced` strategies over a model catalogue, with a quality floor inferred from prompt complexity |
| Fallback | Ordered model chain from the router; per-model retries with exponential backoff |
| Circuit breaker | Per model; opens after consecutive failures, single half-open probe, fast rejection while open |
| Accounting | Per-tenant and per-model token/cost ledger; cache hits recorded as avoided cost |
| Metrics | Prometheus text exposition (`/metrics` via the optional FastAPI adapter) |
| HTTP API | Optional FastAPI adapter; the core has no web-framework dependency |

## Architecture

```mermaid
flowchart LR
    Client --> Gateway
    Gateway --> Cache{"Semantic cache<br/>similarity ≥ 0.92?"}
    Cache -->|hit| Client
    Cache -->|miss| Router["Router<br/>cost / latency / quality"]
    Router --> Chain["Fallback chain"]
    Chain --> CB1["Circuit breaker"] --> M1["mock-mini"]
    Chain --> CB2["Circuit breaker"] --> M2["mock-standard"]
    Chain --> CB3["Circuit breaker"] --> M3["mock-premium / OpenAI-compatible"]
    Gateway --> Ledger["Token + cost accounting"]
    Gateway --> Metrics["Prometheus /metrics"]
```

## Quickstart

```bash
git clone https://github.com/okdurdi-pixel/llm-gateway-semantic-cache
cd llm-gateway-semantic-cache
python3 demo.py                              # no installs, no API keys
python3 -m unittest discover -s tests -v     # 25 tests
make web                                     # demo UI on :8080
```

Optional HTTP API:

```bash
pip install -r requirements.txt
uvicorn llm_gateway.api:app --port 8000
curl -s localhost:8000/complete -H 'content-type: application/json' \
  -d '{"prompt": "Explain rate limiting", "strategy": "cheapest"}'
curl -s localhost:8000/metrics
```

Use it as a library:

```python
from llm_gateway import LLMGateway

gateway = LLMGateway()  # mock provider; pass OpenAIProvider() for a real model
resp = gateway.complete("What is a token bucket rate limiter?",
                        tenant="acme", strategy="cheapest", min_quality=0.5)
print(resp.model, resp.cached, resp.cost_usd)
```

## Example run

Actual output from `python3 demo.py` (abridged):

```text
No API key -> mock provider (labelled [mock:...] answers)

1) Simple prompt, cheapest strategy:
  model=mock-mini cached=False similarity=None attempts=['mock-mini']
  tokens prompt=9 completion=24 cost=$0.000016 avoided=$0.000000

2) Near-duplicate prompt (semantic cache should hit):
  model=mock-mini cached=True similarity=1.0 attempts=[]
  tokens prompt=9 completion=24 cost=$0.000000 avoided=$0.000016

3) Complex prompt, balanced strategy (quality floor rises):
  model=mock-standard cached=False similarity=None attempts=['mock-standard']
  route: strategy=balanced, quality floor=0.75, 2 candidate(s)

4) Cheapest model failing -> retry then fallback:
  model=mock-standard cached=False attempts=['mock-mini', 'mock-mini', 'mock-mini', 'mock-standard']
```

And the `/metrics` exposition from the same run includes
`llm_gateway_cache_hit_rate 0.25` and `llm_gateway_circuit_open{model="mock-mini"} 1`.

## Design decisions

- **Conservative cache threshold (0.92).** A wrong cached answer is worse than a paid model call, so the default favours misses over false hits. The threshold is one constructor argument; the right value depends on the embedding model and the cost of a wrong answer.
- **Cache scoping by tier + system prompt.** A cheap model's answer is never served for a premium request, and different system prompts never share entries. Without scoping, the cache silently downgrades quality.
- **Quality floor before optimisation.** Routing first filters to models meeting a minimum quality (explicit, or inferred from prompt length/complexity hints), then optimises cost, latency, or a weighted blend. Cheapest-first without a floor routes hard prompts to weak models.
- **Fallback chain = ranked list.** The router returns the full ranked candidate list, so failover goes to the next-best model under the same policy rather than a hard-coded backup.
- **Avoided cost is measured, not asserted.** Cache hits are ledgered at the price the call would have cost, so cache savings are an accounting figure with a definition.
- **Embeddings are lexical, and labelled as such.** The local hashing embedding captures token overlap, not meaning. It exists so the cache mechanics run anywhere with zero installs; it is not presented as a learned embedding model.

Trade-offs: in-memory cache and ledger (single process, lost on restart); token counts from the mock provider use a ~4 chars/token estimate; routing quality scores are operator-assigned constants, not measured evals.

## What production would add

- Real embedding model (OpenAI / sentence-transformers) with vectors in pgvector or Qdrant and an ANN index instead of a linear scan.
- Redis for a shared cache and rate limits across gateway replicas; Postgres for the accounting ledger.
- Streaming responses (SSE) with cache-on-complete; request hedging for tail latency.
- Per-tenant budgets and hard spend caps enforced before dispatch; prompt/response logging with PII redaction.
- Quality scores from an eval harness (per task type) instead of static constants; shadow routing to compare models on live traffic.
- This maps onto the same shape as LiteLLM / Portkey-style gateways; no LangChain or vector-database code is used here.

## Interview talking points

**Why a semantic cache instead of an exact-match cache?**
Users rephrase the same question constantly; exact match misses all of it. Semantic matching trades a similarity threshold (and the risk of a false hit) for a much higher hit rate. The threshold, scoping and TTL are how you control that risk.

**How do you stop the cache serving a cheap answer to a premium request?**
Scope keys include the routed model tier and a hash of the system prompt, so entries only match requests that would have been routed the same way with the same instructions.

**Retry or fall back — which first?**
Retry the same model briefly for transient errors (429/503) with exponential backoff, then fall back to the next model in the ranked chain. The circuit breaker sits above both: once a model is failing consistently, stop spending latency on it and probe periodically for recovery.

**How is routing quality estimated?**
Here, a heuristic floor from prompt complexity plus operator-assigned model quality. In production that becomes measured: eval scores per task category, updated from sampled live traffic, with the heuristic only as a cold start.

**Where does this break at scale?**
The linear similarity scan is O(entries) per lookup, and in-memory state doesn't survive replicas. Both are deliberate simplifications: the interfaces (embed, lookup, store) are the seams where pgvector/Qdrant and Redis slot in.

## Repository layout

```text
llm_gateway/   embeddings, cache, router, circuit, accounting, metrics, gateway, api
tests/         25 unittest tests (cache, routing, breaker, accounting, gateway)
web/           self-contained interactive demo (no build step)
demo.py        CLI walkthrough: routing, cache hit, fallback, metrics
```

## License

MIT — see [LICENSE](LICENSE). Built by [Om Durdi](https://github.com/okdurdi-pixel).
