# Switchboard architecture

## Components

| Component | File | Responsibility |
| --- | --- | --- |
| Gateway | `llm_gateway/gateway.py` | Orchestrates one request: route → cache lookup → retry/fallback → accounting, ledger, log, metrics |
| Router | `llm_gateway/router.py` | Quality floor (explicit or inferred), strategy ranking, ordered fallback chain |
| Semantic cache | `llm_gateway/cache.py` | Scoped similarity lookup, TTL, LRU, operator invalidation |
| Embeddings | `llm_gateway/embeddings.py` | Local hashing bag-of-words vectors (lexical, not learned — labelled as such) |
| Circuit breaker | `llm_gateway/circuit.py` | Per-model closed/open/half-open state machine |
| Providers | `llm_gateway/models.py` | Model catalogue, deterministic mock, optional OpenAI-compatible adapter |
| Accounting | `llm_gateway/accounting.py` | In-memory per-tenant/per-model totals, avoided-cost accounting |
| Ledger | `llm_gateway/ledger.py` | Durable SQLite usage rows (integer micro-USD), time-range and per-day queries, CSV export |
| Observability | `llm_gateway/observability.py`, `metrics.py` | JSON-lines request log (prompt fingerprint only), Prometheus text exposition |
| HTTP adapter | `llm_gateway/api.py` | Optional FastAPI surface; contract in `docs/openapi.json` |

The core has no third-party dependencies. FastAPI is imported only by
`api.py`, and only when installed.

## Request data flow

```mermaid
sequenceDiagram
    participant C as Client
    participant G as Gateway
    participant R as Router
    participant S as Semantic cache
    participant B as Circuit breaker
    participant P as Provider
    participant L as Ledger / metrics / log
    C->>G: complete(prompt, tenant, strategy)
    G->>R: route(prompt, strategy)
    R-->>G: ranked chain + quality floor
    G->>S: lookup(prompt, scope=tier+system-hash)
    alt similarity >= 0.92
        S-->>G: cached answer
        G->>L: record avoided cost
        G-->>C: response (cached=true, cost=0)
    else miss
        loop chain, with retries + backoff
            G->>B: allow()?
            B-->>G: yes / fast-reject if open
            G->>P: complete(model, prompt)
            P-->>G: text + token usage, or ProviderError
        end
        G->>S: store(prompt, answer, scope)
        G->>L: record cost
        G-->>C: response (attempts listed)
    end
```

Routing happens **before** the cache lookup because the cache scope
contains the routed model tier: a cheap model's answer must never be
served to a request that would have routed to premium.

## Failure modes

| Failure | Behaviour |
| --- | --- |
| Provider 429/503 (retryable) | Retry same model with exponential backoff (`retries_per_model`, default 2), then fall back to next model in the ranked chain |
| Provider 4xx (non-retryable) | Abort immediately with `GatewayError`; no fallback, because the request itself is the problem |
| Model failing repeatedly | Circuit opens after 3 consecutive failures; calls fast-reject to the next model for `circuit_recovery_s` (30s), then one half-open probe decides |
| All models failed / circuits open | `GatewayError` naming the attempts; failure counted in metrics |
| Wrong cached answer | TTL bounds staleness; `invalidate_cache(scope/model/prompt_contains)` or `POST /cache/invalidate` removes it immediately |
| Cache grows unbounded | LRU capacity (default 512) + TTL (default 1h); evictions/expirations counted |
| Process restart | Cache, breakers, in-memory accounting reset. The SQLite ledger (if configured) survives; that asymmetry is deliberate — see DECISIONS ADR-4 |

## Scaling path (honest swaps)

Nothing below is implemented; each is the production replacement for a
named seam, in the order it would hurt:

1. **Cache lookup is a linear scan** — measured ~34 ms at 512 entries
   locally (docs/BENCHMARKS.md). Swap `embed` for a real embedding
   model and the scan for pgvector/Qdrant ANN. The cache interface
   (`lookup`/`store`/`invalidate`) does not change.
2. **Single-process state.** Shared cache and breaker state across
   replicas → Redis. Until then, N replicas means N caches and
   per-replica breakers (usually acceptable, occasionally surprising).
3. **Ledger → Postgres.** Same schema; add tenant budget enforcement
   (hard spend caps checked before dispatch) once the ledger is shared.
4. **Streaming.** SSE responses with cache-on-complete; today responses
   are whole. Hedged requests for tail latency if p99 matters.
5. **Quality scores from evals.** Routing quality is an operator
   constant today; production feeds per-task eval scores and shadow
   routing comparisons into the same `ModelConfig.quality` field.
