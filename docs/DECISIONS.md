# Architecture decision records

## ADR-1: Conservative cache threshold, scoped entries

**Decision.** Default similarity threshold 0.92; entries scoped by
(model tier, system-prompt hash).
**Why.** A false cache hit serves a wrong answer silently; a miss costs
one model call. The asymmetry favours misses. Scoping prevents the
worse failure: a cheap model's answer served to a premium request, or
answers leaking across system prompts (different personas/policies).
**Trade-off.** Lower hit rate than an aggressive threshold; the right
value depends on the embedding model and the cost of a wrong answer,
so it is one constructor argument, not a constant buried in code.

## ADR-2: Quality floor before optimisation

**Decision.** Routing first filters to models meeting a quality floor
(explicit `min_quality`, or inferred from prompt complexity), then the
strategy (cheapest/fastest/best/balanced) ranks the survivors. The
ranked list *is* the fallback chain.
**Why.** Cheapest-first without a floor routes hard prompts to weak
models. A separate hard-coded backup model would ignore the policy the
request asked for; the next-best under the same policy is the correct
fallback.
**Trade-off.** Quality is an operator-assigned constant, not a measured
eval score. The seam (`ModelConfig.quality`) is where eval data lands.

## ADR-3: Lexical embeddings, labelled, behind a seam

**Decision.** Ship a hashing bag-of-words embedding (stdlib only)
instead of requiring an embedding API or a model download.
**Why.** The project must run anywhere with zero installs and no keys
so the cache mechanics (threshold, TTL, LRU, scoping, invalidation)
are testable deterministically. Presenting lexical overlap as semantic
understanding would be dishonest, so the limitation is stated in the
module docstring, README, and demo.
**Trade-off.** Near-duplicates with disjoint vocabulary miss. Swapping
`embed()` for a learned model changes nothing else.

## ADR-4: Durable ledger, volatile cache

**Decision.** Usage accounting can persist to SQLite; the cache,
breakers, and in-memory totals do not persist.
**Why.** Money records must survive deploys (billing disputes are
answered from the ledger). A cold cache after restart costs a few
model calls; persisting it would add staleness and invalidation
problems for little gain. Breakers re-learn failure state within a few
requests.
**Trade-off.** Cache hit rate dips after deploys; multi-replica
deployments still need Redis/Postgres (ARCHITECTURE.md scaling path).

## ADR-5: No prompt content in logs or metrics

**Decision.** Structured logs carry a 12-char SHA-256 prompt
fingerprint, tenant, model, tokens, cost, outcome — never prompt or
response text. Metric labels are model/outcome only (no tenant label:
unbounded cardinality).
**Why.** Prompts routinely contain user data; log pipelines have wider
access and longer retention than the gateway. The fingerprint still
lets an operator correlate a client report with a log line.
**Trade-off.** Debugging a specific bad answer requires the client to
supply the prompt. That is the correct direction for the friction to
fall.
