# Changelog

All notable changes to this project are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
this project adheres to [Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-21

### Added
- Durable SQLite usage ledger (`SqliteLedger`): per-request rows in
  integer micro-USD, tenant/model/time-range totals, per-day cost,
  CSV export. Gateway writes through when `ledger=` is passed.
- Cache invalidation API: `gateway.invalidate_cache(scope, model,
  prompt_contains)` and `POST /cache/invalidate`; invalidations counted
  in cache stats and metrics.
- Structured JSON-lines request logging (`get_logger()`): outcome,
  tenant, model, tokens, cost, prompt fingerprint — never prompt text.
- `GET /usage` endpoint (ledger-backed when configured) and a checked-in
  OpenAPI contract at `docs/openapi.json`.
- `scripts/benchmark.py` plus `docs/BENCHMARKS.md` with local,
  synthetic measurements; `docs/ARCHITECTURE.md` and
  `docs/DECISIONS.md` (5 ADRs).
- Rebuilt interactive demo: request simulator with routing decisions,
  cache inspector with invalidation, cost chart, ledger table.

### Changed
- Cache lookup uses the dot product directly (embeddings are
  L2-normalised) instead of recomputing norms per entry.
- README rebuilt: feature matrix, sequence diagram, API reference,
  trade-off table, production mapping, measured performance.

### Tests
- 25 → 35 tests (ledger durability/aggregation, invalidation,
  structured logging without content leakage, OpenAPI coverage).

## [1.0.0] - 2026-12-21

### Added
- Semantic cache (hashing embeddings, threshold 0.92, TTL, LRU,
  tier + system-prompt scoping).
- Cost/latency/quality routing with inferred quality floor and ranked
  fallback chain; per-model retries with exponential backoff.
- Per-model circuit breakers with half-open probe.
- Per-tenant/per-model cost accounting with avoided-cost tracking.
- Prometheus metrics exposition; optional FastAPI adapter;
  deterministic mock provider and optional OpenAI-compatible adapter.
- Interactive browser demo and CLI walkthrough. 25 tests.
