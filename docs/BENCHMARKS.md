# Benchmarks (local, synthetic)

Reproduce: `python3 scripts/benchmark.py`. Mock provider, in-process,
no network. Machine: shared-CPU Linux VM (AMD EPYC host), Python
3.12.3, run 2026-12-21. Treat numbers as order-of-magnitude: shared
CPU means run-to-run variance is large. Nothing here measures a real
model — it measures the gateway code around one.

## Results (one local run)

```text
semantic cache lookup (linear scan, 256-dim hashing embedding)
  entries=   10    0.674 ms/lookup  (1,483 lookups/s)
  entries=  100    4.633 ms/lookup  (216 lookups/s)
  entries=  512   33.755 ms/lookup  (30 lookups/s)
  entries= 2000   72.272 ms/lookup  (14 lookups/s)
gateway end-to-end (mock provider, in-process)
  cache hit :   0.146 ms/req  (6,851 req/s)
  cache miss:   7.387 ms/req  (135 req/s)
sqlite usage ledger (WAL, one commit per row)
  append    :   0.189 ms/row  (5,305 rows/s)
```

## Reading these numbers

- **Cache lookup is O(entries)** and it is the bottleneck: ~34 ms at
  the default 512-entry capacity, before any model call. That is the
  honest cost of a dependency-free linear scan in pure Python, and
  exactly why production swaps in an ANN index (pgvector/Qdrant) —
  see ARCHITECTURE.md. The default capacity keeps the worst case
  bounded; raising it trades latency for hit rate.
- **Cache hit end-to-end (0.15 ms)** is dominated by embedding the
  prompt, not the scan, when the cache is small. Against a real model
  call (hundreds of ms), a hit is effectively free either way.
- **Cache miss (7.4 ms)** here includes scanning a cache that fills to
  its 512 cap during the run; with a real provider the model latency
  would dwarf this.
- **Ledger append (~0.2 ms/row, one commit per row)** is never the
  bottleneck next to a model call. Batching commits would raise it
  further at the cost of losing rows on crash — not worth it.

## What is not claimed

No comparison against LiteLLM/Portkey or any hosted gateway; no real
provider latency; no hit-rate claim on real traffic (the mock prompts
are synthetic). The benchmark exists to find this code's bottleneck,
and it did: the linear scan.
