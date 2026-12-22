"""v1.1 additions: durable ledger, cache invalidation, structured logs."""
import io
import json
import logging
import tempfile
import unittest
from pathlib import Path

from llm_gateway import LLMGateway, SqliteLedger
from llm_gateway.cache import SemanticCache, make_scope
from llm_gateway.observability import JsonLogFormatter, prompt_fingerprint


class TestSqliteLedger(unittest.TestCase):
    def test_persists_across_reopen_and_aggregates(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "usage.db"
            ledger = SqliteLedger(path)
            ledger.record(tenant="acme", model="mock-mini", prompt_tokens=100,
                          completion_tokens=200, cost_usd=0.000135,
                          strategy="cheapest", ts=1_700_000_000)
            ledger.record(tenant="acme", model="mock-mini", prompt_tokens=100,
                          completion_tokens=200, cost_usd=0.0,
                          avoided_cost_usd=0.000135, cached=True,
                          strategy="cheapest", ts=1_700_000_100)
            ledger.record(tenant="globex", model="mock-premium",
                          prompt_tokens=500, completion_tokens=500,
                          cost_usd=0.01, ts=1_700_100_000)
            ledger.close()

            reopened = SqliteLedger(path)  # durability: new connection
            totals = reopened.totals(tenant="acme")
            self.assertEqual(totals.requests, 2)
            self.assertEqual(totals.cache_hits, 1)
            self.assertAlmostEqual(totals.cache_hit_rate, 0.5)
            self.assertAlmostEqual(totals.cost_usd, 0.000135, places=9)
            self.assertAlmostEqual(totals.avoided_cost_usd, 0.000135, places=9)
            self.assertEqual(set(reopened.by_tenant()), {"acme", "globex"})
            self.assertEqual(reopened.count(), 3)
            reopened.close()

    def test_time_range_and_daily_cost(self):
        ledger = SqliteLedger()
        ledger.record(tenant="a", model="m", prompt_tokens=1,
                      completion_tokens=1, cost_usd=0.001, ts=1_700_000_000)
        ledger.record(tenant="a", model="m", prompt_tokens=1,
                      completion_tokens=1, cost_usd=0.002, ts=1_700_200_000)
        window = ledger.totals(since=1_700_100_000)
        self.assertEqual(window.requests, 1)
        self.assertAlmostEqual(window.cost_usd, 0.002, places=9)
        days = ledger.daily_cost(tenant="a")
        self.assertEqual(len(days), 2)
        self.assertTrue(all(d["day"] for d in days))

    def test_csv_export(self):
        ledger = SqliteLedger()
        ledger.record(tenant="acme", model="mock-mini", prompt_tokens=9,
                      completion_tokens=24, cost_usd=0.000016)
        lines = ledger.export_csv().strip().splitlines()
        self.assertEqual(len(lines), 2)
        self.assertIn("tenant", lines[0])
        self.assertIn("acme", lines[1])

    def test_gateway_writes_through_to_ledger(self):
        ledger = SqliteLedger()
        gateway = LLMGateway(ledger=ledger, sleeper=lambda _: None)
        gateway.complete("What is a token bucket rate limiter?",
                         tenant="acme", strategy="cheapest", min_quality=0.5)
        gateway.complete("What is token bucket rate limiter?",
                         tenant="acme", strategy="cheapest", min_quality=0.5)
        totals = ledger.totals(tenant="acme")
        self.assertEqual(totals.requests, 2)
        self.assertEqual(totals.cache_hits, 1)
        self.assertGreater(totals.cost_usd, 0)
        self.assertGreater(totals.avoided_cost_usd, 0)


class TestCacheInvalidation(unittest.TestCase):
    def _cache(self):
        cache = SemanticCache()
        scope_a, scope_b = make_scope("cheap", ""), make_scope("premium", "")
        cache.store("How do refunds work?", "r1", "mock-mini", scope_a)
        cache.store("Refund policy for annual plans", "r2", "mock-mini", scope_a)
        cache.store("How do refunds work?", "r3", "mock-premium", scope_b)
        return cache, scope_a

    def test_invalidate_by_substring(self):
        cache, _ = self._cache()
        self.assertEqual(cache.invalidate(prompt_contains="annual"), 1)
        self.assertEqual(len(cache), 2)
        self.assertEqual(cache.stats.invalidations, 1)

    def test_invalidate_by_scope_and_model(self):
        cache, scope_a = self._cache()
        self.assertEqual(cache.invalidate(scope=scope_a), 2)
        self.assertEqual(cache.invalidate(model="mock-premium"), 1)
        self.assertEqual(len(cache), 0)

    def test_invalidate_no_filters_clears_all(self):
        cache, _ = self._cache()
        self.assertEqual(cache.invalidate(), 3)

    def test_gateway_invalidation_forces_fresh_call(self):
        gateway = LLMGateway(sleeper=lambda _: None)
        prompt = "What is a token bucket rate limiter?"
        gateway.complete(prompt, strategy="cheapest", min_quality=0.5)
        hit = gateway.complete(prompt, strategy="cheapest", min_quality=0.5)
        self.assertTrue(hit.cached)
        self.assertEqual(gateway.invalidate_cache(prompt_contains="token"), 1)
        fresh = gateway.complete(prompt, strategy="cheapest", min_quality=0.5)
        self.assertFalse(fresh.cached)


class TestStructuredLogging(unittest.TestCase):
    def test_json_lines_without_prompt_text(self):
        stream = io.StringIO()
        logger = logging.getLogger("test.llm_gateway")
        logger.handlers = [logging.StreamHandler(stream)]
        logger.handlers[0].setFormatter(JsonLogFormatter())
        logger.setLevel(logging.INFO)
        logger.propagate = False
        gateway = LLMGateway(logger=logger, sleeper=lambda _: None)
        prompt = "What is a token bucket rate limiter?"
        gateway.complete(prompt, tenant="acme", strategy="cheapest",
                         min_quality=0.5)
        gateway.complete(prompt, tenant="acme", strategy="cheapest",
                         min_quality=0.5)
        lines = [json.loads(line) for line in stream.getvalue().splitlines()]
        self.assertEqual([entry["outcome"] for entry in lines],
                         ["success", "cache_hit"])
        self.assertEqual(lines[0]["tenant"], "acme")
        self.assertEqual(lines[0]["prompt_sha256_12"],
                         prompt_fingerprint(prompt))
        self.assertNotIn("token bucket", stream.getvalue())  # no content leak

    def test_openapi_spec_is_valid_and_covers_routes(self):
        spec_path = Path(__file__).parent.parent / "docs" / "openapi.json"
        spec = json.loads(spec_path.read_text())
        self.assertEqual(spec["openapi"], "3.1.0")
        for route in ("/complete", "/cache/invalidate", "/usage",
                      "/metrics", "/health"):
            self.assertIn(route, spec["paths"])


if __name__ == "__main__":
    unittest.main()
