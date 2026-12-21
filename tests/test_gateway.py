import unittest

from llm_gateway import LLMGateway, MockProvider, SemanticCache
from llm_gateway.accounting import Accountant, compute_cost
from llm_gateway.cache import make_scope
from llm_gateway.circuit import CircuitBreaker, State
from llm_gateway.embeddings import cosine_similarity, embed, tokenize
from llm_gateway.gateway import GatewayError
from llm_gateway.models import DEFAULT_MODELS
from llm_gateway.router import Router, infer_min_quality


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class TestEmbeddings(unittest.TestCase):
    def test_identical_text_similarity_one(self):
        v = embed("token bucket rate limiter")
        self.assertAlmostEqual(cosine_similarity(v, v), 1.0, places=6)

    def test_near_duplicate_more_similar_than_unrelated(self):
        base = embed("what is a token bucket rate limiter")
        near = embed("what is token bucket rate limiter")
        far = embed("recipe for chocolate cake with frosting")
        self.assertGreater(cosine_similarity(base, near),
                           cosine_similarity(base, far))

    def test_stopwords_removed(self):
        self.assertEqual(tokenize("What is the Cache?"), ["cache"])

    def test_empty_text_zero_vector(self):
        self.assertEqual(cosine_similarity(embed(""), embed("hello")), 0.0)


class TestSemanticCache(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.cache = SemanticCache(threshold=0.9, max_entries=2,
                                   ttl_seconds=100, _clock=self.clock)
        self.scope = make_scope("cheap", "sys")

    def test_hit_on_near_duplicate(self):
        self.cache.store("what is a token bucket rate limiter", "answer",
                         "mock-mini", self.scope)
        hit = self.cache.lookup("what is token bucket rate limiter", self.scope)
        self.assertIsNotNone(hit)
        entry, sim = hit
        self.assertEqual(entry.response, "answer")
        self.assertGreaterEqual(sim, 0.9)
        self.assertEqual(self.cache.stats.hits, 1)

    def test_miss_on_unrelated(self):
        self.cache.store("what is a token bucket", "answer", "m", self.scope)
        self.assertIsNone(self.cache.lookup("how to bake sourdough bread",
                                            self.scope))

    def test_scope_isolation(self):
        self.cache.store("same prompt here", "answer", "m", self.scope)
        other = make_scope("premium", "sys")
        self.assertIsNone(self.cache.lookup("same prompt here", other))

    def test_ttl_expiry(self):
        self.cache.store("alpha beta gamma", "answer", "m", self.scope)
        self.clock.now = 101
        self.assertIsNone(self.cache.lookup("alpha beta gamma", self.scope))
        self.assertEqual(self.cache.stats.expirations, 1)

    def test_lru_eviction(self):
        for i in range(3):
            self.cache.store(f"unique prompt number {i} xyz{i}", "a", "m",
                             self.scope)
        self.assertEqual(len(self.cache), 2)
        self.assertEqual(self.cache.stats.evictions, 1)


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.router = Router(DEFAULT_MODELS)

    def test_cheapest_picks_mini(self):
        d = self.router.route("hi", strategy="cheapest", min_quality=0.5)
        self.assertEqual(d.primary.name, "mock-mini")
        self.assertEqual(len(d.chain), 3)

    def test_best_picks_premium(self):
        d = self.router.route("hi", strategy="best", min_quality=0.5)
        self.assertEqual(d.primary.name, "mock-premium")

    def test_quality_floor_filters_cheap(self):
        d = self.router.route("hi", strategy="cheapest", min_quality=0.9)
        self.assertEqual([m.name for m in d.chain], ["mock-premium"])

    def test_unmeetable_floor_falls_back_to_best(self):
        d = self.router.route("hi", strategy="cheapest", min_quality=0.999)
        self.assertEqual(d.primary.name, "mock-premium")

    def test_complex_prompt_raises_floor(self):
        simple = infer_min_quality("hello")
        complex_ = infer_min_quality(
            "Design and analyse trade-offs, explain why, step by step? " * 5)
        self.assertGreater(complex_, simple)

    def test_unknown_strategy_raises(self):
        with self.assertRaises(ValueError):
            self.router.route("hi", strategy="random")


class TestCircuitBreaker(unittest.TestCase):
    def test_opens_after_threshold_and_recovers(self):
        clock = FakeClock()
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10, clock=clock)
        self.assertTrue(cb.allow())
        cb.record_failure()
        cb.record_failure()
        self.assertEqual(cb.state, State.OPEN)
        self.assertFalse(cb.allow())
        clock.now = 11
        self.assertEqual(cb.state, State.HALF_OPEN)
        self.assertTrue(cb.allow())       # probe
        self.assertFalse(cb.allow())      # second probe rejected
        cb.record_success()
        self.assertEqual(cb.state, State.CLOSED)

    def test_half_open_failure_reopens(self):
        clock = FakeClock()
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=5, clock=clock)
        cb.record_failure()
        clock.now = 6
        self.assertTrue(cb.allow())
        cb.record_failure()
        self.assertEqual(cb.state, State.OPEN)


class TestAccounting(unittest.TestCase):
    def test_cost_math(self):
        model = DEFAULT_MODELS[0]
        self.assertAlmostEqual(compute_cost(model, 1000, 1000),
                               model.input_price_per_1k + model.output_price_per_1k)

    def test_cached_records_avoided_not_cost(self):
        acc = Accountant()
        acc.record("acme", DEFAULT_MODELS[0], 1000, 1000, cached=True)
        totals = acc.tenant_totals("acme")
        self.assertEqual(totals.cost_usd, 0.0)
        self.assertGreater(totals.avoided_cost_usd, 0)
        self.assertEqual(totals.cache_hits, 1)


class TestGateway(unittest.TestCase):
    def setUp(self):
        self.provider = MockProvider()
        self.gateway = LLMGateway(provider=self.provider,
                                  sleeper=lambda _: None)

    def test_complete_and_cache_hit(self):
        r1 = self.gateway.complete("What is a token bucket rate limiter?",
                                   strategy="cheapest", min_quality=0.5)
        self.assertFalse(r1.cached)
        r2 = self.gateway.complete("What is token bucket rate limiter?",
                                   strategy="cheapest", min_quality=0.5)
        self.assertTrue(r2.cached)
        self.assertEqual(r2.cost_usd, 0.0)
        self.assertGreater(r2.avoided_cost_usd, 0)
        self.assertEqual(len(self.provider.calls), 1)

    def test_fallback_after_retries(self):
        self.provider.fail_next("mock-mini", times=10)
        r = self.gateway.complete("Summarise idempotency keys",
                                  strategy="cheapest", min_quality=0.5)
        self.assertEqual(r.model, "mock-standard")
        self.assertEqual(r.attempts[0], "mock-mini")

    def test_all_models_fail_raises(self):
        for m in DEFAULT_MODELS:
            self.provider.fail_next(m.name, times=10)
        with self.assertRaises(GatewayError):
            self.gateway.complete("anything at all here", min_quality=0.5)

    def test_circuit_opens_and_skips_model(self):
        self.provider.fail_next("mock-mini", times=10)
        # retries_per_model=2 => 3 attempts; threshold=3 => circuit opens
        self.gateway.complete("first unique prompt about queues",
                              strategy="cheapest", min_quality=0.5)
        self.assertEqual(self.gateway.breakers["mock-mini"].state, State.OPEN)
        calls_before = len(self.provider.calls)
        r = self.gateway.complete("second unique prompt about streams",
                                  strategy="cheapest", min_quality=0.5)
        self.assertNotIn("mock-mini", r.attempts)
        self.assertGreater(len(self.provider.calls), calls_before)

    def test_metrics_text_is_prometheus_style(self):
        self.gateway.complete("metrics prompt here", min_quality=0.5)
        text = self.gateway.metrics_text()
        self.assertIn("# TYPE llm_gateway_requests_total counter", text)
        self.assertIn("llm_gateway_cache_hit_rate", text)
        self.assertIn('llm_gateway_circuit_open{model="mock-mini"} 0', text)

    def test_empty_prompt_rejected(self):
        with self.assertRaises(ValueError):
            self.gateway.complete("   ")


if __name__ == "__main__":
    unittest.main()
