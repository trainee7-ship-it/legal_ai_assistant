"""Health/readiness separation, gauges and the operational counters.

Operators must be able to tell apart: process alive, database/Redis ready, the
retrieval index available, and the model provider degraded -- and a degraded
provider must not eject an instance that can still answer from cited sources.
"""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.llm.resilience import breakers
from app.observability import runtime_status
from app.observability.metrics import MetricStore, metrics


@pytest.fixture(autouse=True)
def _do_not_leak_metric_keys():
    """These tests send requests (some to unknown URLs) through the real
    middleware, which records timing keys in the process-wide metric store.
    `test_request_metrics_cardinality` asserts exactly which keys a fresh burst
    of unknown URLs creates, so leave the store as it was found."""
    from app.observability.metrics import metrics as store

    before_timings, before_counters = set(store.timings), set(store.counters)
    yield
    for key in set(store.timings) - before_timings:
        del store.timings[key]
    for key in set(store.counters) - before_counters:
        if key.startswith("http."):
            del store.counters[key]


class FakeProvider:
    provider_name = "gemini"
    model = "m"

    def __init__(self, healthy: bool = True) -> None:
        self.healthy = healthy
        self.calls = 0

    async def health(self) -> bool:
        self.calls += 1
        return self.healthy


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch):
    from app.api import health as health_module
    from app.main import create_app

    state = SimpleNamespace(mongo=True, pg=True, redis=True, provider=FakeProvider(True))

    async def mongo() -> bool:
        return state.mongo

    async def pg() -> bool:
        return state.pg

    async def redis() -> bool:
        return state.redis

    monkeypatch.setattr(health_module.mongodb, "ping", mongo)
    monkeypatch.setattr(health_module.postgresql, "ping", pg)
    monkeypatch.setattr(health_module.redis_client, "ping", redis)
    monkeypatch.setattr(health_module.LLMFactory, "create", staticmethod(lambda: state.provider))
    monkeypatch.setattr(
        health_module,
        "index_status",
        lambda: {"bm25_loaded": True, "bm25_chunks": 10, "ann_loaded": True, "ann_chunks": 10},
    )
    runtime_status.reset_llm_health_cache()
    test_client = TestClient(create_app(), raise_server_exceptions=False)
    test_client.state = state  # type: ignore[attr-defined]
    return test_client


def test_liveness_never_depends_on_dependencies(client: TestClient) -> None:
    client.state.mongo = client.state.redis = client.state.pg = False  # type: ignore[attr-defined]
    assert client.get("/health/live").json() == {"status": "alive"}


def test_all_healthy(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["degraded_reasons"] == []
    ready = client.get("/health/ready")
    assert ready.status_code == 200 and ready.json()["status"] == "ready"
    assert ready.json()["index_available"] is True


@pytest.mark.parametrize("component", ["mongo", "pg", "redis"])
def test_a_down_datastore_makes_the_instance_unready_and_is_named(
    client: TestClient, component: str
) -> None:
    setattr(client.state, component, False)  # type: ignore[attr-defined]
    ready = client.get("/health/ready")
    assert ready.status_code == 503 and ready.json()["status"] == "not_ready"
    assert client.get("/health").json()["status"] == "degraded"


def test_a_degraded_model_provider_is_reported_but_does_not_make_the_instance_unready(
    client: TestClient,
) -> None:
    client.state.provider = FakeProvider(healthy=False)  # type: ignore[attr-defined]
    body = client.get("/health").json()
    assert (
        body["components"]["llm"] == "not_configured"
        or body["llm_provider"]["status"] == "unavailable"
    )
    assert "llm_provider_unhealthy" in body["degraded_reasons"]
    assert client.get("/health/ready").status_code == 200  # still serves cited fallback answers


def test_a_cooling_down_provider_shows_up_as_a_named_degradation(client: TestClient) -> None:
    breakers.get("gemini").record_failure("rate_limit", 60.0)
    body = client.get("/health").json()
    assert "llm_provider_gemini_open" in body["degraded_reasons"]
    assert body["provider_breakers"]["gemini"]["state"] == "open"
    assert "llm_provider_gemini_open" in client.get("/health/ready").json()["degraded_reasons"]


def test_unloaded_index_is_reported(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.api import health as health_module

    monkeypatch.setattr(
        health_module,
        "index_status",
        lambda: {"bm25_loaded": False, "bm25_chunks": 0, "ann_loaded": False, "ann_chunks": 0},
    )
    body = client.get("/health/ready").json()
    assert (
        body["index_available"] is False
        and "retrieval_index_not_loaded" in body["degraded_reasons"]
    )


def test_health_probes_do_not_hammer_the_model_provider(client: TestClient) -> None:
    provider = client.state.provider  # type: ignore[attr-defined]
    for _ in range(10):
        client.get("/health")
    assert provider.calls == 1  # cached for the TTL; probes must not burn the rate limit


def test_health_probe_that_raises_reports_unhealthy_not_500(client: TestClient) -> None:
    class Exploding(FakeProvider):
        async def health(self) -> bool:
            raise RuntimeError("boom with key=AIzaSyA1234567890abcdefghijk")

    client.state.provider = Exploding()  # type: ignore[attr-defined]
    response = client.get("/health")
    assert response.status_code == 200 and "AIza" not in response.text
    assert "llm_provider_unhealthy" in response.json()["degraded_reasons"]


# ------------------------------------------------------------------ gauges ---


def test_gauges_are_exported_in_prometheus_text() -> None:
    store = MetricStore()
    store.set_gauge("kb_generation", 606)
    store.set_gauge("llm_breaker_state_gemini", 2)
    text = store.to_prometheus_text()
    assert "# TYPE kb_generation gauge\nkb_generation 606\n" in text
    assert "llm_breaker_state_gemini 2" in text
    assert store.snapshot()["gauges"] == {"kb_generation": 606, "llm_breaker_state_gemini": 2}


def test_refresh_gauges_publishes_generation_index_and_breaker_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cache import response_cache as rc

    async def generation() -> int:
        return 606

    monkeypatch.setattr(rc.response_cache, "generation", generation)
    breakers.get("gemini").record_failure("rate_limit", 60.0)
    asyncio.run(runtime_status.refresh_gauges())
    assert metrics.gauges["kb_generation"] == 606
    assert metrics.gauges["llm_breaker_state_gemini"] == 2
    assert "index_loaded" in metrics.gauges and "kb_indexing_queue_depth" in metrics.gauges


def test_refresh_gauges_never_raises_when_dependencies_are_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.cache import response_cache as rc

    async def boom() -> int:
        raise ConnectionError("redis down")

    monkeypatch.setattr(rc.response_cache, "generation", boom)
    asyncio.run(runtime_status.refresh_gauges())  # must not raise


def test_metric_label_cardinality_is_bounded() -> None:
    """Gauge/counter names derive only from closed sets (provider names, fixed
    components, bounded error kinds) -- never from user input."""
    from app.llm.resilience import KNOWN_KINDS, bounded_kind

    assert bounded_kind("rate_limit") == "rate_limit"
    assert bounded_kind("x" * 500) == "unknown" and bounded_kind(None) == "unknown"
    assert len(KNOWN_KINDS) < 15


# ------------------------------------------------- cache/refusal counters ---


def test_cache_rejection_and_cross_statute_counters_exist_after_a_poisoned_lookup() -> None:
    """Wrong-source prevention must be observable: the counters an alert keys
    on are incremented by the cache validation (full behaviour is covered in
    tests/test_cache_statute_isolation.py)."""
    import test_cache_statute_isolation as iso

    from app.cache.redis_client import redis_client

    fake = iso.FakeRedis()
    original = redis_client._client
    redis_client._client = fake  # type: ignore[assignment]
    try:
        cache = iso.ResponseCache()
        cache.embeddings = iso._SameVectorEmbedder()  # type: ignore[assignment]
        before = dict(metrics.counters)
        asyncio.run(
            cache.store(
                "BNS commencement date",
                "english",
                "GENERAL",
                {"answer": "x", "sources": [iso.BNSS_NOTIF]},
            )
        )
        assert asyncio.run(cache.lookup("BNS commencement date", "english", "GENERAL")) == (
            None,
            "miss",
        )
        assert metrics.counters["cross_statute_cache_rejection"] > before.get(
            "cross_statute_cache_rejection", 0
        )
        assert metrics.counters["response_cache_rejected"] > before.get(
            "response_cache_rejected", 0
        )
    finally:
        redis_client._client = original


def _unused(*_: Any) -> None:  # keeps the Any import honest for type checkers
    return None


def test_index_status_reads_the_real_index_properties() -> None:
    """Regression: `is_loaded`/`chunk_count` are properties, not methods."""
    status = runtime_status.index_status()
    assert set(status) == {"bm25_loaded", "bm25_chunks", "ann_loaded", "ann_chunks"}
    assert isinstance(status["bm25_chunks"], int) and isinstance(status["ann_loaded"], bool)
