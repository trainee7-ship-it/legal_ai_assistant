"""Rate limiting must keep working (per process) when Redis is down."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core import middleware
from app.core.config import settings
from app.core.middleware import RateLimitMiddleware, _LocalWindowCounter


class _DeadRedis:
    class client:
        @staticmethod
        async def incr(_key: str) -> int:
            raise RedisConnectionError("down")

        @staticmethod
        async def expire(_key: str, _seconds: int) -> None:
            raise RedisConnectionError("down")


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(middleware, "redis_client", _DeadRedis())
    monkeypatch.setattr(middleware, "_local_counter", _LocalWindowCounter())
    monkeypatch.setattr(settings, "rate_limit_per_minute", 3)
    app = FastAPI()
    app.add_middleware(RateLimitMiddleware)

    @app.get("/ping")
    async def ping() -> dict[str, str]:
        return {"ok": "1"}

    @app.get("/health/ready")
    async def ready() -> dict[str, str]:
        return {"ok": "1"}

    return TestClient(app)


def test_limit_still_applies_when_redis_is_down(client: TestClient) -> None:
    codes = [client.get("/ping").status_code for _ in range(6)]
    assert codes == [200, 200, 200, 429, 429, 429]
    limited = client.get("/ping")
    assert limited.headers["Retry-After"] == "60"
    assert limited.json()["error"]["code"] == "rate_limited"


def test_health_probes_are_never_limited(client: TestClient) -> None:
    assert all(client.get("/health/ready").status_code == 200 for _ in range(10))


def test_local_counter_memory_is_bounded() -> None:
    counter = _LocalWindowCounter()
    for i in range(_LocalWindowCounter.MAX_KEYS * 2):
        counter.hit(f"10.0.{i // 256}.{i % 256}", window=1)
    assert len(counter._counts) <= _LocalWindowCounter.MAX_KEYS
    counter.hit("x", window=2)
    assert all(k[1] == 2 for k in counter._counts)
