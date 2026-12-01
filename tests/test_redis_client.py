"""Fast failure guarantees for the optional Redis acceleration layer."""

from __future__ import annotations

from typing import Any

from app.cache.redis_client import RedisClient
from app.core.config import settings


async def test_connect_configures_one_bounded_cache_connection_attempt(monkeypatch) -> None:
    captured: dict[str, Any] = {}
    sentinel = object()

    def fake_from_url(*args: Any, **kwargs: Any) -> object:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return sentinel

    monkeypatch.setattr("app.cache.redis_client.Redis.from_url", fake_from_url)

    client = RedisClient()
    await client.connect()

    assert client.client is sentinel
    assert captured["args"] == (settings.redis_url,)
    assert captured["kwargs"]["decode_responses"] is False
    assert (
        captured["kwargs"]["socket_connect_timeout"]
        == settings.redis_socket_connect_timeout_seconds
    )
    assert captured["kwargs"]["socket_timeout"] == settings.redis_socket_timeout_seconds
    assert captured["kwargs"]["retry"]._retries == 0
