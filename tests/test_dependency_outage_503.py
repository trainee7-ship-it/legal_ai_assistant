"""A dead backing service must surface as 503 + Retry-After in the standard
error schema -- not as a generic 500 -- while real bugs stay 500."""

import asyncpg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pymongo.errors import ServerSelectionTimeoutError
from redis.exceptions import ConnectionError as RedisConnectionError

from app.core.exceptions import install_exception_handlers


def _client(exc: Exception) -> TestClient:
    app = FastAPI()
    install_exception_handlers(app)

    @app.get("/boom")
    async def boom() -> None:
        raise exc

    return TestClient(app, raise_server_exceptions=False)


@pytest.mark.parametrize(
    "exc",
    [
        ConnectionRefusedError("connect call failed"),
        asyncpg.PostgresConnectionError("down"),
        ServerSelectionTimeoutError("no servers"),
        RedisConnectionError("down"),
    ],
)
def test_outage_maps_to_503_with_retry_after_and_sanitized_body(exc: Exception) -> None:
    response = _client(exc).get("/boom")
    assert response.status_code == 503
    assert response.headers["Retry-After"] == "5"
    body = response.json()
    assert body["error"]["code"] == "service_unavailable"
    assert "connect call failed" not in response.text


def test_ordinary_bugs_are_still_500() -> None:
    response = _client(ValueError("bug")).get("/boom")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"
