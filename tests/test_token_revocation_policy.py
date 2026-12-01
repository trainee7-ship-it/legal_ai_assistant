"""Revocation-list outage policy: closed (503) in production/staging, open elsewhere."""

import asyncio

import pytest

from app.core import security
from app.core.config import settings
from app.core.exceptions import ServiceUnavailableError


class _DeadRedis:
    class client:
        @staticmethod
        async def exists(_key: str) -> int:
            raise ConnectionError("redis down")


@pytest.fixture(autouse=True)
def _dead_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(security, "redis_client", _DeadRedis())


def _revoked(payload: dict[str, str]) -> bool:
    return asyncio.run(security.is_token_revoked(payload))


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_fails_closed_in_production_like_environments(
    monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    monkeypatch.setattr(settings, "environment", environment)
    monkeypatch.setattr(settings, "token_revocation_fail_closed", None)
    with pytest.raises(ServiceUnavailableError):
        _revoked({"jti": "abc"})


@pytest.mark.parametrize("environment", ["development", "test"])
def test_fails_open_in_development_and_test(
    monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    monkeypatch.setattr(settings, "environment", environment)
    monkeypatch.setattr(settings, "token_revocation_fail_closed", None)
    assert _revoked({"jti": "abc"}) is False


def test_explicit_setting_overrides_the_environment_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "environment", "development")
    monkeypatch.setattr(settings, "token_revocation_fail_closed", True)
    with pytest.raises(ServiceUnavailableError):
        _revoked({"jti": "abc"})
    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "token_revocation_fail_closed", False)
    assert _revoked({"jti": "abc"}) is False


def test_token_without_jti_is_not_a_revocation_lookup() -> None:
    assert _revoked({}) is False
