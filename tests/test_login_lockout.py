"""Per-account brute-force lockout (Redis counter, hashed keys)."""

import asyncio
from typing import Any

import pytest

from app.core.config import settings
from app.core.exceptions import RateLimitError, ServiceUnavailableError, UnauthorizedError
from app.schemas.auth import LoginRequest
from app.services import auth_service
from app.services.auth_service import AuthService, _lockout_key


class _FakeRedis:
    class _Client:
        def __init__(self) -> None:
            self.data: dict[str, int] = {}
            self.ttl: dict[str, int] = {}

        async def get(self, key: str) -> str | None:
            return str(self.data[key]) if key in self.data else None

        async def incr(self, key: str) -> int:
            self.data[key] = self.data.get(key, 0) + 1
            return self.data[key]

        async def expire(self, key: str, seconds: int) -> None:
            self.ttl[key] = seconds

        async def delete(self, key: str) -> None:
            self.data.pop(key, None)

    def __init__(self) -> None:
        self.client = self._Client()


class _Users:
    def __init__(self, user: dict[str, Any] | None) -> None:
        self.user = user

    async def find_by_email(self, _email: str) -> dict[str, Any] | None:
        return self.user


@pytest.fixture
def redis(monkeypatch: pytest.MonkeyPatch) -> _FakeRedis:
    fake = _FakeRedis()
    monkeypatch.setattr(auth_service, "redis_client", fake)
    monkeypatch.setattr(settings, "login_max_failures", 3)
    return fake


def _login(service: AuthService, email: str, password: str) -> object:
    return asyncio.run(service.login(LoginRequest(email=email, password=password)))


def test_account_locks_after_max_failures_even_with_the_right_password(redis: _FakeRedis) -> None:
    good = auth_service.hash_password("Correct-Passw0rd!!")
    service = AuthService(users=_Users({"_id": "u1", "password_hash": good}))  # type: ignore[arg-type]
    for _ in range(3):
        with pytest.raises(UnauthorizedError):
            _login(service, "a@example.com", "Wrong-Passw0rd!!")
    with pytest.raises(RateLimitError):
        _login(service, "a@example.com", "Correct-Passw0rd!!")
    assert redis.client.ttl[_lockout_key("a@example.com")] == settings.login_lockout_seconds


def test_unknown_emails_are_tracked_the_same_way(redis: _FakeRedis) -> None:
    service = AuthService(users=_Users(None))  # type: ignore[arg-type]
    for _ in range(3):
        with pytest.raises(UnauthorizedError):
            _login(service, "ghost@example.com", "Wrong-Passw0rd!!")
    with pytest.raises(RateLimitError):
        _login(service, "ghost@example.com", "Wrong-Passw0rd!!")


def test_success_clears_the_counter_and_keys_never_hold_the_raw_email(redis: _FakeRedis) -> None:
    good = auth_service.hash_password("Correct-Passw0rd!!")
    service = AuthService(users=_Users({"_id": "u1", "password_hash": good, "role": "user"}))  # type: ignore[arg-type]
    for _ in range(2):
        with pytest.raises(UnauthorizedError):
            _login(service, "A@Example.com", "Wrong-Passw0rd!!")
    assert _login(service, "a@example.com", "Correct-Passw0rd!!")
    assert redis.client.data == {}
    assert "example.com" not in _lockout_key("a@example.com")


def test_lockout_is_per_account(redis: _FakeRedis) -> None:
    service = AuthService(users=_Users(None))  # type: ignore[arg-type]
    for _ in range(3):
        with pytest.raises(UnauthorizedError):
            _login(service, "one@example.com", "Wrong-Passw0rd!!")
    with pytest.raises(UnauthorizedError):  # a different account is unaffected
        _login(service, "two@example.com", "Wrong-Passw0rd!!")


def test_redis_outage_policy_for_lockout(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Dead:
        class client:
            @staticmethod
            async def get(_key: str) -> None:
                raise ConnectionError("down")

    monkeypatch.setattr(auth_service, "redis_client", _Dead())
    service = AuthService(users=_Users(None))  # type: ignore[arg-type]
    monkeypatch.setattr(settings, "token_revocation_fail_closed", True)
    with pytest.raises(ServiceUnavailableError):
        _login(service, "a@example.com", "x" * 12)
    monkeypatch.setattr(settings, "token_revocation_fail_closed", False)
    with pytest.raises(UnauthorizedError):
        _login(service, "a@example.com", "x" * 12)
