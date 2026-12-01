"""`POST /refresh` and `POST /logout` (`app/api/auth.py`) -- both were either
missing entirely (`refresh`) or a no-op stub (`logout`) before this session's
JWT revocation work landed. Calls the route functions directly (same
pattern as `tests/test_auth_deps.py`), no HTTP client/live server needed.
"""

import asyncio
from unittest.mock import AsyncMock

import pytest

from app.api.auth import logout, refresh
from app.cache.redis_client import redis_client
from app.core.exceptions import UnauthorizedError
from app.core.security import (
    Role,
    create_access_token,
    create_refresh_token,
    decode_token,
    is_token_revoked,
)
from app.schemas.auth import LogoutRequest, RefreshRequest


class _FakeRedis:
    """Minimal in-memory stand-in -- real dict-backed `set`/`exists` (not a
    bare `AsyncMock`) so revocation tests verify actual before/after state,
    not just that a method was called. TTL is accepted and ignored (never
    relevant within one test's lifetime).
    """

    def __init__(self) -> None:
        self._store: dict[str, str] = {}

    async def set(self, key: str, value: str, ex: int | None = None, nx: bool = False) -> bool:
        if nx and key in self._store:
            return False
        self._store[key] = value
        return True

    async def exists(self, key: str) -> int:
        return 1 if key in self._store else 0


@pytest.fixture(autouse=True)
def _fake_redis(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(redis_client, "_client", _FakeRedis())
    monkeypatch.setattr(
        "app.api.auth.UserRepository.find_by_id",
        AsyncMock(return_value={"is_active": True, "role": "user"}),
    )


@pytest.mark.asyncio
async def test_concurrent_refresh_only_one_succeeds() -> None:
    request = RefreshRequest(refresh_token=create_refresh_token("concurrent", Role.user))
    results = await asyncio.gather(refresh(request), refresh(request), return_exceptions=True)
    assert sum(isinstance(result, UnauthorizedError) for result in results) == 1
    assert sum(not isinstance(result, Exception) for result in results) == 1


@pytest.mark.asyncio
async def test_refresh_checks_current_account_status_and_role(monkeypatch) -> None:
    lookup = AsyncMock(return_value={"is_active": False, "role": "admin"})
    monkeypatch.setattr("app.api.auth.UserRepository.find_by_id", lookup)
    request = RefreshRequest(refresh_token=create_refresh_token("changed", Role.admin))
    with pytest.raises(UnauthorizedError):
        await refresh(request)
    lookup.return_value = {"is_active": True, "role": "user"}
    response = await refresh(request)
    assert response.role == Role.user


def test_refresh_issues_new_tokens_and_revokes_the_old_refresh_token() -> None:
    old_refresh = create_refresh_token("user-1", Role.user)

    response = asyncio.run(refresh(RefreshRequest(refresh_token=old_refresh)))

    assert response.user_id == "user-1"
    assert response.role == Role.user
    assert response.access_token
    assert response.refresh_token != old_refresh
    old_payload = decode_token(old_refresh, expected_type="refresh")
    assert asyncio.run(is_token_revoked(old_payload)) is True


def test_refresh_rejects_a_reused_token_on_the_second_attempt() -> None:
    old_refresh = create_refresh_token("user-2", Role.user)
    asyncio.run(refresh(RefreshRequest(refresh_token=old_refresh)))

    with pytest.raises(UnauthorizedError):
        asyncio.run(refresh(RefreshRequest(refresh_token=old_refresh)))


def test_refresh_rejects_an_access_token_presented_as_a_refresh_token() -> None:
    access = create_access_token("user-3", Role.user)

    with pytest.raises(UnauthorizedError):
        asyncio.run(refresh(RefreshRequest(refresh_token=access)))


def test_logout_revokes_the_bearer_access_token() -> None:
    token = create_access_token("user-4", Role.user)

    result = asyncio.run(logout(body=None, authorization=f"Bearer {token}"))

    assert result["status"] == "logged_out"
    assert asyncio.run(is_token_revoked(decode_token(token))) is True


def test_logout_with_no_token_at_all_is_rejected() -> None:
    from app.core.exceptions import BadRequestError

    with pytest.raises(BadRequestError):
        asyncio.run(logout(body=None, authorization=None))


def test_logout_also_revokes_an_explicitly_supplied_refresh_token() -> None:
    access = create_access_token("user-5", Role.user)
    refresh_token = create_refresh_token("user-5", Role.user)

    asyncio.run(
        logout(body=LogoutRequest(refresh_token=refresh_token), authorization=f"Bearer {access}")
    )

    assert (
        asyncio.run(is_token_revoked(decode_token(refresh_token, expected_type="refresh"))) is True
    )
