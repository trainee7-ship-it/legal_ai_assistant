import asyncio
import time
from unittest.mock import AsyncMock
from uuid import uuid4

import jwt
import pytest

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.exceptions import UnauthorizedError
from app.core.security import decode_token
from app.services.website_auth import exchange_website_assertion

SECRET = "website-only-secret-" + "a" * 40


@pytest.fixture
def bridge(monkeypatch):
    monkeypatch.setattr(settings, "website_auth_secret", SECRET)
    seen = set()

    async def consume(key, value, *, nx, ex):
        if key in seen:
            return False
        seen.add(key)
        return True

    client = AsyncMock()
    client.set.side_effect = consume
    monkeypatch.setattr(redis_client, "_client", client)
    user = {"is_active": True, "role": "admin"}
    lookup = AsyncMock(return_value=user)
    monkeypatch.setattr("app.services.website_auth.UserRepository.find_by_id", lookup)
    return lookup


def assertion(**overrides):
    now = int(time.time())
    claims = {
        "iss": settings.website_auth_issuer,
        "aud": settings.website_auth_audience,
        "sub": "website-user-123",
        "iat": now,
        "exp": now + 60,
        "jti": str(uuid4()),
    }
    claims.update(overrides)
    return jwt.encode(claims, SECRET, algorithm="HS256")


@pytest.mark.asyncio
async def test_bridge_namespaces_user_and_never_grants_assertion_admin_role(bridge):
    result = await exchange_website_assertion(assertion(role="admin"))
    assert result.user_id.startswith("website-")
    assert result.role.value == "user"
    payload = decode_token(result.access_token)
    assert 290 <= payload["exp"] - time.time() <= 300


@pytest.mark.asyncio
async def test_assertion_can_only_be_exchanged_once_concurrently(bridge):
    token = assertion()
    results = await asyncio.gather(
        exchange_website_assertion(token), exchange_website_assertion(token), return_exceptions=True
    )
    assert sum(isinstance(value, UnauthorizedError) for value in results) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    [
        {"aud": "wrong"},
        {"iss": "wrong"},
        {"exp": int(time.time()) - 1},
        {"iat": int(time.time()) - 120, "exp": int(time.time()) + 60},
        {"jti": ""},
    ],
)
async def test_bad_assertions_are_rejected(bridge, changes):
    with pytest.raises(UnauthorizedError):
        await exchange_website_assertion(assertion(**changes))


@pytest.mark.asyncio
async def test_deactivated_external_user_cannot_get_tokens(bridge):
    bridge.return_value = {"is_active": False}
    with pytest.raises(UnauthorizedError):
        await exchange_website_assertion(assertion())


@pytest.mark.asyncio
async def test_small_clock_skew_is_accepted(bridge):
    issued = int(time.time()) + 2
    result = await exchange_website_assertion(assertion(iat=issued, exp=issued + 60))
    assert result.role.value == "user"


@pytest.mark.asyncio
async def test_large_future_clock_skew_is_rejected(bridge):
    issued = int(time.time()) + 30
    with pytest.raises(UnauthorizedError):
        await exchange_website_assertion(assertion(iat=issued, exp=issued + 60))


@pytest.mark.asyncio
async def test_old_assertion_remains_rejected_with_clock_tolerance(bridge):
    issued = int(time.time()) - 62
    with pytest.raises(UnauthorizedError):
        await exchange_website_assertion(assertion(iat=issued, exp=issued + 60))
