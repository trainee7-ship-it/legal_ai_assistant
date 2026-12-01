import base64
import hashlib
import hmac
import json
import secrets
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any
from uuid import uuid4

import jwt
from jwt import PyJWTError as JWTError

try:
    from passlib.context import CryptContext
except ModuleNotFoundError:
    CryptContext = None

import structlog

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.exceptions import ServiceUnavailableError, UnauthorizedError

log = structlog.get_logger(__name__)

_TOKEN_BLACKLIST_PREFIX = "token_blacklist:"
_DEFAULT_BLACKLIST_TTL_SECONDS = 86400


class Role(StrEnum):
    user = "user"
    lawyer = "lawyer"
    admin = "admin"
    super_admin = "super_admin"


pwd_context = (
    CryptContext(schemes=["bcrypt_sha256", "bcrypt"], deprecated="auto") if CryptContext else None
)


def hash_password(password: str) -> str:
    if pwd_context is not None:
        return str(pwd_context.hash(password))
    salt = base64.urlsafe_b64encode(secrets.token_bytes(16)).decode()
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()
    return f"pbkdf2_sha256${salt}${digest}"


def verify_password(password: str, password_hash: str) -> bool:
    if not password_hash.startswith("pbkdf2_sha256$"):
        if pwd_context is None:
            return False
        # Historical raw bcrypt hashes cannot distinguish suffixes after byte 72.
        if password_hash.startswith(("$2a$", "$2b$", "$2y$")) and len(password.encode()) > 72:
            return False
        return bool(pwd_context.verify(password, password_hash))
    _, salt, expected = password_hash.split("$", 2)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), 120_000).hex()
    return hmac.compare_digest(digest, expected)


async def consume_refresh_token(payload: dict[str, Any]) -> None:
    """Atomically consume a refresh token across every API process."""
    jti, exp = payload.get("jti"), payload.get("exp")
    if not jti or not exp:
        raise UnauthorizedError("Refresh token requires jti and exp claims.")
    ttl = max(int(exp) - int(datetime.now(UTC).timestamp()), 1)
    try:
        accepted = await redis_client.client.set(
            f"{_TOKEN_BLACKLIST_PREFIX}{jti}", "1", ex=ttl, nx=True
        )
    except Exception as exc:
        raise ServiceUnavailableError("Session renewal is temporarily unavailable.") from exc
    if not accepted:
        raise UnauthorizedError("This refresh token has already been used or revoked.")


def create_access_token(subject: str, role: Role, expires_delta: timedelta | None = None) -> str:
    expire = datetime.now(UTC) + (
        expires_delta or timedelta(minutes=settings.access_token_expire_minutes)
    )
    payload: dict[str, Any] = {
        "sub": subject,
        "role": role.value,
        "type": "access",
        "exp": expire,
        "jti": uuid4().hex,
    }
    return _encode_jwt(payload)


def create_refresh_token(subject: str, role: Role) -> str:
    expire = datetime.now(UTC) + timedelta(days=settings.refresh_token_expire_days)
    payload: dict[str, Any] = {
        "sub": subject,
        "role": role.value,
        "type": "refresh",
        "exp": expire,
        "jti": uuid4().hex,
    }
    return _encode_jwt(payload)


def decode_token(token: str, expected_type: str = "access") -> dict[str, Any]:
    try:
        payload = _decode_jwt(token)
    except (JWTError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise UnauthorizedError("Invalid or expired authentication token.") from exc
    if payload.get("type") != expected_type:
        raise UnauthorizedError("Invalid token type.")
    return payload


async def revoke_token(payload: dict[str, Any]) -> None:
    """Token revocation: no route ever checked this before -- a stolen or
    logged-out access token stayed valid for its full remaining lifetime
    (up to `access_token_expire_minutes`), since `decode_token` above only
    ever checks the signature and expiry, never any external state.

    Blacklists this specific token's `jti` (added to every token minted by
    `create_access_token`/`create_refresh_token` above) in Redis, keyed so
    `is_token_revoked` can check it on every subsequent authenticated
    request. TTL is set to the token's OWN remaining lifetime (from its
    `exp` claim) rather than a fixed duration -- once the token would have
    expired naturally anyway, the blacklist entry is redundant, so this
    never accumulates unbounded keys for old tokens. A token with no `jti`
    (shouldn't occur for anything minted by this module, but defensive
    against a hand-crafted/legacy token) is a no-op, matching this
    function's only caller (`POST /logout`) already raising on totally
    invalid tokens before ever reaching here.
    """
    jti = payload.get("jti")
    if not jti:
        return
    exp = payload.get("exp")
    ttl_seconds = _DEFAULT_BLACKLIST_TTL_SECONDS
    if exp:
        ttl_seconds = max(int(exp) - int(datetime.now(UTC).timestamp()), 1)
    await redis_client.client.set(f"{_TOKEN_BLACKLIST_PREFIX}{jti}", "1", ex=ttl_seconds)


def redis_outage_fails_closed() -> bool:
    configured = settings.token_revocation_fail_closed
    if configured is not None:
        return configured
    return settings.environment in {"production", "staging"}


async def is_token_revoked(payload: dict[str, Any]) -> bool:
    """Whether this token's `jti` is on the Redis revocation list.

    If Redis cannot be consulted the answer is unknown. Policy
    (`settings.token_revocation_fail_closed`, default by environment):
    production/staging fail CLOSED -- a 503 -- so a logged-out or stolen token is
    never accepted just because the revocation list is unreachable; development
    and test fail OPEN so a stopped local Redis does not block work. Either way
    the failure is logged.
    """
    jti = payload.get("jti")
    if not jti:
        return False
    try:
        return bool(await redis_client.client.exists(f"{_TOKEN_BLACKLIST_PREFIX}{jti}"))
    # matches RedisClient.ping()'s own defensive breadth
    except Exception as exc:  # noqa: BLE001 - any Redis failure lands here; the policy below decides
        log.warning("token_revocation_check_unavailable", error=str(exc))
        if redis_outage_fails_closed():
            raise ServiceUnavailableError(
                "Authentication is temporarily unavailable; please retry."
            ) from None
        return False


def _encode_jwt(payload: dict[str, Any]) -> str:
    return jwt.encode(payload, settings.jwt_secret_key, algorithm=settings.jwt_algorithm)


def _decode_jwt(token: str) -> dict[str, Any]:
    # `algorithms` is pinned to the single configured algorithm: a token whose
    # header names any other algorithm (including `none`) is rejected.
    payload: dict[str, Any] = jwt.decode(
        token, settings.jwt_secret_key, algorithms=[settings.jwt_algorithm]
    )
    return payload
