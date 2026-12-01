import asyncio
import hashlib

import structlog
from pymongo.errors import DuplicateKeyError

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.exceptions import (
    BadRequestError,
    RateLimitError,
    ServiceUnavailableError,
    UnauthorizedError,
)
from app.core.security import (
    Role,
    create_access_token,
    create_refresh_token,
    hash_password,
    redis_outage_fails_closed,
    verify_password,
)
from app.repositories.users import UserRepository
from app.schemas.auth import LoginRequest, RegisterRequest, TokenResponse

# A valid bcrypt hash of a random value, used to equalise login timing for
# unknown accounts.
_DUMMY_HASH = hash_password("timing-equalisation-placeholder-not-a-real-password")


log = structlog.get_logger(__name__)


def _lockout_key(email: str) -> str:
    # Hashed: the key never carries a raw email, and unknown emails are tracked
    # exactly like known ones so lockout cannot be used to probe for accounts.
    return "login_failures:" + hashlib.sha256(email.strip().lower().encode()).hexdigest()


async def _failure_count(email: str) -> int:
    try:
        raw = await redis_client.client.get(_lockout_key(email))
    except Exception as exc:  # noqa: BLE001 - Redis outage policy below
        log.warning("login_lockout_unavailable", error_type=type(exc).__name__)
        if redis_outage_fails_closed():
            raise ServiceUnavailableError(
                "Sign-in is temporarily unavailable; please retry."
            ) from None
        return 0
    return int(raw or 0)


async def _record_failure(email: str) -> None:
    try:
        key = _lockout_key(email)
        count = await redis_client.client.incr(key)
        if count == 1:
            await redis_client.client.expire(key, settings.login_lockout_seconds)
    except Exception as exc:  # noqa: BLE001 - the attempt is already being rejected
        log.warning("login_lockout_record_failed", error_type=type(exc).__name__)


async def _clear_failures(email: str) -> None:
    try:
        await redis_client.client.delete(_lockout_key(email))
    except Exception as exc:  # noqa: BLE001 - best effort
        log.warning("login_lockout_clear_failed", error_type=type(exc).__name__)


class AuthService:
    def __init__(self, users: UserRepository | None = None) -> None:
        self.users = users or UserRepository()

    async def register(self, request: RegisterRequest) -> TokenResponse:
        """Public self-registration always creates a `Role.user` account --
        role is never client-controlled here. Privileged roles are granted
        out-of-band; see `scripts/create_privileged_user.py`.
        """
        existing = await self.users.find_by_email(request.email)
        if existing:
            raise BadRequestError("An account with this email already exists.")
        try:
            user_id = await self.users.insert(
                {
                    "email": request.email.lower(),
                    "full_name": request.full_name,
                    # bcrypt is deliberately slow (~200ms): off the event loop so a burst
                    # of sign-ups cannot stall every other request.
                    "password_hash": await asyncio.to_thread(hash_password, request.password),
                    "role": Role.user.value,
                    "is_active": True,
                }
            )
        except DuplicateKeyError:
            # Lost the check-then-insert race to a concurrent registration of
            # the same email; the unique index on `users.email` is the arbiter.
            raise BadRequestError("An account with this email already exists.") from None
        return self._tokens(user_id, Role.user)

    async def login(self, request: LoginRequest) -> TokenResponse:
        if await _failure_count(request.email) >= settings.login_max_failures:
            raise RateLimitError("Too many failed sign-in attempts. Try again later.")
        user = await self.users.find_by_email(request.email)
        # Always run one bcrypt verification, even for an unknown email, so response
        # time does not reveal which emails are registered.
        stored_hash = user.get("password_hash") or _DUMMY_HASH if user else _DUMMY_HASH
        password_ok = await asyncio.to_thread(verify_password, request.password, stored_hash)
        if not user or not user.get("password_hash") or not password_ok:
            await _record_failure(request.email)
            raise UnauthorizedError("Invalid email or password.")
        await _clear_failures(request.email)
        if not user.get("is_active", True):
            raise UnauthorizedError("Account is inactive.")
        return self._tokens(str(user["_id"]), Role(user.get("role", Role.user.value)))

    def _tokens(self, user_id: str, role: Role) -> TokenResponse:
        return TokenResponse(
            access_token=create_access_token(user_id, role),
            refresh_token=create_refresh_token(user_id, role),
            role=role,
            user_id=user_id,
        )
