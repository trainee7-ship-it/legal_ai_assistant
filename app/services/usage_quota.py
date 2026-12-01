"""Atomic, cross-worker daily quotas for authenticated product usage."""

from dataclasses import dataclass

from redis.exceptions import RedisError

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.daily_window import COUNTER_TTL_SECONDS, day_key, reset_details, utc_now
from app.core.exceptions import RateLimitError, ServiceUnavailableError, UnauthorizedError

_LABELS = {"chat": "chat message", "draft": "new draft"}

# Check-and-increment in one step: two parallel requests can never both take the
# last unit, and a counter can never be left behind without a TTL.
_CONSUME_SCRIPT = """
local used = tonumber(redis.call('GET', KEYS[1]) or '0')
if used >= tonumber(ARGV[1]) then return 0 end
redis.call('INCR', KEYS[1])
redis.call('EXPIRE', KEYS[1], ARGV[2])
return 1
"""

_RELEASE_SCRIPT = """
local used = tonumber(redis.call('GET', KEYS[1]) or '0')
if used > 0 then redis.call('DECR', KEYS[1]) end
return 1
"""


@dataclass(frozen=True)
class QuotaReservation:
    """One consumed unit. `key` is `None` when nothing was counted. The key
    carries the day it was taken on, so a release after midnight cannot refund
    a unit from the new day."""

    kind: str
    key: str | None = None


async def consume_daily_quota(kind: str, user_id: str | None) -> QuotaReservation:
    """Consume one unit, or reject before costly AI work starts.

    Redis failure is closed here because silently bypassing a paid-usage limit
    can create unbounded provider cost across multiple workers. An anonymous
    caller is only possible when authentication is not required (development).
    """
    limits = {
        "chat": settings.chat_daily_limit_per_user,
        "draft": settings.draft_daily_limit_per_user,
    }
    limit = limits[kind]
    if not user_id:
        if settings.require_authentication:
            raise UnauthorizedError("Authentication required.")
        return QuotaReservation(kind)
    if limit == 0:
        return QuotaReservation(kind)
    now = utc_now()
    key = f"daily-quota:{kind}:{day_key(now)}:{user_id}"
    try:
        accepted = await redis_client.client.eval(
            _CONSUME_SCRIPT, 1, key, str(limit), str(COUNTER_TTL_SECONDS)
        )
    except (RedisError, OSError, RuntimeError) as exc:
        raise ServiceUnavailableError(
            "Usage limits cannot be verified right now. Please retry shortly."
        ) from exc
    if not int(accepted):
        details = reset_details(now)
        raise RateLimitError(
            f"Your daily {_LABELS[kind]} limit ({limit}) has been reached. "
            "It resets at 00:00 UTC (5:30 AM IST).",
            {"quota": kind, "limit": limit, **details},
        )
    return QuotaReservation(kind, key)


async def release_daily_quota(reservation: QuotaReservation | None) -> None:
    """Return a unit for work that was refused or could not be served.

    Best effort: if Redis is unreachable the unit stays consumed."""
    if reservation is None or reservation.key is None:
        return
    try:
        await redis_client.client.eval(_RELEASE_SCRIPT, 1, reservation.key)
    except (RedisError, OSError, RuntimeError):
        pass
