"""App-wide daily token budget for paid model calls, shared through Redis.

Every HTTP request to a model provider is wrapped in `metered()` at the point
where it is actually sent, so retries, failover, multi-call drafting, voice and
OCR are all counted, once per attempt:

1. reserve a conservative estimate (input + maximum output) atomically;
2. replace it with the provider's reported usage when there is one;
3. refund it only when the provider certainly did not bill the attempt (never
   connected, or rejected the request). Timeouts, 5xx, cancellations and
   responses without usage keep the estimate.

Fails closed: with a budget configured, an unreachable Redis refuses the call.
`LLM_DAILY_TOKEN_BUDGET=0` disables metering (development only; production
refuses to start without a positive value).

Many callers degrade a failed model call into a fallback answer. So that a
refused call still reaches the user as a clear error, a refusal is also recorded
on the ambient `BudgetTracker` (see `track_budget`), which request boundaries
check.
"""

import math
from collections.abc import AsyncIterator, Iterable, Iterator
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Any

import httpx
import structlog
from redis.exceptions import RedisError

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.daily_window import COUNTER_TTL_SECONDS, day_key, reset_details, utc_now
from app.core.exceptions import ServiceUnavailableError

log = structlog.get_logger(__name__)

# HTTP statuses a provider returns before any generation happens.
UNBILLED_STATUS_CODES = frozenset({400, 401, 403, 404, 413, 422, 429})
_NEVER_SENT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)

_RESERVE_SCRIPT = """
local used = tonumber(redis.call('GET', KEYS[1]) or '0')
if used + tonumber(ARGV[1]) > tonumber(ARGV[2]) then return 0 end
redis.call('INCRBY', KEYS[1], ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[3])
return 1
"""

# Applies a signed correction to an existing day counter, never below zero.
_ADJUST_SCRIPT = """
if redis.call('EXISTS', KEYS[1]) == 0 then return 0 end
local total = redis.call('INCRBY', KEYS[1], ARGV[1])
if total < 0 then redis.call('SET', KEYS[1], 0, 'KEEPTTL') end
return 1
"""


class TokenBudgetError(ServiceUnavailableError):
    """A paid model call was refused by the budget guard."""

    error_kind = "budget_exhausted"


class TokenBudgetExceededError(TokenBudgetError):
    code = "daily_token_budget_exhausted"


class UsageAccountingUnavailableError(TokenBudgetError):
    code = "usage_accounting_unavailable"
    error_kind = "accounting_unavailable"


# --- request-scoped record of refusals ------------------------------------


class BudgetTracker:
    def __init__(self, parent: "BudgetTracker | None" = None) -> None:
        self.parent = parent
        self.blocked: TokenBudgetError | None = None

    def record(self, error: TokenBudgetError) -> None:
        node: BudgetTracker | None = self
        while node is not None:
            node.blocked = error
            node = node.parent

    def raise_if_blocked(self) -> None:
        if self.blocked is not None:
            raise self.blocked


_TRACKER: ContextVar[BudgetTracker | None] = ContextVar("llm_budget_tracker", default=None)


@contextmanager
def track_budget(*, isolated: bool = False) -> Iterator[BudgetTracker]:
    """Observes refusals made inside the block, including in child tasks.

    `isolated=True` keeps them from reaching the enclosing tracker -- for an
    optional extra (spoken audio) whose refusal must not fail the whole answer.
    """
    parent = _TRACKER.get()
    tracker = BudgetTracker(None if isolated else parent)
    token = _TRACKER.set(tracker)
    try:
        yield tracker
    finally:
        try:
            _TRACKER.reset(token)
        except ValueError:
            # An async generator closed from a different context.
            _TRACKER.set(parent)


# --- estimates ------------------------------------------------------------


def estimate_text_tokens(*texts: str) -> int:
    """Deliberately high: two UTF-8 bytes per token (about twice the real count
    for English, and above it for Indic scripts), plus framing overhead."""
    return sum(math.ceil(len((text or "").encode("utf-8")) / 2) + 8 for text in texts)


def estimate_chat_tokens(contents: Iterable[str], max_output_tokens: int) -> int:
    return estimate_text_tokens(*contents) + max_output_tokens


def usage_total(*parts: Any) -> int | None:
    """Sum of reported token counts, or `None` (keep the estimate) if any
    required count is missing."""
    if not parts or any(not isinstance(part, int) or isinstance(part, bool) for part in parts):
        return None
    total = sum(parts)
    return total if total > 0 else None


def gemini_usage(data: Any) -> int | None:
    usage = data.get("usageMetadata") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    total = usage_total(usage.get("totalTokenCount"))
    if total is not None:
        return total
    thoughts = usage.get("thoughtsTokenCount", 0)
    return usage_total(usage.get("promptTokenCount"), usage.get("candidatesTokenCount"), thoughts)


def openai_usage(data: Any) -> int | None:
    usage = data.get("usage") if isinstance(data, dict) else None
    if not isinstance(usage, dict):
        return None
    total = usage_total(usage.get("total_tokens"))
    if total is not None:
        return total
    return usage_total(usage.get("prompt_tokens"), usage.get("completion_tokens"))


# --- reservations ---------------------------------------------------------


class Reservation:
    def __init__(self, key: str | None, estimate: int, label: str) -> None:
        self.key = key
        self.estimate = estimate
        self.label = label
        self._closed = False

    async def settle(self, actual: int | None) -> None:
        """Replace the estimate with reported usage; `None` keeps the estimate."""
        if self._closed:
            return
        self._closed = True
        if actual is not None:
            await self._adjust(actual - self.estimate)

    async def release(self) -> None:
        """The provider did not bill this attempt."""
        if self._closed:
            return
        self._closed = True
        await self._adjust(-self.estimate)

    async def settle_rejected(self, status_code: int) -> None:
        """For callers that inspect the status instead of raising on it."""
        if status_code in UNBILLED_STATUS_CODES:
            await self.release()
        elif status_code >= 400:
            await self.settle(None)

    async def _adjust(self, delta: int) -> None:
        if self.key is None or delta == 0:
            return
        try:
            await redis_client.client.eval(_ADJUST_SCRIPT, 1, self.key, str(delta))
        except (RedisError, OSError, RuntimeError) as exc:
            # The call already happened; the conservative estimate stays counted.
            log.warning("llm_budget_reconcile_failed", label=self.label, error=type(exc).__name__)


def budget_key() -> str:
    return f"llm-token-budget:{day_key(utc_now())}"


async def reserve(estimate: int, *, label: str) -> Reservation:
    limit = settings.llm_daily_token_budget
    estimate = max(1, int(estimate))
    if limit <= 0:
        return Reservation(None, estimate, label)
    now = utc_now()
    key = f"llm-token-budget:{day_key(now)}"
    try:
        # Idempotent; lets scripts and workers that never ran the API lifespan use it.
        await redis_client.connect()
        accepted = await redis_client.client.eval(
            _RESERVE_SCRIPT, 1, key, str(estimate), str(limit), str(COUNTER_TTL_SECONDS)
        )
    except (RedisError, OSError, RuntimeError, ValueError) as exc:
        log.error("llm_budget_accounting_unavailable", label=label, error=type(exc).__name__)
        error: TokenBudgetError = UsageAccountingUnavailableError(
            "AI usage accounting is unavailable, so this request was not sent to the AI "
            "provider. Please retry shortly."
        )
        _record(error)
        raise error from exc
    if not int(accepted):
        log.warning("llm_daily_token_budget_exhausted", label=label, requested=estimate)
        error = TokenBudgetExceededError(
            "The service has reached its daily AI usage budget. Please try again after "
            "00:00 UTC (5:30 AM IST).",
            reset_details(now),
        )
        _record(error)
        raise error
    return Reservation(key, estimate, label)


def _record(error: TokenBudgetError) -> None:
    tracker = _TRACKER.get()
    if tracker is not None:
        tracker.record(error)


@asynccontextmanager
async def metered(estimate: int, *, label: str) -> AsyncIterator[Reservation]:
    """Wraps exactly one provider request. Call `settle()` with the reported
    usage on success; leaving the block any other way keeps the estimate unless
    the request was never sent or was rejected."""
    reservation = await reserve(estimate, label=label)
    try:
        yield reservation
    except _NEVER_SENT_ERRORS:
        await reservation.release()
        raise
    except httpx.HTTPStatusError as exc:
        await reservation.settle_rejected(exc.response.status_code)
        raise
