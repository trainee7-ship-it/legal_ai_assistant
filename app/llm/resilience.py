"""Primitives for safe provider throttling/fallback handling.

Observed live (2026-10-08): with Gemini read-timing-out at ~10s and the backup
provider answering 429, every request spent its whole budget re-trying two
providers that were already known to be failing, then landed on the
deterministic extractive fallback anyway. Retries were un-jittered and ignored
`Retry-After`, so concurrent requests re-hit a throttled provider in lockstep.

This module supplies the missing pieces, all deterministic and injectable for
tests (clock and RNG are parameters):

* `CircuitBreaker` -- per-provider cooldown. Opens on a rate limit (for the
  provider's `Retry-After` when given), after repeated timeouts / server
  errors, and for a long time on permanent errors (bad key, missing model).
  While open the provider is skipped without a network call; after the
  cooldown exactly ONE caller is let through as a probe (half-open), so a
  recovering provider is not stampeded.
* `parse_retry_after` / `backoff_delay` -- bounded exponential backoff with
  full jitter that never sleeps less than the provider asked for.
* `sanitize_error_text` -- strips API keys / bearer tokens / `key=` query
  parameters from any text before it is logged or stored.
"""

from __future__ import annotations

import math
import random
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

Clock = Callable[[], float]

# Retry/cooldown policy. Deliberately small and explicit.
MAX_RETRY_AFTER_SECONDS = 300.0
RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS = 15.0
TRANSIENT_COOLDOWN_SECONDS = 20.0
PERMANENT_COOLDOWN_SECONDS = 300.0
TRANSIENT_FAILURES_TO_OPEN = 3
BACKOFF_CAP_SECONDS = 8.0

# error_kind values (see `LLMResponse.error_kind`).
RATE_LIMIT = "rate_limit"
PERMANENT_KINDS = frozenset({"auth", "not_found", "not_configured"})
TRANSIENT_KINDS = frozenset({"timeout", "http_error", "provider_error"})
# Kinds that say nothing about the provider's health (budget ran out here).
NEUTRAL_KINDS = frozenset({"deadline_exhausted", "provider_cooldown"})
KNOWN_KINDS = frozenset(
    {RATE_LIMIT, *PERMANENT_KINDS, *TRANSIENT_KINDS, *NEUTRAL_KINDS, "invalid_response"}
)


def bounded_kind(kind: str | None) -> str:
    """`kind`, or "unknown" -- keeps metric/log label cardinality bounded."""
    return kind if kind in KNOWN_KINDS else "unknown"


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    """Seconds to wait from a `Retry-After` header (delta-seconds or HTTP-date).

    Returns `None` for a missing/garbled header and clamps to
    `MAX_RETRY_AFTER_SECONDS` so a hostile or buggy upstream cannot park us.
    """
    if not value:
        return None
    value = value.strip()
    try:
        seconds = float(value)
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        seconds = (when - (now or datetime.now(UTC))).total_seconds()
    if math.isnan(seconds):
        return None
    if seconds < 0:  # a date in the past: no wait needed
        return 0.0
    return min(seconds, MAX_RETRY_AFTER_SECONDS)


def backoff_delay(
    attempt: int,
    *,
    base_seconds: float,
    retry_after: float | None = None,
    cap_seconds: float = BACKOFF_CAP_SECONDS,
    rng: random.Random | None = None,
) -> float:
    """Exponential backoff with full jitter, never below `retry_after`.

    `attempt` is 0-based. Full jitter (uniform in [0.5, 1.0] of the
    exponential step) decorrelates concurrent retries; the provider's own
    `Retry-After`, when larger, is the floor.
    """
    generator = rng or random
    step = min(cap_seconds, base_seconds * (2**attempt))
    delay: float = step * float(generator.uniform(0.5, 1.0))
    return max(delay, retry_after or 0.0)


_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)([?&](?:key|api[_-]?key|access[_-]?token|token)=)[^&\s'\"]+"),
    re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._\-~+/]{8,}=*"),
    re.compile(r"(?i)((?:x-goog-api-key|authorization|x-api-key)\s*[:=]\s*)[^\s,'\"]+"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"\bAQ\.[0-9A-Za-z_\-]{20,}"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}"),
)


def scrub_secrets(text: str) -> str:
    """`text` with credential-shaped substrings replaced; formatting and length
    are left alone (used for whole log fields, incl. multi-line tracebacks)."""
    cleaned = text
    for pattern in _SECRET_PATTERNS:
        if pattern.groups:
            cleaned = pattern.sub(lambda m: f"{m.group(1)}[REDACTED]", cleaned)
        else:
            cleaned = pattern.sub("[REDACTED]", cleaned)
    return cleaned


def sanitize_error_text(text: object, *, limit: int = 300) -> str:
    """`text` with credentials removed, whitespace collapsed and length bounded."""
    return scrub_secrets(" ".join(str(text).split()))[:limit]


@dataclass
class CircuitBreaker:
    """Cooldown state for ONE provider. Single-threaded asyncio: methods never
    await, so each call is atomic with respect to other tasks."""

    name: str
    clock: Clock = time.monotonic
    open_until: float = 0.0
    consecutive_transient: int = 0
    last_kind: str | None = None
    probe_in_flight: bool = False
    opened_count: int = field(default=0)

    def state(self) -> str:
        if self.open_until == 0.0:
            return "closed"
        if self.clock() < self.open_until:
            return "open"
        return "half_open"

    def allow(self) -> bool:
        """Whether a call may go to this provider right now."""
        state = self.state()
        if state == "closed":
            return True
        if state == "open":
            return False
        # half-open: exactly one probe at a time.
        if self.probe_in_flight:
            return False
        self.probe_in_flight = True
        return True

    def cooldown_remaining(self) -> float:
        return max(0.0, self.open_until - self.clock())

    def record_success(self) -> None:
        self.open_until = 0.0
        self.consecutive_transient = 0
        self.last_kind = None
        self.probe_in_flight = False

    def record_failure(self, kind: str | None, retry_after: float | None = None) -> None:
        was_probe = self.probe_in_flight
        self.probe_in_flight = False
        kind = bounded_kind(kind)
        if kind in NEUTRAL_KINDS:
            return
        self.last_kind = kind
        if kind == RATE_LIMIT:
            self._open(retry_after if retry_after else RATE_LIMIT_DEFAULT_COOLDOWN_SECONDS)
        elif kind in PERMANENT_KINDS:
            self._open(PERMANENT_COOLDOWN_SECONDS)
        else:
            self.consecutive_transient += 1
            # A failed half-open probe re-opens immediately.
            if was_probe or self.consecutive_transient >= TRANSIENT_FAILURES_TO_OPEN:
                self._open(retry_after if retry_after else TRANSIENT_COOLDOWN_SECONDS)

    def _open(self, seconds: float) -> None:
        self.open_until = self.clock() + min(seconds, MAX_RETRY_AFTER_SECONDS)
        self.opened_count += 1


class BreakerRegistry:
    """Process-wide breakers by provider name (a bounded set)."""

    def __init__(self, clock: Clock = time.monotonic) -> None:
        self._clock = clock
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, name: str) -> CircuitBreaker:
        breaker = self._breakers.get(name)
        if breaker is None:
            breaker = self._breakers[name] = CircuitBreaker(name, clock=self._clock)
        return breaker

    def snapshot(self) -> dict[str, dict[str, object]]:
        return {
            name: {
                "state": b.state(),
                "cooldown_remaining_s": round(b.cooldown_remaining(), 1),
                "last_error_kind": b.last_kind,
                "times_opened": b.opened_count,
            }
            for name, b in sorted(self._breakers.items())
        }

    def reset(self) -> None:
        self._breakers.clear()


breakers = BreakerRegistry()
