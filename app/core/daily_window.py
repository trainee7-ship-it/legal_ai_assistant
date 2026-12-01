"""The one definition of "a day" for daily limits: UTC calendar days.

Per-account quotas and the app-wide token budget both key their Redis counters
on `day_key(now)` and tell the caller when the next window opens. 00:00 UTC is
05:30 IST.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

# Counters are keyed by date, so the TTL only has to outlive that day. The
# extra margin lets a call that started before midnight reconcile afterwards.
COUNTER_TTL_SECONDS = 2 * 24 * 3600


def utc_now() -> datetime:
    return datetime.now(UTC)


def day_key(now: datetime) -> str:
    return now.astimezone(UTC).date().isoformat()


def next_reset(now: datetime) -> datetime:
    tomorrow = now.astimezone(UTC).date() + timedelta(days=1)
    return datetime.combine(tomorrow, datetime.min.time(), tzinfo=UTC)


def reset_details(now: datetime) -> dict[str, Any]:
    reset_at = next_reset(now)
    return {
        "reset": "00:00 UTC (05:30 IST)",
        "reset_at": reset_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "retry_after_seconds": max(1, int((reset_at - now).total_seconds())),
    }
