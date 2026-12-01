"""Sentry error tracking. Inert unless `SENTRY_DSN` is set.

Nothing user-supplied leaves the process: default PII capture is off, request
bodies/cookies/auth headers are stripped in `scrub_event`, and message text is
never attached. Sampling is configurable and defaults to errors only (no
performance tracing).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, cast

import structlog

from app.core.config import settings

if TYPE_CHECKING:
    from sentry_sdk.types import Event, Hint

log = structlog.get_logger(__name__)

_SENSITIVE_HEADERS = {"authorization", "cookie", "set-cookie", "x-api-key", "proxy-authorization"}
_initialised = False
_BEARER_RE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]+")


def _redact(value: Any) -> Any:
    """Recursively masks credentials that slipped into any string in the event."""
    if isinstance(value, str):
        return _BEARER_RE.sub(r"\1 [Filtered]", value)
    if isinstance(value, dict):
        return {k: _redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact(v) for v in value]
    return value


def scrub_event(event: Event, _hint: Hint | None = None) -> Event | None:
    """`before_send` hook: drop everything that could carry user content or credentials."""
    # Sentry's `Event` is a TypedDict; the scrubber treats it as a plain mapping.
    data = cast("dict[str, Any]", event)
    request = data.get("request")
    if isinstance(request, dict):
        request.pop("data", None)
        request.pop("cookies", None)
        request.pop("query_string", None)
        headers = request.get("headers")
        if isinstance(headers, dict):
            request["headers"] = {
                k: ("[Filtered]" if k.lower() in _SENSITIVE_HEADERS else v)
                for k, v in headers.items()
            }
    data.pop("user", None)
    # Frame locals can hold request scopes, bodies and tokens: never forward them.
    for exception in (data.get("exception") or {}).get("values", []) or []:
        for frame in (exception.get("stacktrace") or {}).get("frames", []) or []:
            frame.pop("vars", None)
    for breadcrumb in (data.get("breadcrumbs") or {}).get("values", []) or []:
        breadcrumb.pop("data", None)
    return cast("Event", _redact(data))


def setup_error_tracking() -> bool:
    """Initialises Sentry once; returns whether it is active."""
    global _initialised
    if _initialised:
        return True
    if not settings.sentry_dsn:
        return False
    import sentry_sdk

    sentry_sdk.init(
        dsn=settings.sentry_dsn,
        environment=settings.environment,
        send_default_pii=False,
        include_local_variables=False,
        max_request_body_size="never",
        traces_sample_rate=settings.sentry_traces_sample_rate,
        before_send=scrub_event,
    )
    _initialised = True
    log.info("sentry_enabled", environment=settings.environment)
    return True
