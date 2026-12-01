import hashlib
import logging
import re
import sys
from collections.abc import MutableMapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import structlog
else:
    # structlog is a declared dependency; `None` here lets `configure_logging()`
    # fall back to stdlib logging on a host missing it rather than failing to
    # import. Type checking runs against the real module.
    try:
        import structlog
    except ModuleNotFoundError:
        structlog = None

from app.core.config import settings
from app.llm.resilience import scrub_secrets


def configure_logging() -> None:
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=getattr(logging, settings.log_level.upper(), logging.INFO),
    )
    _silence_secret_leaking_loggers()
    if structlog is None:
        return
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            # Last before rendering, so it also scrubs rendered tracebacks/stacks.
            redact_log_event,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, settings.log_level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


# Event keys whose string value is user-supplied legal text. Replaced in
# production/staging by "<redacted len=N sha=xxxxxxxx>" so a log line can still
# be correlated (same hash = same text) without storing what was asked.
_USER_TEXT_KEYS = frozenset(
    {
        "question", "query", "normalized_query", "original_query", "user_question",
        "prompt", "message_text", "answer", "document_text", "extracted_text", "text",
        "expanded_queries",
    }
)  # fmt: skip
# Event keys that are credentials, whatever their value looks like.
_SECRET_KEY_RE = re.compile(
    r"(?:^|_)(?:api_?key|secret|password|passwd|token|authorization|cookie|credential)s?(?:$|_)",
    re.IGNORECASE,
)


def _query_text_visible() -> bool:
    mode = settings.log_query_text_mode
    if mode != "auto":
        return mode == "on"
    return settings.environment not in ("production", "staging")


def _redact_value(value: object, *, hide_text: bool) -> object:
    if isinstance(value, str):
        if hide_text:
            digest = hashlib.sha256(value.encode("utf-8", "ignore")).hexdigest()[:8]
            return f"<redacted len={len(value)} sha={digest}>"
        return scrub_secrets(value)
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, hide_text=hide_text) for item in value]
    return value


def redact_log_event(
    _logger: Any, _method: str, event_dict: MutableMapping[str, Any]
) -> MutableMapping[str, Any]:
    """structlog processor: scrubs credentials from every string field and, where
    policy says so, hides user-supplied legal text. Never raises."""
    try:
        hide = not _query_text_visible()
        for key, value in list(event_dict.items()):
            if key == "event":
                continue
            if _SECRET_KEY_RE.search(key):
                event_dict[key] = "[REDACTED]"
            elif isinstance(value, (str, list, tuple)):
                event_dict[key] = _redact_value(value, hide_text=hide and key in _USER_TEXT_KEYS)
    except Exception:  # noqa: BLE001 - a logging helper must never break the request being logged
        # Fail closed: if scrubbing itself failed, drop every free-text field
        # rather than emit something unscrubbed.
        for key in list(event_dict):
            if key in _USER_TEXT_KEYS or _SECRET_KEY_RE.search(key):
                event_dict[key] = "[REDACTION_FAILED]"
        event_dict["log_redaction_failed"] = True
    return event_dict


# Loggers that write full request URLs at INFO. Gemini authenticates with the
# API key as a QUERY PARAMETER (`?key=...`), so httpx's own one-line request
# log put the live secret into stdout on every single call:
#
#   HTTP Request: POST https://generativelanguage.googleapis.com/v1beta/
#   models/gemma-4-26b-a4b-it:generateContent?key=AQ.Ab8RN6Iv... "200 OK"
#
# Confirmed in this app's real log output while reproducing a drafting
# failure. Anywhere those logs are shipped, retained, or pasted into a bug
# report, the key goes with them. The app's own structured logging never logs
# a URL, so raising these to WARNING loses nothing we rely on: transport
# failures are already reported by `GeminiProvider`'s own `gemini_http_error`
# / `gemini_unavailable` events, which log a status code and an error type,
# never a URL.
_URL_LOGGING_LIBRARIES = ("httpx", "httpcore", "openai", "anthropic", "google", "urllib3")


def _silence_secret_leaking_loggers() -> None:
    for name in _URL_LOGGING_LIBRARIES:
        logging.getLogger(name).setLevel(logging.WARNING)
