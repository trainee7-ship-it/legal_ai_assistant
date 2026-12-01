import re
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import structlog
from fastapi import Request, Response
from opentelemetry import trace
from redis.exceptions import RedisError
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.exceptions import app_error_response
from app.llm.token_budget import track_budget
from app.observability.metrics import histograms, metrics
from app.utils.request_ip import client_ip

_REQUEST_ID_RE = re.compile(r"[A-Za-z0-9._-]{1,64}")


def _route_label(request: Request) -> str:
    """Metric label for the matched route TEMPLATE (`/documents/{document_id}`),
    never the raw path: raw paths are attacker-controlled, so using them would
    grow the metrics store without bound under a URL scan or ID enumeration."""
    route = request.scope.get("route")
    template = getattr(route, "path_format", None) or getattr(route, "path", None)
    return str(template) if template else "unmatched"


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied_id = request.headers.get("x-request-id", "")
        # Echoed into logs and the response: accept only a short, boring token.
        request_id = supplied_id if _REQUEST_ID_RE.fullmatch(supplied_id) else str(uuid.uuid4())
        trace_id = (
            request.headers.get("traceparent", request_id).split("-")[1]
            if "-" in request.headers.get("traceparent", "")
            else request_id
        )
        request.state.request_id = request_id
        structlog.contextvars.bind_contextvars(request_id=request_id, trace_id=trace_id)
        start = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = (time.perf_counter() - start) * 1000
            metrics.increment(f"http.status.{response.status_code}")
            route_label = _route_label(request)
            # Name the server span after the route TEMPLATE (low cardinality).
            trace.get_current_span().update_name(f"{request.method} {route_label}")
            metrics.observe_ms(f"http.{request.method}.{route_label}", elapsed_ms)
            histograms.observe(
                "http_request_duration_seconds",
                elapsed_ms / 1000,
                (("method", request.method), ("route", route_label)),
            )
            response.headers["x-request-id"] = request_id
            response.headers["x-trace-id"] = trace_id
            response.headers["x-response-time-ms"] = f"{elapsed_ms:.2f}"
            return response
        except Exception as exc:
            metrics.increment("http.unhandled_errors")
            structlog.get_logger(__name__).exception(
                "request_failed",
                method=request.method,
                path=request.url.path,
                error_type=type(exc).__name__,
            )
            raise
        finally:
            structlog.contextvars.clear_contextvars()


_DOCS_PATHS = frozenset({"/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"})


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["x-content-type-options"] = "nosniff"
        response.headers["x-frame-options"] = "DENY"
        response.headers["referrer-policy"] = "no-referrer"
        response.headers["permissions-policy"] = "camera=(), microphone=(), geolocation=()"
        response.headers["cross-origin-resource-policy"] = "same-site"
        # The first-party frontend uses only same-origin static assets and API
        # calls. Keep inline/eval and third-party origins disabled so retrieved
        # legal text can never become executable browser content.
        if request.url.path not in _DOCS_PATHS:
            if request.url.path == "/" or request.url.path.startswith("/frontend-assets/"):
                response.headers["content-security-policy"] = (
                    "default-src 'self'; script-src 'self'; style-src 'self'; "
                    "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
                    "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
                )
            else:
                response.headers["content-security-policy"] = (
                    "default-src 'none'; frame-ancestors 'none'; base-uri 'none'"
                )
        # Answers can contain a person's legal situation: never let a shared
        # cache or the browser history store them unless a route said otherwise.
        if request.url.path.startswith("/frontend-assets/"):
            response.headers.setdefault("cache-control", "public, max-age=300")
        else:
            response.headers.setdefault("cache-control", "no-store")
        if settings.environment in ("production", "staging"):
            response.headers["strict-transport-security"] = "max-age=31536000; includeSubDomains"
        return response


class _LocalWindowCounter:
    """Per-process fixed-window counter used ONLY while Redis is unreachable, so
    a cache outage degrades rate limiting to "per worker" instead of switching
    it off. Memory is bounded: old windows are dropped and the table is capped."""

    MAX_KEYS = 10_000

    def __init__(self) -> None:
        self._counts: dict[tuple[str, int], int] = {}

    def hit(self, host: str, window: int) -> int:
        if len(self._counts) >= self.MAX_KEYS:
            self._counts = {k: v for k, v in self._counts.items() if k[1] == window}
            if len(self._counts) >= self.MAX_KEYS:
                self._counts.clear()
        else:
            stale = [k for k in self._counts if k[1] < window]
            for key in stale:
                del self._counts[key]
        key = (host, window)
        self._counts[key] = self._counts.get(key, 0) + 1
        return self._counts[key]


_local_counter = _LocalWindowCounter()


_EXPENSIVE_PATHS = frozenset({"/chat", "/chat/stream", "/summarize"})


class RateLimitMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path in {"/health", "/health/live", "/health/ready"}:
            return await call_next(request)
        client_host = client_ip(request)
        window = int(time.time() // 60)
        if getattr(request, "method", "") == "GET" and request.url.path.startswith("/upload/jobs/"):
            # A cheap status read, polled on a timer: its own budget, and it
            # does not consume the general one.
            polls = await self._count(
                f"rate-limit-poll:{client_host}:{window}", f"poll:{client_host}", window
            )
            if polls > settings.job_poll_rate_limit_per_minute:
                metrics.increment("rate_limited_job_poll")
                return self._limited_response()
            return await call_next(request)
        key = f"rate-limit:{client_host}:{window}"
        if getattr(request, "method", "") == "POST" and request.url.path in _EXPENSIVE_PATHS:
            # Each of these can trigger an LLM call: a tighter, separate budget
            # so a client cannot spend the whole general allowance on them.
            expensive = await self._count(
                f"rate-limit-exp:{client_host}:{window}", client_host, window
            )
            if expensive > settings.expensive_rate_limit_per_minute:
                metrics.increment("rate_limited_expensive")
                return self._limited_response()
        try:
            try:
                count = await redis_client.client.incr(key)
                if count == 1:
                    await redis_client.client.expire(key, 60)
            except (RedisError, RuntimeError):
                # Redis is down: keep limiting, per process, rather than failing open.
                count = _local_counter.hit(client_host, window)
            if count > settings.rate_limit_per_minute:
                # Security/correctness finding N6: this middleware sits
                # OUTSIDE FastAPI's exception handlers, so a 429 from here
                # previously used its own one-off body shape (`{"detail":
                # ...}`) -- every other error in this app, including the
                # notarization-specific rate limits raised as `RateLimitError`
                # (`app/api/notarization.py`), goes through `app.core.
                # exceptions.install_exception_handlers` and comes back as
                # `{"error": {"code", "message", "details"}}`. A client
                # written against one shape broke on the other depending on
                # which limiter happened to fire. Matched here exactly, and
                # `RateLimitError`'s own handler (`install_exception_
                # handlers` below) now also sets the same `Retry-After`
                # header this path already had, so neither behavior
                # regresses for the other.
                return self._limited_response()
        except (RedisError, RuntimeError):  # pragma: no cover - defensive; handled above
            pass
        return await call_next(request)

    @staticmethod
    async def _count(key: str, client_host: str, window: int) -> int:
        try:
            count = await redis_client.client.incr(key)
            if count == 1:
                await redis_client.client.expire(key, 60)
            return int(count)
        except (RedisError, RuntimeError):
            return _local_counter.hit(f"exp:{client_host}", window)

    @staticmethod
    def _limited_response() -> JSONResponse:
        return JSONResponse(
            {
                "error": {
                    "code": "rate_limited",
                    "message": "Too many requests. Please try again shortly.",
                    "details": {},
                }
            },
            status_code=429,
            headers={"Retry-After": "60"},
        )


class TokenBudgetGuardMiddleware:
    """Turns a refused model call into a clear error on any HTTP route.

    Many services degrade a failed model call into a fallback result. When the
    failure was the app-wide token budget refusing the call, the caller gets
    that error instead of a silently degraded success. Event streams have
    already sent their status line and handle this inside the stream.

    Pure ASGI, so the tracker is visible to the endpoint's own context.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        replaced = False
        with track_budget() as budget:

            async def guarded_send(message: Any) -> None:
                nonlocal replaced
                if message["type"] == "http.response.start" and budget.blocked is not None:
                    headers = dict(message.get("headers") or [])
                    streaming = headers.get(b"content-type", b"").startswith(b"text/event-stream")
                    if message["status"] < 400 and not streaming:
                        replaced = True
                        await app_error_response(budget.blocked)(scope, receive, send)
                if not replaced:
                    await send(message)

            await self.app(scope, receive, guarded_send)


class _BodyTooLargeError(Exception):
    pass


class BodySizeLimitMiddleware:
    """Rejects oversized request bodies with 413 before they are buffered.

    Plain ASGI (not `BaseHTTPMiddleware`) so the limit is enforced on the
    stream itself: a declared `Content-Length` over the limit is refused
    immediately, and a chunked / lying client is cut off as soon as the bytes
    actually received exceed it. Multipart uploads get the (larger) upload
    limit; everything else (JSON chat/draft/search bodies) the small one.
    """

    def __init__(self, app: Any, *, max_body_bytes: int, max_upload_bytes: int) -> None:
        self.app = app
        self.max_body_bytes = max_body_bytes
        # multipart framing overhead on top of the file itself
        self.max_upload_bytes = max_upload_bytes + 1024 * 1024

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http" or scope["method"] in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        limit = (
            self.max_upload_bytes
            if b"multipart/form-data" in headers.get(b"content-type", b"").lower()
            else self.max_body_bytes
        )
        declared = headers.get(b"content-length")
        if declared is not None and declared.isdigit() and int(declared) > limit:
            metrics.increment("request_rejected_body_too_large")
            await self._reject(send)
            return
        received = 0
        started = False

        async def limited_receive() -> dict[str, Any]:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLargeError
            return message

        async def tracking_send(message: dict[str, Any]) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLargeError:
            metrics.increment("request_rejected_body_too_large")
            if not started:
                await self._reject(send)

    @staticmethod
    async def _reject(send: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        body = b'{"error":{"code":"payload_too_large","message":"Request body is too large.","details":{}}}'
        await send(
            {
                "type": "http.response.start",
                "status": 413,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"connection", b"close"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
