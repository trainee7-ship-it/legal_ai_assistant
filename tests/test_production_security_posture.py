"""Production security posture: fail-closed config, exposure, headers, limits, logs.

Each test pins a control so a later change that weakens it fails the suite.
These verify implemented technical controls only; they are not a compliance
certification (see docs/SECURITY_POSTURE.md for what remains organisational).
"""

import asyncio
import json
from typing import Any

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.core.logger import redact_log_event
from app.core.middleware import BodySizeLimitMiddleware


@pytest.fixture(autouse=True)
def _do_not_leak_metric_keys():
    """These tests send requests (some to unknown URLs) through the real
    middleware, which records timing keys in the process-wide metric store.
    `test_request_metrics_cardinality` asserts exactly which keys a fresh burst
    of unknown URLs creates, so leave the store as it was found."""
    from app.observability.metrics import metrics as store

    before_timings, before_counters = set(store.timings), set(store.counters)
    yield
    for key in set(store.timings) - before_timings:
        del store.timings[key]
    for key in set(store.counters) - before_counters:
        if key.startswith("http."):
            del store.counters[key]


STRONG = "x" * 48
VALID_PRODUCTION: dict[str, Any] = {
    "environment": "production",
    "jwt_secret_key": STRONG,
    "secrets_encryption_key": "k" * 48,
    "api_cors_origins": ["https://app.example.in"],
    "mongodb_uri": "mongodb://svc:pw@mongo.internal:27017/legal",
    "rate_limit_per_minute": 60,
    "require_authentication": True,
    "llm_daily_token_budget": 1_000_000,
}


def _production(**overrides: Any) -> Settings:
    return Settings.model_construct(**{**VALID_PRODUCTION, **overrides})


def test_a_correct_production_configuration_is_accepted() -> None:
    _production()._validate_security()


@pytest.mark.parametrize(
    ("overrides", "needle"),
    [
        ({"jwt_secret_key": "change-this-secret-in-production"}, "JWT_SECRET_KEY"),
        ({"jwt_secret_key": "short"}, "JWT_SECRET_KEY"),
        ({"secrets_encryption_key": ""}, "SECRETS_ENCRYPTION_KEY"),
        ({"api_cors_origins": ["*"]}, "wildcards"),
        ({"api_cors_origins": ["https://*.example.in"]}, "wildcards"),
        ({"api_cors_origins": ["http://app.example.in"]}, "HTTPS"),
        ({"api_cors_origins": ["http://localhost:8501"]}, "HTTPS"),
        ({"mongodb_uri": "mongodb://localhost:27017"}, "credentials"),
        ({"rate_limit_per_minute": 0}, "rate limiting"),
    ],
)
def test_production_refuses_to_start_on_each_weak_setting(
    overrides: dict[str, Any], needle: str
) -> None:
    with pytest.raises(RuntimeError, match=needle):
        _production(**overrides)._validate_security()


def test_development_stays_usable_without_production_secrets() -> None:
    Settings.model_construct(environment="development", jwt_secret_key="dev")._validate_security()


@pytest.mark.parametrize(
    ("environment", "mode", "expected"),
    [
        ("production", "auto", False),
        ("staging", "auto", False),
        ("development", "auto", True),
        ("test", "auto", True),
        ("production", "on", True),
        ("development", "off", False),
    ],
)
def test_interactive_api_docs_are_off_by_default_in_production(
    environment: str, mode: str, expected: bool
) -> None:
    assert (
        Settings.model_construct(environment=environment, api_docs_mode=mode).api_docs_enabled
        is expected
    )


def _client(monkeypatch: pytest.MonkeyPatch, **settings_overrides: Any) -> TestClient:
    from app.core.config import settings
    from app.main import create_app

    for key, value in settings_overrides.items():
        monkeypatch.setattr(settings, key, value)
    return TestClient(create_app(), raise_server_exceptions=False)


def test_production_app_does_not_publish_docs_or_openapi(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch, environment="production")
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path


def test_development_app_still_serves_docs(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch, environment="development")
    assert client.get("/openapi.json").status_code == 200


def test_metrics_endpoint_fails_closed_in_production(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch, environment="production", metrics_scrape_token="")
    assert client.get("/internal/metrics").status_code == 403  # no token configured -> nobody
    assert client.get("/internal/metrics", headers={"authorization": "Bearer "}).status_code == 403


def test_metrics_endpoint_needs_the_exact_bearer_token_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _client(
        monkeypatch, environment="production", metrics_scrape_token="s3cret-scrape-token-value"
    )
    assert client.get("/internal/metrics").status_code == 403
    assert (
        client.get("/internal/metrics", headers={"authorization": "Bearer nope"}).status_code == 403
    )
    ok = client.get(
        "/internal/metrics", headers={"authorization": "Bearer s3cret-scrape-token-value"}
    )
    assert ok.status_code == 200 and "text/plain" in ok.headers["content-type"]


def test_metrics_endpoint_is_open_in_development(monkeypatch: pytest.MonkeyPatch) -> None:
    assert (
        _client(monkeypatch, environment="development").get("/internal/metrics").status_code == 200
    )


def test_security_headers_on_every_response_and_hsts_only_in_production(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prod = _client(monkeypatch, environment="production").get("/")
    assert prod.headers["x-content-type-options"] == "nosniff"
    assert prod.headers["x-frame-options"] == "DENY"
    assert prod.headers["referrer-policy"] == "no-referrer"
    assert "frame-ancestors 'none'" in prod.headers["content-security-policy"]
    assert prod.headers["cache-control"] == "no-store"
    assert "max-age=" in prod.headers["strict-transport-security"]
    dev = _client(monkeypatch, environment="development").get("/")
    assert "strict-transport-security" not in dev.headers


def test_cors_rejects_an_origin_that_is_not_allowlisted(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch, api_cors_origins=["https://app.example.in"])
    allowed = client.get("/", headers={"origin": "https://app.example.in"})
    denied = client.get("/", headers={"origin": "https://evil.example"})
    assert allowed.headers.get("access-control-allow-origin") == "https://app.example.in"
    assert "access-control-allow-origin" not in denied.headers


# Routes that are intentionally reachable without a login. A NEW unauthenticated
# route fails this test until a reviewer adds it here on purpose.
APPROVED_OPEN_ROUTES: set[tuple[str, str]] = {
    ("GET", "/"), ("GET", "/api"), ("GET", "/internal/metrics"),
    ("GET", "/health"), ("GET", "/health/live"), ("GET", "/health/ready"),
    ("POST", "/register"), ("POST", "/login"), ("POST", "/refresh"), ("POST", "/logout"),
    ("POST", "/auth/website-token"),  # signed one-use website assertion
    ("POST", "/search"), ("POST", "/recommend-lawyer"),
    ("POST", "/intent"), ("POST", "/entities"),
    ("GET", "/languages"), ("GET", "/languages/{language_code}"), ("GET", "/formatting-profiles"),
    ("GET", "/jurisdictions"), ("GET", "/document-grammars"), ("GET", "/document-grammars/{document_id}"),
    ("POST", "/draft/resolve"), ("POST", "/draft/validate"), ("POST", "/language/detect"),
    ("POST", "/ocr/multilingual/route"), ("POST", "/draft/back-translation-check"),
    ("POST", "/draft/analyze-template"), ("POST", "/matter/workspace/analyze"),
    ("POST", "/draft/redline/risk"),
    ("GET", "/draft-templates"), ("GET", "/draft-templates/search"), ("GET", "/draft-categories"),
    ("GET", "/draft-subcategories"), ("POST", "/draft/recommend"), ("GET", "/draft-templates/{draft_id}"),
    ("POST", "/legal-terms"),
    ("POST", "/workflows/cyber-fraud"), ("POST", "/workflows/evidence/organize"),
    ("POST", "/workflows/timeline"), ("POST", "/workflows/jurisdiction"),
    ("POST", "/assistant/follow-up"), ("POST", "/assistant/legacy-reference"),
    ("POST", "/notarization/signing/callback"),  # authenticated by its signed action token
    ("GET", "/verify/{verification_token}"),  # public verification by unguessable token
    ("POST", "/chat"), ("POST", "/chat/stream"),  # chat-first design: open, rate limited
}  # fmt: skip


def _routes() -> list[tuple[str, str, set[str]]]:
    from app.main import app

    found: list[tuple[str, str, set[str]]] = []

    def names(dependant: Any, acc: set[str]) -> None:
        for sub in dependant.dependencies:
            acc.add(getattr(sub.call, "__name__", str(sub.call)))
            names(sub, acc)

    def walk(router: Any, prefix: str, inherited: set[str]) -> None:
        for route in router.routes:
            if type(route).__name__ == "_IncludedRouter":
                ctx = route.include_context
                extra = {
                    getattr(d.dependency, "__name__", "?")
                    for d in (getattr(ctx, "dependencies", None) or [])
                }
                walk(
                    route.original_router,
                    prefix + (getattr(ctx, "prefix", "") or ""),
                    inherited | extra,
                )
            elif isinstance(route, APIRoute):
                acc = set(inherited)
                names(route.dependant, acc)
                for method in route.methods - {"HEAD", "OPTIONS"}:
                    found.append((method, prefix + route.path, acc))

    walk(app.router, "", set())
    return found


def _is_guarded(deps: set[str]) -> bool:
    low = " ".join(deps).lower()
    return any(
        k in low
        for k in (
            "admin",
            "privileged",
            "require_role",
            "current_user",
            "require",
            "authenticated",
            "get_user",
            "verify_",
        )
    )


def test_the_set_of_unauthenticated_routes_is_exactly_the_reviewed_allowlist() -> None:
    routes = _routes()
    assert len(routes) > 150  # the inventory really walked the app
    open_routes = {(m, p) for m, p, deps in routes if not _is_guarded(deps)}
    unexpected = open_routes - APPROVED_OPEN_ROUTES
    assert not unexpected, f"new unauthenticated routes need review: {sorted(unexpected)}"


def _guard_roles(path: str) -> list[set[str]]:
    """Allowed-role sets of every `require_roles(...)` guard that protects `path`."""
    from app.main import app

    roles: list[set[str]] = []

    def collect(dependant: Any) -> None:
        for sub in dependant.dependencies:
            for cell in getattr(sub.call, "__closure__", None) or ():
                if isinstance(cell.cell_contents, set) and cell.cell_contents <= {
                    "user", "lawyer", "admin", "super_admin"
                }:  # fmt: skip
                    roles.append(cell.cell_contents)
            collect(sub)

    def walk(router: Any, prefix: str, inherited: list[set[str]]) -> None:
        for route in router.routes:
            if type(route).__name__ == "_IncludedRouter":
                ctx = route.include_context
                extra: list[set[str]] = []
                for dep in getattr(ctx, "dependencies", None) or []:
                    for cell in getattr(dep.dependency, "__closure__", None) or ():
                        if isinstance(cell.cell_contents, set):
                            extra.append(cell.cell_contents)
                walk(
                    route.original_router,
                    prefix + (getattr(ctx, "prefix", "") or ""),
                    inherited + extra,
                )
            elif isinstance(route, APIRoute) and prefix + route.path == path:
                roles.extend(inherited)
                collect(route.dependant)

    walk(app.router, "", [])
    return roles


def test_every_admin_route_is_restricted_to_privileged_roles() -> None:
    admin_paths = sorted(
        {p for _, p, _ in _routes() if p.startswith(("/admin", "/notarization/admin"))}
    )
    assert len(admin_paths) > 10
    for path in admin_paths:
        role_sets = _guard_roles(path)
        assert role_sets, f"{path} has no role guard"
        assert any(r and not ({"user", "lawyer"} & r) for r in role_sets), (path, role_sets)


# ------------------------------------------------------------ request limits ---


async def _call(
    app: Any, headers: list[tuple[bytes, bytes]], chunks: list[bytes]
) -> tuple[int, bytes]:
    sent: list[dict[str, Any]] = []
    queue = list(chunks)

    async def receive() -> dict[str, Any]:
        body = queue.pop(0) if queue else b""
        return {"type": "http.request", "body": body, "more_body": bool(queue)}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/x", "headers": headers}
    await app(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return status, b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")


async def _echo_app(scope: Any, receive: Any, send: Any) -> None:
    total = 0
    while True:
        message = await receive()
        total += len(message.get("body", b""))
        if not message.get("more_body"):
            break
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": str(total).encode()})


def _limited() -> BodySizeLimitMiddleware:
    return BodySizeLimitMiddleware(_echo_app, max_body_bytes=100, max_upload_bytes=1000)


def test_declared_oversized_body_is_refused_before_reading() -> None:
    status, body = asyncio.run(_call(_limited(), [(b"content-length", b"101")], [b"x" * 101]))
    assert status == 413 and json.loads(body)["error"]["code"] == "payload_too_large"


def test_streamed_body_that_exceeds_the_limit_is_cut_off_even_without_content_length() -> None:
    status, _ = asyncio.run(_call(_limited(), [], [b"x" * 60, b"x" * 60]))
    assert status == 413


def test_body_within_limit_passes_and_multipart_gets_the_upload_limit() -> None:
    assert asyncio.run(_call(_limited(), [(b"content-length", b"100")], [b"x" * 100]))[0] == 200
    big = [(b"content-type", b"multipart/form-data; boundary=x"), (b"content-length", b"900")]
    assert asyncio.run(_call(_limited(), big, [b"x" * 900]))[0] == 200


def test_expensive_endpoints_have_their_own_tighter_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core import middleware

    monkeypatch.setattr(middleware, "_local_counter", middleware._LocalWindowCounter())
    client = _client(monkeypatch, expensive_rate_limit_per_minute=3, rate_limit_per_minute=1000)
    statuses = [client.post("/chat", json={"question": ""}).status_code for _ in range(6)]
    assert statuses[:3].count(429) == 0 and all(s == 429 for s in statuses[3:])
    # non-expensive routes keep the general allowance
    assert client.get("/").status_code == 200


# ------------------------------------------------------------- log hygiene ---


def test_secrets_are_redacted_from_every_log_field(monkeypatch: pytest.MonkeyPatch) -> None:
    event = {
        "event": "x",
        "error": "POST https://h/y?key=AIzaSyA1234567890abcdefghijk failed",
        "authorization": "Bearer abcdefghijklmnop",
        "gemini_api_key": "AIzaSyA1234567890abcdefghijk",
        "detail": "token sk-abcdefghijklmnopqrstuv",
        "n": 3,
    }
    out = redact_log_event(None, "info", dict(event))
    dumped = json.dumps(out)
    assert "AIza" not in dumped and "abcdefghijklmnop" not in dumped and "sk-abcdef" not in dumped
    assert out["authorization"] == "[REDACTED]" and out["gemini_api_key"] == "[REDACTED]"
    assert out["n"] == 3 and out["event"] == "x"


def test_user_question_text_is_hashed_in_production_and_visible_in_development(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.core.config import settings

    question = "My husband beats me, what can I do about BNS section 85?"
    monkeypatch.setattr(settings, "environment", "production")
    hidden = redact_log_event(
        None, "info", {"event": "e", "question": question, "intent": "Domestic"}
    )
    assert question not in json.dumps(hidden) and hidden["question"].startswith("<redacted len=")
    assert hidden["intent"] == "Domestic"
    same = redact_log_event(None, "info", {"event": "e", "question": question})
    assert same["question"] == hidden["question"]  # stable hash -> correlatable
    monkeypatch.setattr(settings, "environment", "development")
    assert (
        redact_log_event(None, "info", {"event": "e", "question": question})["question"] == question
    )
    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "log_query_text_mode", "on")
    assert (
        redact_log_event(None, "info", {"event": "e", "question": question})["question"] == question
    )


def test_tracebacks_are_scrubbed_but_keep_their_formatting() -> None:
    trace = (
        'Traceback (most recent call last):\n  File "x.py", line 1\n'
        "httpx.HTTPStatusError: 429 for https://h/y?key=AIzaSyA1234567890abcdefghijk&alt=sse"
    )
    out = redact_log_event(None, "error", {"event": "boom", "exception": trace})
    assert "AIza" not in out["exception"] and "[REDACTED]" in out["exception"]
    assert out["exception"].count("\n") == 2  # not collapsed or truncated


def test_the_configured_pipeline_renders_redacted_json_end_to_end() -> None:
    """Runs the REAL `configure_logging()` in a clean interpreter, in production
    mode, and checks the bytes that would reach the log shipper."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import structlog\n"
        "from app.core.logger import configure_logging\n"
        "configure_logging()\n"
        "log = structlog.get_logger('t')\n"
        "log.warning('probe', question='My landlord threatens me, what are my rights?',"
        " error='POST https://h/y?key=AIzaSyA1234567890abcdefghijk failed', api_key='zzz', route='/chat')\n"
        "try:\n    raise RuntimeError('token sk-abcdefghijklmnopqrstuv')\n"
        "except RuntimeError:\n    log.error('failed', exc_info=True)\n"
    )
    env = {
        **os.environ,
        "ENVIRONMENT": "production",
        "JWT_SECRET_KEY": "j" * 48,
        "SECRETS_ENCRYPTION_KEY": "e" * 48,
        "API_CORS_ORIGINS": '["https://app.example.in"]',
        "MONGODB_URI": "mongodb://svc:pw@mongo.internal:27017/legal",
        "VECTOR_SEARCH_BACKEND": "atlas",
        "REQUIRE_AUTHENTICATION": "true",
        "LLM_DAILY_TOKEN_BUDGET": "1000000",
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
    }
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output[-600:]
    assert "landlord" not in output and "<redacted len=" in output
    assert "AIza" not in output and "sk-abcdef" not in output and '"api_key": "zzz"' not in output
    assert '"route": "/chat"' in output  # non-sensitive fields survive
