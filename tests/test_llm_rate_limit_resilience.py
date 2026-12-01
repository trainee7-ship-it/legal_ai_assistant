"""Provider throttling: bounded retries, Retry-After, cooldown, safe fallback.

Everything here is deterministic: fake providers, a fake clock, a recorded
(not real) sleep and a seeded RNG. No network, no real waiting.
"""

import asyncio
import random
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import httpx
import pytest

from app.llm.base import ChatMessage, LLMProvider, LLMResponse
from app.llm.deadline import deadline
from app.llm.gemini import GeminiProvider
from app.llm.http_provider import OpenAICompatibleProvider
from app.llm.resilience import (
    BACKOFF_CAP_SECONDS,
    MAX_RETRY_AFTER_SECONDS,
    PERMANENT_COOLDOWN_SECONDS,
    BreakerRegistry,
    CircuitBreaker,
    backoff_delay,
    parse_retry_after,
    sanitize_error_text,
)
from app.llm.resilient import ResilientLLMProvider
from app.observability.metrics import metrics
from app.schemas.common import RetrievedChunk

MSG = [ChatMessage(role="user", content="q")]


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class Scripted(LLMProvider):
    """Returns the scripted responses in order (the last one repeats)."""

    def __init__(self, name: str, script: list[Any]) -> None:
        self.provider_name = name
        self.model = f"{name}-model"
        self.script = list(script)
        self.calls = 0

    async def chat(self, messages: list[ChatMessage], temperature: float = 0.1) -> LLMResponse:
        item = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(item, BaseException):
            raise item
        return item

    async def stream(self, *a: object, **k: object):  # type: ignore[override]
        yield ""

    async def health(self) -> bool:
        return True


def ok(name: str, text: str = "answer") -> LLMResponse:
    return LLMResponse(content=text, model="m", provider=name)


def err(
    name: str, kind: str, retry_after: float | None = None, text: str = "provider down"
) -> LLMResponse:
    return LLMResponse(
        content=text,
        model="m",
        provider=name,
        error=text,
        error_kind=kind,
        retry_after_seconds=retry_after,
    )


class Harness:
    def __init__(self) -> None:
        self.clock = Clock()
        self.registry = BreakerRegistry(self.clock)
        self.sleeps: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.clock.advance(seconds)

    def build(
        self, primary: Scripted, *fallbacks: Scripted, attempts: int = 3
    ) -> ResilientLLMProvider:
        return ResilientLLMProvider(
            primary,
            list(fallbacks),
            max_attempts=attempts,
            initial_backoff_seconds=1.0,
            breaker_registry=self.registry,
            sleep=self.sleep,
            rng=random.Random(7),
        )


def run(provider: ResilientLLMProvider) -> LLMResponse:
    return asyncio.run(provider.chat(MSG))


# ------------------------------------------------------------- primitives ---


def test_parse_retry_after_seconds_date_and_garbage() -> None:
    assert parse_retry_after("7") == 7.0
    assert parse_retry_after(" 2.5 ") == 2.5
    assert parse_retry_after("-3") == 0.0
    assert parse_retry_after("nan") is None
    assert parse_retry_after("soon") is None
    assert parse_retry_after(None) is None
    assert parse_retry_after("999999") == MAX_RETRY_AFTER_SECONDS  # clamped
    now = datetime(2026, 10, 8, 12, 0, 0, tzinfo=UTC)
    assert (
        parse_retry_after(format_datetime(now + timedelta(seconds=42), usegmt=True), now=now)
        == 42.0
    )
    assert (
        parse_retry_after(format_datetime(now - timedelta(seconds=42), usegmt=True), now=now) == 0.0
    )


def test_backoff_is_bounded_jittered_and_never_below_retry_after() -> None:
    rng = random.Random(1)
    delays = [backoff_delay(a, base_seconds=1.0, rng=rng) for a in range(10)]
    assert all(0.5 <= d <= BACKOFF_CAP_SECONDS for d in delays)
    assert len({round(d, 6) for d in delays[5:]}) > 1  # jitter, not a fixed value
    assert backoff_delay(0, base_seconds=1.0, retry_after=6.0, rng=rng) >= 6.0


@pytest.mark.parametrize(
    "raw",
    [
        "GET https://generativelanguage.googleapis.com/v1/models/x:generateContent?key=AIzaSyA1234567890abcdefghijk&alt=sse failed",
        "Authorization: Bearer sk-abcdefghijklmnop1234567890",
        "x-goog-api-key: AQ.Ab8RN6Iv1234567890abcdefghijklmno",
        "token gsk_abcdefghijklmnopqrstuv leaked",
    ],
)
def test_sanitize_error_text_removes_credentials(raw: str) -> None:
    cleaned = sanitize_error_text(raw)
    for secret in ("AIzaSy", "sk-abcdef", "AQ.Ab8", "gsk_abcdef"):
        assert secret not in cleaned
    assert "[REDACTED]" in cleaned


def test_circuit_breaker_lifecycle_with_single_probe() -> None:
    clock = Clock()
    b = CircuitBreaker("p", clock=clock)
    assert b.state() == "closed" and b.allow()
    b.record_failure("rate_limit", 10.0)
    assert b.state() == "open" and not b.allow()
    clock.advance(9.9)
    assert not b.allow()
    clock.advance(0.2)
    assert b.state() == "half_open"
    assert b.allow() is True  # the one probe
    assert b.allow() is False  # everyone else keeps skipping
    b.record_failure("timeout")  # failed probe re-opens immediately
    assert b.state() == "open"
    clock.advance(21)
    assert b.allow() is True
    b.record_success()
    assert b.state() == "closed" and b.allow() and b.allow()


def test_transient_failures_open_only_after_threshold_and_permanent_opens_long() -> None:
    clock = Clock()
    b = CircuitBreaker("p", clock=clock)
    b.record_failure("timeout")
    b.record_failure("http_error")
    assert b.state() == "closed"
    b.record_success()  # resets the streak
    b.record_failure("timeout")
    b.record_failure("timeout")
    assert b.state() == "closed"
    b.record_failure("timeout")
    assert b.state() == "open"
    p = CircuitBreaker("q", clock=clock)
    p.record_failure("auth")
    assert p.cooldown_remaining() == PERMANENT_COOLDOWN_SECONDS
    n = CircuitBreaker("r", clock=clock)
    n.record_failure("deadline_exhausted")  # says nothing about provider health
    assert n.state() == "closed"


# --------------------------------------------------- resilient scenarios ---


def test_429_with_short_retry_after_waits_at_least_that_long_then_succeeds() -> None:
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "rate_limit", retry_after=2.0), ok("gemini")])
    response = run(h.build(primary))
    assert response.content == "answer" and primary.calls == 2
    assert len(h.sleeps) == 1 and h.sleeps[0] >= 2.0


def test_429_with_a_long_retry_after_fails_over_without_sleeping() -> None:
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "rate_limit", retry_after=120.0)])
    backup = Scripted("groq", [ok("groq", "from backup")])
    response = run(h.build(primary, backup))
    assert response.content == "from backup"
    assert primary.calls == 1 and h.sleeps == []  # not hammered
    assert h.registry.get("gemini").state() == "open"


def test_429_without_a_hint_gets_exactly_one_jittered_retry_then_fails_over() -> None:
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "rate_limit")])
    backup = Scripted("groq", [ok("groq", "from backup")])
    response = run(h.build(primary, backup, attempts=3))
    assert response.content == "from backup"
    assert primary.calls == 2 and len(h.sleeps) == 1  # bounded: 1 retry, not 3
    assert h.registry.get("gemini").state() == "open"


def test_same_named_providers_do_not_share_a_breaker() -> None:
    """A primary and a backup of the same vendor report the same provider_name;
    the primary's rate limit must not silence its own backup."""
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "rate_limit", retry_after=60.0)])
    backup = Scripted("gemini", [ok("gemini", "from backup")])
    assert run(h.build(primary, backup)).content == "from backup"
    assert backup.calls == 1


def test_timeout_and_503_are_retried_with_backoff_then_succeed() -> None:
    for kind in ("timeout", "http_error"):
        h = Harness()
        primary = Scripted("gemini", [err("gemini", kind), err("gemini", kind), ok("gemini")])
        response = run(h.build(primary))
        assert response.content == "answer" and primary.calls == 3
        assert len(h.sleeps) == 2 and h.sleeps[1] >= h.sleeps[0] * 0.5  # grows (within jitter)


def test_invalid_empty_response_is_not_returned_as_success() -> None:
    h = Harness()
    primary = Scripted("gemini", [ok("gemini", "   "), ok("gemini", "   "), ok("gemini", "   ")])
    backup = Scripted("groq", [ok("groq", "real answer")])
    response = run(h.build(primary, backup))
    assert response.content == "real answer"


def test_only_inline_reasoning_is_not_an_answer() -> None:
    h = Harness()
    only_think = ok("gemini", "<think>secret chain of thought</think>")
    response = run(h.build(Scripted("gemini", [only_think]), attempts=1))
    assert response.error and "secret chain of thought" not in response.content


def test_exhausted_retry_budget_returns_real_error_not_invented_content() -> None:
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "timeout", text="timed out")])
    backup = Scripted("groq", [err("groq", "provider_error", text="boom")])
    response = run(h.build(primary, backup, attempts=3))
    assert response.error and response.error_kind in {"provider_error", "timeout"}
    assert primary.calls == 3 and backup.calls == 1  # bounded: 3 + 1, never more
    assert response.content == response.error  # error text only, no fabricated answer


def test_permanent_auth_error_is_not_retried_and_provider_goes_on_long_cooldown() -> None:
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "auth", text="API key was rejected")])
    backup = Scripted("groq", [ok("groq")])
    run(h.build(primary, backup))
    assert primary.calls == 1 and h.sleeps == []
    assert h.registry.get("gemini").cooldown_remaining() == PERMANENT_COOLDOWN_SECONDS


def test_cooled_down_provider_is_skipped_without_a_call_and_recovers_after_cooldown() -> None:
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "rate_limit", retry_after=30.0), ok("gemini")])
    backup = Scripted("groq", [ok("groq", "backup")])
    resilient = h.build(primary, backup)
    assert run(resilient).content == "backup" and primary.calls == 1
    before = metrics.counters.get("llm.provider_skipped_cooldown", 0)
    assert run(resilient).content == "backup" and primary.calls == 1  # skipped, no network call
    assert metrics.counters.get("llm.provider_skipped_cooldown", 0) == before + 1
    h.clock.advance(31)  # cooldown over: one probe goes through and succeeds
    assert run(resilient).content == "answer" and primary.calls == 2
    assert h.registry.get("gemini").state() == "closed"
    assert run(resilient).content == "answer" and primary.calls == 3


def test_all_providers_cooling_down_returns_quickly_with_the_real_reason() -> None:
    h = Harness()
    a = Scripted("gemini", [err("gemini", "rate_limit", retry_after=60.0)])
    b = Scripted("openrouter", [err("openrouter", "rate_limit", retry_after=60.0)])
    resilient = h.build(a, b)
    run(resilient)
    calls = (a.calls, b.calls)
    response = run(resilient)
    assert (a.calls, b.calls) == calls  # zero provider calls while everything cools down
    assert response.error and response.error_kind == "rate_limit"
    assert "temporarily unavailable" in response.content


def test_concurrent_requests_do_not_stampede_a_throttled_provider() -> None:
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "rate_limit", retry_after=60.0)])
    backup = Scripted("groq", [ok("groq", "backup")])
    resilient = h.build(primary, backup)

    async def burst() -> list[LLMResponse]:
        return await asyncio.gather(*(resilient.chat(MSG) for _ in range(50)))

    results = asyncio.run(burst())
    assert all(r.content == "backup" for r in results)
    # asyncio is single-threaded and the fake provider never yields, so the
    # first request opens the breaker before the rest start: exactly one call.
    assert primary.calls == 1
    assert backup.calls == 50


def test_half_open_allows_exactly_one_probe_under_concurrency() -> None:
    h = Harness()
    gate = asyncio.Event

    class Slow(Scripted):
        async def chat(self, messages: list[ChatMessage], temperature: float = 0.1) -> LLMResponse:
            self.calls += 1
            await asyncio.sleep(0)  # yield so concurrent requests interleave
            return ok(self.provider_name)

    primary = Slow("gemini", [])
    backup = Scripted("groq", [ok("groq", "backup")])
    resilient = h.build(primary, backup)
    h.registry.get("gemini").record_failure("rate_limit", 5.0)
    h.clock.advance(6)  # half-open

    async def burst() -> list[LLMResponse]:
        return await asyncio.gather(*(resilient.chat(MSG) for _ in range(20)))

    results = asyncio.run(burst())
    assert primary.calls == 1  # one probe
    assert sum(r.content == "answer" for r in results) == 1
    assert sum(r.content == "backup" for r in results) == 19
    assert gate  # (keeps linters quiet about the unused Event alias)


def test_deadline_budget_blocks_retry_sleeps_and_new_attempts() -> None:
    h = Harness()
    primary = Scripted("gemini", [err("gemini", "timeout")])
    with deadline(5.4):  # <= backoff + MIN_VIABLE_CALL_SECONDS -> no retry sleep
        response = run(h.build(primary))
    assert primary.calls == 1 and h.sleeps == [] and response.error


def test_a_raising_provider_cannot_leak_its_message_or_secret() -> None:
    h = Harness()
    secret_exc = RuntimeError("POST https://x/y?key=AIzaSyA1234567890abcdefghijk -> boom")
    response = run(h.build(Scripted("gemini", [secret_exc]), attempts=1))
    assert response.error
    assert "AIza" not in response.content and "AIza" not in (response.error or "")
    assert "boom" not in response.content


def test_failure_modes_are_counted_by_bounded_kind() -> None:
    before = dict(metrics.counters)
    h = Harness()
    run(h.build(Scripted("gemini", [err("gemini", "rate_limit", 99.0)]), Scripted("g", [ok("g")])))
    assert metrics.counters["llm.error.rate_limit"] == before.get("llm.error.rate_limit", 0) + 1
    assert metrics.counters["llm.rate_limited"] == before.get("llm.rate_limited", 0) + 1
    assert (
        metrics.counters["llm.served_by_fallback_provider"]
        == before.get("llm.served_by_fallback_provider", 0) + 1
    )
    odd = Scripted("gemini", [err("gemini", "totally-new-kind-" + "x" * 40)])
    run(Harness().build(odd, attempts=1))
    assert not any(name.startswith("llm.error.totally") for name in metrics.counters)  # bounded


# ------------------------------------------------ provider-level behaviour ---


def _gemini(handler: Any, **kw: Any) -> GeminiProvider:
    return GeminiProvider(
        api_key="AIzaSyTESTKEY1234567890abcdef",
        transport=httpx.MockTransport(handler),
        **kw,
    )


def test_gemini_sends_key_in_header_never_in_the_url() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "hi"}]}}]})

    response = asyncio.run(_gemini(handler).chat(MSG))
    assert response.content == "hi"
    assert "key=" not in str(seen[0].url) and "AIza" not in str(seen[0].url)
    assert seen[0].headers["x-goog-api-key"].startswith("AIza")


def test_gemini_429_retry_after_header_is_surfaced_and_long_hints_skip_in_call_retries() -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(429, headers={"Retry-After": "45"}, json={"error": {}})

    response = asyncio.run(_gemini(handler, max_retries=3).chat(MSG))
    assert response.error_kind == "rate_limit" and response.retry_after_seconds == 45.0
    assert len(calls) == 1  # did not hammer a key told to wait 45s
    assert "AIza" not in response.content


def test_openai_compatible_provider_classifies_429_with_retry_after_and_hides_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"retry-after": "9"}, json={})

    provider = OpenAICompatibleProvider(
        "openrouter", "https://x.test/api/v1", "sk-secret-key-1234567890", "m"
    )
    original = httpx.AsyncClient

    class Patched(original):  # type: ignore[misc, valid-type]
        def __init__(self, *a: Any, **k: Any) -> None:
            super().__init__(*a, transport=httpx.MockTransport(handler), **k)

    import app.llm.http_provider as module

    module.httpx.AsyncClient = Patched  # type: ignore[misc]
    try:
        response = asyncio.run(provider.chat(MSG))
    finally:
        module.httpx.AsyncClient = original  # type: ignore[misc]
    assert response.error_kind == "rate_limit" and response.retry_after_seconds == 9.0
    assert "sk-secret" not in response.content


def test_missing_key_is_a_permanent_configuration_error_not_an_empty_success() -> None:
    response = asyncio.run(OpenAICompatibleProvider("groq", "https://x.test", "", "m").chat(MSG))
    assert response.error and response.error_kind == "not_configured"


# --------------------------------- chat-level degraded (extractive) mode ---


def _chunk(chunk_id: str, act: str, doc: str, text: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        metadata={
            "source_document": doc,
            "act_name": act,
            "section_number": "1",
            "verification_status": "verified",
            "review_status": "approved",
            "document_status": "active",
        },
    )


def test_degraded_answer_lists_only_the_given_verified_provisions_and_never_dumps_their_text() -> (
    None
):
    """When no plain-language explanation could be produced the user gets a short message in
    their own language plus the relevant provisions by name (with verification status) --
    never the statute text pasted back at them, and never anything from another statute."""
    from app.core.constants import no_verified_context_message
    from app.services.chat_service import _EXTRACTIVE_ANSWER_MARKER, ChatService

    service = ChatService()
    text = "1. (1) This Act may be called the Bharatiya Nagarik Suraksha Sanhita, 2023."
    bnss = _chunk(
        "1", "Bharatiya Nagarik Suraksha Sanhita, 2023", "BNSS_2023_Official_Gazette.pdf", text
    )
    same_provision = _chunk(
        "3",
        "Bharatiya Nagarik Suraksha Sanhita, 2023",
        "BNSS_2023_Official_Gazette.pdf",
        text + " More.",
    )
    answer = service._extractive_kb_answer([bnss, same_provision], "english")
    assert "BNSS_2023_Official_Gazette.pdf" in answer  # citation retained
    assert f"{_EXTRACTIVE_ANSWER_MARKER}verified)" in answer  # verification status retained
    assert "This Act may be called" not in answer  # the statute text is NOT pasted back
    assert "Nyaya" not in answer  # nothing from another statute can appear
    assert answer.count("BNSS_2023_Official_Gazette.pdf") == 1  # one provision, listed once
    assert (
        "retrieved text" not in answer.lower() and "knowledge base provision" not in answer.lower()
    )
    assert "Retry" in answer  # tells the user what to do next
    # no usable text -> a refusal, never a conclusion
    empty = _chunk("2", "BNSS", "BNSS_2023_Official_Gazette.pdf", "   ")
    assert service._extractive_kb_answer([empty], "english") == no_verified_context_message(
        "english"
    )


def test_degraded_answer_speaks_the_users_language() -> None:
    from app.services.chat_service import ChatService

    service = ChatService()
    chunk = _chunk("1", "BNSS", "BNSS_2023_Official_Gazette.pdf", "Operative text of section one.")
    english = service._extractive_kb_answer([chunk], "english")
    hinglish = service._extractive_kb_answer([chunk], "hinglish")
    hindi = service._extractive_kb_answer([chunk], "hindi")
    assert "plain-language explanation" in english
    assert "Abhi main aapke sawaal" in hinglish and "Retry" in hinglish
    assert "प्रश्न" in hindi and "Retry" in hindi
    for text in (english, hinglish, hindi):
        assert "Operative text of section one" not in text
        assert "Saaransh" not in text and "retrieved text mein" not in text
    # a language without a translation falls back to English rather than failing
    assert "plain-language explanation" in service._extractive_kb_answer([chunk], "tamil")


def test_extractive_fallback_requires_strong_grounding_else_refuses() -> None:
    from app.services.chat_service import ChatService

    service = ChatService()
    weak = [_chunk("1", "Some Act", "x.pdf", "tangential text", score=0.01)]
    assert service._has_strong_grounding(weak) is False  # -> insufficient-evidence path, no quote


def test_degraded_answers_are_cached_only_briefly_and_never_cross_statutes() -> None:
    """A provider outage must not (a) make a degraded answer sticky for 24h-7d
    or (b) let fallback pull in another statute's cached text."""
    from app.cache.response_cache import DEGRADED_ANSWER_TTL_SECONDS, FAQ_TTL_SECONDS

    assert DEGRADED_ANSWER_TTL_SECONDS < FAQ_TTL_SECONDS
    # (b) is enforced by tests/test_cache_statute_isolation.py (scope + source
    # validation run on every cache read, including the one before generation).


def test_user_facing_confidence_reason_hides_provider_details() -> None:
    import inspect

    from app.services import chat_service

    source = inspect.getsource(chat_service)
    assert "timeout, rate limit, or provider error" not in source
    assert "chat_degraded_mode" in source  # the real cause goes to telemetry instead
