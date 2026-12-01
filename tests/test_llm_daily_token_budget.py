"""The app-wide daily token budget: every provider attempt reserves before it is
sent, reconciles with reported usage, and is refused when the budget or its
accounting store cannot cover it."""

import asyncio
import io
import wave
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError as RedisConnectionError

from app.api import voice_router
from app.core.config import settings
from app.core.exceptions import ServiceUnavailableError, install_exception_handlers
from app.core.middleware import TokenBudgetGuardMiddleware
from app.llm import token_budget
from app.llm.base import ChatMessage
from app.llm.gemini import GeminiProvider
from app.llm.http_provider import OpenAICompatibleProvider
from app.llm.ollama import OllamaProvider
from app.llm.resilient import ResilientLLMProvider
from app.services.handwriting_ocr import HandwritingOCR
from tests.usage_test_support import install_fake_redis

MESSAGES = [ChatMessage(role="user", content="synthetic question " * 20)]
PREFIX = "llm-token-budget:"
MAX_OUTPUT = 1000


@pytest.fixture
def redis(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "llm_daily_token_budget", 1_000_000)
    monkeypatch.setattr(settings, "llm_max_tokens", MAX_OUTPUT)
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    return install_fake_redis(monkeypatch)


def _estimate() -> int:
    return token_budget.estimate_chat_tokens([MESSAGES[0].content], MAX_OUTPUT)


def _gemini(handler, **kwargs: Any) -> GeminiProvider:
    kwargs.setdefault("retry_backoff_seconds", (0.0,))
    return GeminiProvider(
        api_key="test-key", model="m", transport=httpx.MockTransport(handler), **kwargs
    )


def _gemini_body(total: int | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}
    if total is not None:
        body["usageMetadata"] = {"totalTokenCount": total}
    return body


def _chat(provider) -> Any:
    return asyncio.run(provider.chat(MESSAGES))


def test_reported_usage_replaces_the_estimate(redis) -> None:
    _chat(_gemini(lambda _: httpx.Response(200, json=_gemini_body(123))))
    assert redis.total(PREFIX) == 123


def test_missing_usage_keeps_the_conservative_estimate(redis) -> None:
    _chat(_gemini(lambda _: httpx.Response(200, json=_gemini_body())))
    assert redis.total(PREFIX) == _estimate()
    assert _estimate() > len(MESSAGES[0].content) // 4 + MAX_OUTPUT


def test_partial_usage_is_not_trusted() -> None:
    assert token_budget.gemini_usage({"usageMetadata": {"promptTokenCount": 5}}) is None
    assert token_budget.openai_usage({"usage": {"prompt_tokens": 5}}) is None
    assert (
        token_budget.gemini_usage(
            {
                "usageMetadata": {
                    "promptTokenCount": 5,
                    "candidatesTokenCount": 7,
                    "thoughtsTokenCount": 100,
                }
            }
        )
        == 112
    )


def test_every_retry_is_accounted(redis) -> None:
    calls = []

    def handler(_: httpx.Request) -> httpx.Response:
        calls.append(1)
        # A 503 may have consumed tokens: the first attempt keeps its estimate.
        return (
            httpx.Response(503) if len(calls) == 1 else httpx.Response(200, json=_gemini_body(100))
        )

    _chat(_gemini(handler))
    assert redis.total(PREFIX) == _estimate() + 100


@pytest.mark.parametrize(
    ("outcome", "charged"),
    [
        (httpx.Response(429, headers={"retry-after": "60"}), False),
        (httpx.Response(401), False),
        (httpx.Response(500), True),
        (httpx.ConnectError("refused"), False),
        (httpx.ReadTimeout("slow"), True),
    ],
)
def test_only_certainly_unbilled_failures_are_refunded(redis, outcome, charged: bool) -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    _chat(_gemini(handler, max_retries=0))
    assert redis.total(PREFIX) == (_estimate() if charged else 0)


def test_a_cancelled_call_keeps_its_estimate(redis) -> None:
    async def handler(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(5)
        return httpx.Response(200, json=_gemini_body(1))

    async def run() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(_gemini(handler).chat(MESSAGES), 0.05)

    asyncio.run(run())
    assert redis.total(PREFIX) == _estimate()


def _openai_compatible(monkeypatch, handler, name: str = "groq") -> OpenAICompatibleProvider:
    from app.llm import http_provider

    real = httpx.AsyncClient
    monkeypatch.setattr(
        http_provider.httpx,
        "AsyncClient",
        # `httpx` is one shared module: keep any explicitly supplied transport.
        lambda **kwargs: real(transport=kwargs.get("transport") or httpx.MockTransport(handler)),
    )
    return OpenAICompatibleProvider(name, "https://provider.invalid/v1", "k", "m")


def test_failover_accounts_both_providers_and_caps_output(redis, monkeypatch) -> None:
    seen: list[bytes] = []

    def backup(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": 50}},
        )

    chain = ResilientLLMProvider(
        _gemini(lambda _: httpx.Response(500), max_retries=0),
        [_openai_compatible(monkeypatch, backup)],
        max_attempts=1,
    )
    assert not _chat(chain).error
    assert redis.total(PREFIX) == _estimate() + 50
    assert f'"max_tokens":{MAX_OUTPUT}'.encode() in seen[0].replace(b" ", b"")


@pytest.mark.parametrize("failure", ["exhausted", "store_down"])
def test_a_refused_call_is_never_sent_retried_or_failed_over(redis, monkeypatch, failure) -> None:
    sent: list[int] = []

    def handler(_: httpx.Request) -> httpx.Response:
        sent.append(1)
        return httpx.Response(200, json=_gemini_body(1))

    if failure == "exhausted":
        monkeypatch.setattr(settings, "llm_daily_token_budget", 10)
    else:
        redis.error = RedisConnectionError("down")
    chain = ResilientLLMProvider(
        _gemini(handler), [_openai_compatible(monkeypatch, handler)], max_attempts=3
    )

    async def run() -> Any:
        with token_budget.track_budget() as budget:
            response = await chain.chat(MESSAGES)
            with pytest.raises(ServiceUnavailableError) as refused:
                budget.raise_if_blocked()
        return response, refused.value

    response, error = asyncio.run(run())
    assert sent == []
    assert response.error == error.message
    assert response.error_kind == (
        "budget_exhausted" if failure == "exhausted" else "accounting_unavailable"
    )
    assert error.code == (
        "daily_token_budget_exhausted" if failure == "exhausted" else "usage_accounting_unavailable"
    )


def test_refusals_from_child_tasks_reach_the_request_tracker(redis, monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_daily_token_budget", 1)

    async def run() -> None:
        with token_budget.track_budget() as outer:
            with token_budget.track_budget():
                await asyncio.gather(token_budget.reserve(100, label="t"), return_exceptions=True)
            assert outer.blocked is not None
        with token_budget.track_budget() as outer:
            with token_budget.track_budget(isolated=True):
                await asyncio.gather(token_budget.reserve(100, label="t"), return_exceptions=True)
            assert outer.blocked is None

    asyncio.run(run())


def test_parallel_calls_cannot_overshoot_the_budget(redis, monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_daily_token_budget", _estimate() * 3)

    async def handler(_: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.02)
        return httpx.Response(200, json=_gemini_body(_estimate()))

    async def run() -> list[Any]:
        provider = _gemini(handler)
        return await asyncio.gather(*(provider.chat(MESSAGES) for _ in range(10)))

    results = asyncio.run(run())
    assert sum(not item.error for item in results) == 3
    assert redis.total(PREFIX) == _estimate() * 3


def test_ollama_is_metered(redis) -> None:
    provider = OllamaProvider(
        base_url="http://ollama.invalid",
        model="m",
        max_tokens=MAX_OUTPUT,
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={"message": {"content": "ok"}, "prompt_eval_count": 4, "eval_count": 6},
            )
        ),
    )
    _chat(provider)
    assert redis.total(PREFIX) == 10


def test_gemini_stream_reconciles_with_the_final_chunk(redis) -> None:
    body = (
        'data: {"candidates":[{"content":{"parts":[{"text":"a"}]}}],'
        '"usageMetadata":{"totalTokenCount":3}}\n\n'
        'data: {"candidates":[{"content":{"parts":[{"text":"b"}]},"finishReason":"STOP"}],'
        '"usageMetadata":{"totalTokenCount":77}}\n\n'
    )

    async def run() -> str:
        provider = _gemini(lambda _: httpx.Response(200, text=body))
        return "".join([piece async for piece in provider.stream(MESSAGES)])

    assert asyncio.run(run()) == "ab"
    assert redis.total(PREFIX) == 77


def _wav(seconds: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(16_000)
        audio.writeframes(b"\0\0" * 16_000 * seconds)
    return buffer.getvalue()


def _patch_voice_http(monkeypatch, handler) -> None:
    real = httpx.AsyncClient
    monkeypatch.setattr(
        voice_router.httpx,
        "AsyncClient",
        lambda **kwargs: real(transport=httpx.MockTransport(handler)),
    )


def test_speech_to_text_and_speech_output_are_metered(redis, monkeypatch) -> None:
    _patch_voice_http(monkeypatch, lambda _: httpx.Response(200, json=_gemini_body(40)))
    asyncio.run(voice_router.gemini_speech_to_text(_wav(2), "audio/wav"))
    assert redis.total(PREFIX) == 40
    asyncio.run(voice_router._post_tts("synthetic sentence"))
    assert redis.total(PREFIX) == 80
    assert voice_router._estimate_audio_tokens(_wav(10)) == 321


def test_voice_calls_stop_when_the_budget_is_gone(redis, monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_daily_token_budget", 1)
    _patch_voice_http(monkeypatch, lambda _: pytest.fail("provider must not be called"))
    with pytest.raises(token_budget.TokenBudgetExceededError):
        asyncio.run(voice_router.gemini_speech_to_text(_wav(1), "audio/wav"))

    async def spoken_extra() -> None:
        with token_budget.track_budget() as budget:
            assert await voice_router.gemini_text_to_speech("synthetic sentence") is None
            # Audio is optional: the text answer must still be delivered.
            assert budget.blocked is None

    asyncio.run(spoken_extra())


def test_ocr_attempts_are_metered(redis, monkeypatch) -> None:
    monkeypatch.setattr(settings, "ocr_enabled", True)
    monkeypatch.setattr(settings, "ocr_external_vision_allowed", True)
    monkeypatch.setattr(settings, "handwriting_ocr_max_attempts", 2)
    monkeypatch.setattr("app.services.handwriting_ocr.asyncio.sleep", _no_sleep)
    calls: list[int] = []

    def handler(_: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(429)
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"finishReason": "STOP", "content": {"parts": [{"text": '{"blocks":[]}'}]}}
                ],
                "usageMetadata": {"totalTokenCount": 900},
            },
        )

    asyncio.run(HandwritingOCR(transport=httpx.MockTransport(handler)).extract(b"png", 1))
    assert redis.total(PREFIX) == 900


async def _no_sleep(_: float) -> None:
    return None


def test_a_route_that_degrades_quietly_still_returns_the_clear_error(redis, monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_daily_token_budget", 1)
    app = FastAPI()
    app.add_middleware(TokenBudgetGuardMiddleware)
    install_exception_handlers(app)

    @app.get("/degrades")
    async def degrades() -> dict[str, str]:
        response = await _gemini(lambda _: httpx.Response(200)).chat(MESSAGES)
        return {"answer": "fallback" if response.error else response.content}

    @app.get("/free")
    async def free() -> dict[str, str]:
        return {"answer": "no model needed"}

    client = TestClient(app)
    refused = client.get("/degrades")
    assert refused.status_code == 503
    assert refused.json()["error"]["code"] == "daily_token_budget_exhausted"
    assert int(refused.headers["retry-after"]) > 0
    assert client.get("/free").status_code == 200


def test_zero_disables_metering_without_touching_redis(redis, monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_daily_token_budget", 0)
    redis.error = RedisConnectionError("down")
    assert not _chat(_gemini(lambda _: httpx.Response(200, json=_gemini_body(5)))).error
