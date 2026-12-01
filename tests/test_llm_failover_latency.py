"""Latency of a failing primary model, and what the user sees when no explanation can be made.

Measured 2026-10-13 against the live keys: the configured Gemini model answered 1 of 3 calls, taking
1.1s (a 503), 18s and 60s, and the OpenRouter free fallback answered 429 every time. With
`LLM_TIMEOUT=45` one hung call used the whole budget before any fallback ran, and the user then got a
dump of raw statute text after 45s. These tests pin the fixes: a bounded primary attempt, model-level
Gemini fallbacks, and degraded answers that are neither quoted dumps nor cached.
"""

from __future__ import annotations

import asyncio
import time
from unittest.mock import AsyncMock

import pytest

from app.core.config import settings
from app.llm.base import ChatMessage, LLMProvider, LLMResponse
from app.llm.factory import LLMFactory
from app.llm.resilience import BreakerRegistry
from app.llm.resilient import ResilientLLMProvider

MESSAGES = [ChatMessage(role="user", content="FIR kya hota hai?")]


class Slow(LLMProvider):
    def __init__(self, name: str, delay: float, *, ok: bool = True) -> None:
        self.provider_name = name
        self.model = f"{name}-model"
        self.delay = delay
        self.ok = ok
        self.calls = 0
        self.cancelled = False

    async def chat(self, messages: list[ChatMessage], temperature: float = 0.1) -> LLMResponse:
        self.calls += 1
        try:
            await asyncio.sleep(self.delay)
        except asyncio.CancelledError:
            self.cancelled = True
            raise
        if not self.ok:
            return LLMResponse(
                content="overloaded",
                model="m",
                provider=self.provider_name,
                error="503 high demand",
                error_kind="unavailable",
            )
        return LLMResponse(
            content=f"answer from {self.provider_name}", model="m", provider=self.provider_name
        )

    async def stream(self, *a: object, **k: object):  # type: ignore[override]
        yield ""

    async def health(self) -> bool:
        return True


def build(primary: LLMProvider, *fallbacks: LLMProvider, cap: float | None) -> ResilientLLMProvider:
    return ResilientLLMProvider(
        primary,
        list(fallbacks),
        max_attempts=1,
        initial_backoff_seconds=0.0,
        primary_attempt_timeout_seconds=cap,
        breaker_registry=BreakerRegistry(time.monotonic),
    )


def run(provider: ResilientLLMProvider) -> tuple[LLMResponse, float]:
    started = time.perf_counter()
    response = asyncio.run(provider.chat(MESSAGES))
    return response, time.perf_counter() - started


def test_a_hung_primary_hands_over_to_the_fallback_within_the_cap() -> None:
    primary, fallback = Slow("hung", 30.0), Slow("healthy", 0.01)
    response, elapsed = run(build(primary, fallback, cap=0.3))
    assert response.error is None and response.provider == "healthy"
    assert elapsed < 2.0  # not 30s, and not an 45s LLM_TIMEOUT
    assert primary.cancelled  # the hung call is cancelled, not left running


def test_a_slow_503_is_cut_off_at_the_cap_not_waited_out() -> None:
    primary, fallback = Slow("overloaded", 20.0, ok=False), Slow("healthy", 0.01)
    response, elapsed = run(build(primary, fallback, cap=0.3))
    assert response.provider == "healthy" and elapsed < 2.0


def test_the_cap_is_not_applied_when_there_is_nowhere_to_fail_over_to() -> None:
    primary = Slow("only", 0.4)
    response, elapsed = run(build(primary, cap=0.05))
    assert response.error is None and response.provider == "only"  # allowed to finish
    assert elapsed >= 0.35


def test_the_cap_never_applies_to_a_fallback() -> None:
    primary, fallback = Slow("hung", 30.0), Slow("slowish", 0.4)
    response, _ = run(build(primary, fallback, cap=0.1))
    assert response.provider == "slowish" and response.error is None


def test_no_cap_means_the_primary_gets_its_full_time() -> None:
    for cap in (None, 0, 0.0):
        primary, fallback = Slow("slow", 0.3), Slow("backup", 0.01)
        response, _ = run(build(primary, fallback, cap=cap))
        assert response.provider == "slow"


def test_a_fast_primary_is_unaffected_by_the_cap() -> None:
    primary, fallback = Slow("fast", 0.01), Slow("backup", 0.01)
    response, _ = run(build(primary, fallback, cap=0.5))
    assert response.provider == "fast" and fallback.calls == 0


def test_default_cap_is_bounded_but_above_healthy_latency() -> None:
    # healthy calls measured 2.5-6s (max 14.6s on long prompts); an overloaded model 18-60s
    assert 15 <= settings.llm_primary_attempt_timeout_seconds <= settings.llm_timeout


# ---------------------------------------------------------------- model-level Gemini fallback


def test_a_gemini_model_can_be_named_as_a_fallback(monkeypatch) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    provider = LLMFactory.create("gemini:gemini-3.1-flash-lite")
    assert provider.provider_name == "gemini" and provider.model == "gemini-3.1-flash-lite"
    assert LLMFactory.create("gemini").model == settings.gemini_model  # plain name unchanged


def test_resilient_chain_uses_a_second_gemini_model_and_passes_the_cap_through(monkeypatch) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(
        settings,
        "llm_fallback_providers",
        "gemini:gemini-3.1-flash-lite, gemini:gemini-3-flash-preview",
    )
    resilient = LLMFactory.create_resilient(attempt_timeout_seconds=12)
    models = [getattr(p, "model", None) for p in resilient._providers]
    assert models[0] == settings.gemini_model
    assert models[1:] == ["gemini-3.1-flash-lite", "gemini-3-flash-preview"]
    assert resilient.primary_attempt_timeout_seconds == 12
    assert (
        len(set(resilient._breaker_keys)) == 3
    )  # a backup model never shares the primary's breaker


# ---------------------------------------------------------------- what the user sees


def _strong_chat_service(llm_result: LLMResponse):
    from tests.test_streaming_parity import _service, _strong_chunk, _with_retrieval

    service = _service()
    _with_retrieval(service, [_strong_chunk()])
    service.llm.chat = AsyncMock(return_value=llm_result)
    return service


@pytest.mark.parametrize(
    "language_question", ["What is the punishment for cheque bounce?", "FIR kya hota hai?"]
)
def test_when_generation_fails_the_user_gets_a_message_not_a_statute_dump_and_nothing_is_cached(
    language_question: str,
) -> None:
    from app.schemas.chat import ChatRequest

    failed = LLMResponse(
        content="overloaded",
        model="m",
        provider="gemini",
        error="503 high demand",
        error_kind="unavailable",
    )
    service = _strong_chat_service(failed)
    response = asyncio.run(service.answer(ChatRequest(question=language_question)))

    answer = response.answer
    assert "dishonour of cheque for insufficiency of funds" not in answer  # no pasted statute text
    assert "Negotiable Instruments Act" in answer  # the provision is still named, with its status
    assert "(verification status: " in answer  # each listed source shows its own status
    assert "Retry" in answer
    for old in ("Knowledge Base provision", "retrieved text mein", "Saaransh"):
        assert old not in answer
    assert response.general_knowledge_used is False
    service.response_cache.store.assert_not_called()  # Retry must not replay the same message


def test_a_successful_answer_is_still_cached() -> None:
    from app.schemas.chat import ChatRequest

    good = LLMResponse(
        content=(
            "Under Section 138 of the Negotiable Instruments Act, dishonour of a cheque for "
            "insufficiency of funds is punishable with imprisonment up to two years, a fine, or both."
        ),
        model="m",
        provider="gemini",
    )
    service = _strong_chat_service(good)
    asyncio.run(service.answer(ChatRequest(question="What is the punishment for cheque bounce?")))
    service.response_cache.store.assert_called_once()
