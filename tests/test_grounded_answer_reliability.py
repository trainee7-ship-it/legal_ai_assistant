"""QA pass 2026-09-28: required invariant -- if at least one approved,
relevant, source-verified KB chunk passes the strong-grounding threshold, the
final `/chat` response must never route to General Legal Knowledge (or a bare
"no verified context" decline) merely because the LLM refused, timed out, was
rate-limited, or produced an answer that failed the grounding/quality gate.

Confirmed live before this fix (`KB_RETRIEVAL_FIX_REPORT_20260928.md`): server
logs showed `top_score` 0.68-1.0 (well above `_has_strong_grounding`'s 0.30
bar) immediately followed by `llm_refusal_retry_triggered` or
`answer_quality_rejected`, and the FINAL answer shown to the user was still
General Legal Knowledge or a bare "not in the Knowledge Base" decline -- the
KB had the right, verified answer the whole time.

Uses the same `ChatService(...)`-with-mocked-I/O harness pattern already
established in `tests/test_legal_answer_correctness.py`.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.core.constants import NO_VERIFIED_CONTEXT_MESSAGES
from app.llm.base import LLMResponse
from app.schemas.chat import ChatRequest
from app.schemas.common import RetrievedChunk
from app.services.chat_service import (
    _EXTRACTIVE_ANSWER_MARKER,
    _STRONG_GROUNDING_RETRY_SCORE,
    ChatService,
)

_REFUSAL_TEXT = NO_VERIFIED_CONTEXT_MESSAGES["hindi"]

_GROUNDED_ANSWER = (
    "Under Section 138 of the Negotiable Instruments Act, 1881, dishonour of a cheque for insufficiency "
    "of funds is an offence, punishable with imprisonment up to two years, a fine up to twice the cheque "
    "amount, or both, subject to the notice and payment conditions in the proviso."
)


class _SequentialLLM:
    """Returns each of `responses` in order, one per `chat()` call, then
    repeats the last one for any call beyond the list -- so a test can name
    exactly what the first attempt and the one bounded retry each produce."""

    provider_name = "stub"
    model = "stub-model"

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = responses
        self.calls: list[Any] = []

    async def chat(self, messages: list[Any], temperature: float = 0.1) -> LLMResponse:
        index = min(len(self.calls), len(self._responses) - 1)
        self.calls.append((messages, temperature))
        return self._responses[index].model_copy()


def _ok(content: str = _GROUNDED_ANSWER) -> LLMResponse:
    return LLMResponse(content=content, model="m", provider="stub")


def _refusal() -> LLMResponse:
    return LLMResponse(content=_REFUSAL_TEXT, model="m", provider="stub")


def _provider_error(kind: str) -> LLMResponse:
    return LLMResponse(
        content=f"provider failure ({kind})",
        model="m",
        provider="stub",
        error=f"simulated {kind} failure",
        error_kind=kind,
    )


def _unsupported_claim() -> LLMResponse:
    # Cites a section number that appears NOWHERE in the retrieved chunk,
    # naming the SAME Act so `validate_grounding`'s Act-scoped section check
    # actually engages (an answer naming no Act at all falls back to the
    # unfiltered pool, which this is specifically testing past).
    return LLMResponse(
        content=(
            "Under Section 999 of the Negotiable Instruments Act, 1881, the drawer must pay within 90 days "
            "of demand or face permanent disqualification from holding a bank account."
        ),
        model="m",
        provider="stub",
    )


def _strong_chunk(chunk_id: str = "ni-138", score: float = 0.7) -> RetrievedChunk:
    assert score >= _STRONG_GROUNDING_RETRY_SCORE
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=(
            "138. Dishonour of cheque for insufficiency, etc., of funds in the account.—Where any cheque "
            "drawn by a person is returned by the bank unpaid, such person shall be punished with "
            "imprisonment for a term which may extend to two years, or with fine which may extend to twice "
            "the amount of the cheque, or with both."
        ),
        score=score,
        metadata={
            "act_name": "Negotiable Instruments Act",
            "section_number": "138",
            "source_document": "Negotiable_Instruments_Act_1881_Complete_Act.pdf",
            "review_status": "approved",
            "verification_status": "verified",
        },
    )


def _weak_chunk(chunk_id: str = "weak-1") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="A loosely related passage that barely mentions the topic.",
        score=0.05,
        metadata={
            "act_name": "Some Unrelated Act",
            "section_number": "1",
            "source_document": "unrelated.pdf",
            "review_status": "approved",
            "verification_status": "verified",
        },
    )


def _service(llm: Any, chunks: list[RetrievedChunk]) -> ChatService:
    """A real `ChatService` with only I/O and the model replaced -- mirrors
    `tests/test_legal_answer_correctness.py`'s `_service` helper."""
    memory: dict[str, Any] = {}
    service = ChatService()
    service.prompt_scanner.scan = lambda text: (False, [])

    async def _load(session_id: str) -> dict[str, Any]:
        return memory

    async def _append(session_id: str, role: str, content: str) -> dict[str, Any]:
        memory.setdefault("messages", []).append({"role": role, "content": content})
        return memory

    async def _update(session_id: str, **values: Any) -> dict[str, Any]:
        memory.update(values)
        return memory

    service.memory.load = _load
    service.memory.append = _append
    service.memory.update = _update
    service.memory.summarize_if_needed = AsyncMock(return_value=memory)
    service.memory.append_intent_event = AsyncMock(return_value=memory)
    service.history.insert = AsyncMock(return_value="history-id")
    service.query_log.insert = AsyncMock(return_value="query-log-id")
    service.intent_events.insert = AsyncMock(return_value="intent-event-id")
    service.response_cache.lookup = AsyncMock(return_value=(None, "miss"))
    service.response_cache.store = AsyncMock(return_value=None)
    service.retriever.retrieve = AsyncMock(return_value=("", list(chunks)))
    service.reranker.rerank = AsyncMock(return_value=list(chunks))
    service.llm = llm
    return service


_QUESTION = "Security cheque misuse ho to kya defence/remedy hai?"


def _ask(llm: Any, chunks: list[RetrievedChunk]):
    service = _service(llm, chunks)
    return asyncio.run(service.answer(ChatRequest(question=_QUESTION, session_id="s-reliability")))


# ---------------------------------------------------------------------------
# 1. strong context + first refusal + retry success
# ---------------------------------------------------------------------------


def test_strong_context_first_refusal_then_retry_succeeds() -> None:
    response = _ask(_SequentialLLM([_refusal(), _ok()]), [_strong_chunk()])
    assert response.general_knowledge_used is False
    assert response.no_verified_context is False
    assert "138" in response.answer
    assert response.sources


# ---------------------------------------------------------------------------
# 2. strong context + both refusals
# ---------------------------------------------------------------------------


def test_strong_context_both_refusals_returns_extractive_answer_not_gk() -> None:
    response = _ask(_SequentialLLM([_refusal(), _refusal()]), [_strong_chunk()])
    assert response.general_knowledge_used is False
    assert response.no_verified_context is False
    assert _EXTRACTIVE_ANSWER_MARKER in response.answer
    assert "138" in response.answer
    assert response.confidence > 0


# ---------------------------------------------------------------------------
# 3-5. strong context + timeout / 429 / 503
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("error_kind", ["timeout", "rate_limit", "http_error"])
def test_strong_context_provider_failure_returns_extractive_answer_not_gk(error_kind: str) -> None:
    response = _ask(_SequentialLLM([_provider_error(error_kind)]), [_strong_chunk()])
    assert response.general_knowledge_used is False
    assert response.no_verified_context is False
    assert _EXTRACTIVE_ANSWER_MARKER in response.answer
    assert "138" in response.answer


# ---------------------------------------------------------------------------
# 6. partial context (a strong chunk plus an unrelated weak one)
# ---------------------------------------------------------------------------


def test_partial_context_degraded_answer_names_only_the_strong_source_and_asks_for_retry() -> None:
    response = _ask(
        _SequentialLLM([_refusal(), _refusal()]),
        [_strong_chunk(), _weak_chunk()],
    )
    assert response.general_knowledge_used is False
    assert _EXTRACTIVE_ANSWER_MARKER in response.answer
    # The question above is Hinglish: the message is in Hinglish and says what to do next.
    assert "Retry" in response.answer
    assert "Abhi main aapke sawaal" in response.answer
    # The statute text is not dumped back at the user, and the weak/tangential
    # chunk is never presented as a source.
    assert "insufficiency of funds" not in response.answer
    assert "tangential" not in response.answer.lower()


# ---------------------------------------------------------------------------
# 7. no context -- must be completely unaffected by this change
# ---------------------------------------------------------------------------


def test_no_context_still_falls_through_to_existing_behavior() -> None:
    response = _ask(_SequentialLLM([_ok()]), [])
    assert response.no_verified_context is True
    assert _EXTRACTIVE_ANSWER_MARKER not in response.answer


# ---------------------------------------------------------------------------
# 8. unsupported claims removed, not laundered through as fact
# ---------------------------------------------------------------------------


def test_unsupported_claim_triggers_extractive_answer_not_fabrication() -> None:
    response = _ask(_SequentialLLM([_unsupported_claim(), _unsupported_claim()]), [_strong_chunk()])
    assert response.general_knowledge_used is False
    assert response.no_verified_context is False
    assert "999" not in response.answer
    assert "90 days" not in response.answer
    assert _EXTRACTIVE_ANSWER_MARKER in response.answer


# ---------------------------------------------------------------------------
# 9. verified context never ends in GK -- the invariant, stated directly,
# across every failure mode this file covers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "llm",
    [
        _SequentialLLM([_refusal(), _refusal()]),
        _SequentialLLM([_provider_error("timeout")]),
        _SequentialLLM([_provider_error("rate_limit")]),
        _SequentialLLM([_provider_error("http_error")]),
        _SequentialLLM([_unsupported_claim(), _unsupported_claim()]),
    ],
)
def test_strong_grounding_never_produces_general_knowledge_used(llm: Any) -> None:
    response = _ask(llm, [_strong_chunk()])
    assert response.general_knowledge_used is False, response.answer


# ---------------------------------------------------------------------------
# 10. citations retained in the extractive fallback
# ---------------------------------------------------------------------------


def test_extractive_fallback_preserves_act_section_and_verification_status() -> None:
    response = _ask(_SequentialLLM([_refusal(), _refusal()]), [_strong_chunk()])
    assert response.sources, "citations must still be populated from the retrieved chunk"
    source = response.sources[0]
    assert source.act_name == "Negotiable Instruments Act"
    assert source.section == "138"
    assert "verification status" in response.answer.lower()
    assert "verified" in response.answer.lower()


# ---------------------------------------------------------------------------
# 11. request completes promptly (no hang) even when the provider always errors
# ---------------------------------------------------------------------------


def test_strong_context_provider_failure_completes_quickly() -> None:
    import time

    started = time.perf_counter()
    _ask(
        _SequentialLLM([_provider_error("timeout"), _provider_error("timeout")]), [_strong_chunk()]
    )
    # The stub LLM returns instantly (no real network/sleep involved) -- this
    # is a hang/deadlock guard, not a latency benchmark against real Gemini.
    assert time.perf_counter() - started < 5.0
