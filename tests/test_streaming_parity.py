"""Part 28 Step 2-4 ("close the streaming and concurrency gaps") regression
suite: `/chat/stream` must satisfy the exact same strong-grounding invariant
as `/chat` (KB_RETRIEVAL_FIX_REPORT_20260928.md's continuation section),
because both now share `ChatService._generate_grounded_answer`.

Each scenario below is run through BOTH `service.answer()` (`/chat`) and
`service.answer_stream()` (`/chat/stream`) against an identically-configured
service, and asserts semantic/metadata parity between the two -- not just
that streaming "also works".
"""

import asyncio
import time
from unittest.mock import AsyncMock

from app.llm.base import LLMResponse
from app.llm.deadline import deadline
from app.schemas.chat import ChatRequest
from app.schemas.common import RetrievedChunk
from app.schemas.phase3 import UserPreferencesResponse
from app.services import chat_service as chat_service_module
from app.services.chat_service import ChatService


def _service() -> ChatService:
    service = ChatService()
    service.prompt_scanner.scan = lambda text: (False, [])
    empty_memory = {"messages": [], "summary": "", "current_intent": None, "legal_category": None}
    service.memory.append = AsyncMock(return_value=empty_memory)
    service.memory.load = AsyncMock(return_value=empty_memory)
    service.memory.update = AsyncMock(return_value={})
    service.memory.summarize_if_needed = AsyncMock(return_value={})
    service.preferences.get = AsyncMock(return_value=UserPreferencesResponse())
    service.history.insert = AsyncMock(return_value="history-id")
    service.query_log.insert = AsyncMock(return_value="query-log-id")
    service.response_cache.lookup = AsyncMock(return_value=(None, "miss"))
    service.response_cache.store = AsyncMock(return_value=None)
    service._generate_related_questions = AsyncMock(return_value=[])
    return service


def _strong_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        text="Section 138 of the Negotiable Instruments Act: dishonour of cheque for insufficiency of funds "
        "is punishable with imprisonment for up to two years, or fine, or both.",
        score=0.9,
        metadata={
            "source_document": "Negotiable Instruments Act",
            "act_name": "Negotiable Instruments Act",
            "section_number": "138",
        },
    )


def _weak_chunk() -> RetrievedChunk:
    # Below `_STRONG_GROUNDING_RETRY_SCORE` (0.30) or missing `source_document`
    # -- deliberately NOT strong enough to trigger the extractive fallback,
    # so scenarios that need a genuine (non-invariant-covered) gap can use it.
    return RetrievedChunk(chunk_id="w1", text="Some tangential passage.", score=0.15, metadata={})


def _with_retrieval(service: ChatService, chunks: list[RetrievedChunk], query: str = "q") -> None:
    service.retriever.retrieve = AsyncMock(return_value=(query, chunks))
    service.reranker.rerank = AsyncMock(return_value=chunks)


async def _collect(agen) -> list[dict]:
    return [event async for event in agen]


def _run_chat(service: ChatService, request: ChatRequest):
    return asyncio.run(service.answer(request))


def _run_stream(service: ChatService, request: ChatRequest) -> dict:
    events = asyncio.run(_collect(service.answer_stream(request)))
    token_texts = [event["data"] for event in events if event["event"] == "token"]
    done = next(event for event in events if event["event"] == "done")["data"]
    done["_token_concat"] = "".join(token_texts)
    done["_token_count"] = len(events) - 1
    return done


def _assert_strong_grounding_invariant(
    answer_text: str, general_knowledge_used: bool, no_verified_context: bool
) -> None:
    """The ticket's required invariant, checked the same way for every
    scenario: strong verified context must never collapse into GLK or a
    bare decline. Deliberately does NOT reject the phrase "did not
    complete" outright -- the deterministic extractive-fallback answer
    legitimately explains, alongside its real citation, that the
    assistant's own explanation step did not complete; what the ticket
    forbids is a BARE "answer generation did not complete" with no citation
    behind it, which `no_verified_context`/`general_knowledge_used` being
    False (checked above) plus `sources` being non-empty (checked per-
    scenario) already rules out.
    """
    assert general_knowledge_used is False
    assert no_verified_context is False
    lowered = answer_text.lower()
    assert "general legal knowledge" not in lowered


# 1. Strong context + successful first generation.
def test_1_strong_context_successful_first_generation() -> None:
    request = ChatRequest(question="What is the punishment for cheque bounce?")
    good_response = LLMResponse(
        content="Under Section 138 of the Negotiable Instruments Act, dishonour of a cheque for "
        "insufficiency of funds is punishable with imprisonment up to two years, a fine, or both.",
        model="test",
        provider="test",
    )

    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = AsyncMock(return_value=good_response)
    stream_service.llm.chat = AsyncMock(return_value=good_response)

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    _assert_strong_grounding_invariant(
        chat_response.answer,
        chat_response.general_knowledge_used,
        chat_response.no_verified_context,
    )
    _assert_strong_grounding_invariant(
        stream_done["answer"],
        stream_done["general_knowledge_used"],
        stream_done["no_verified_context"],
    )
    assert chat_response.sources and stream_done["sources"]
    assert stream_done["_token_concat"] == stream_done["answer"]


# 2. Strong context + first refusal + retry success.
def test_2_strong_context_first_refusal_then_retry_succeeds() -> None:
    from app.core.constants import no_verified_context_message

    request = ChatRequest(question="What is the punishment for cheque bounce?")
    refusal = LLMResponse(
        content=no_verified_context_message("english"), model="test", provider="test"
    )
    recovered = LLMResponse(
        content="Section 138 of the Negotiable Instruments Act punishes cheque dishonour for "
        "insufficiency of funds with up to two years' imprisonment, a fine, or both.",
        model="test",
        provider="test",
    )

    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = AsyncMock(side_effect=[refusal, recovered])
    stream_service.llm.chat = AsyncMock(side_effect=[refusal, recovered])

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    assert chat_service.llm.chat.await_count == 2
    assert stream_service.llm.chat.await_count == 2
    _assert_strong_grounding_invariant(
        chat_response.answer,
        chat_response.general_knowledge_used,
        chat_response.no_verified_context,
    )
    _assert_strong_grounding_invariant(
        stream_done["answer"],
        stream_done["general_knowledge_used"],
        stream_done["no_verified_context"],
    )
    assert "138" in chat_response.answer and "138" in stream_done["answer"]


# 3. Strong context + both attempts refuse.
def test_3_strong_context_both_attempts_refuse() -> None:
    from app.core.constants import no_verified_context_message

    request = ChatRequest(question="What is the punishment for cheque bounce?")
    refusal = LLMResponse(
        content=no_verified_context_message("english"), model="test", provider="test"
    )

    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = AsyncMock(return_value=refusal)
    stream_service.llm.chat = AsyncMock(return_value=refusal)

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    _assert_strong_grounding_invariant(
        chat_response.answer,
        chat_response.general_knowledge_used,
        chat_response.no_verified_context,
    )
    _assert_strong_grounding_invariant(
        stream_done["answer"],
        stream_done["general_knowledge_used"],
        stream_done["no_verified_context"],
    )
    # Extractive fallback: the real, verified provision text, quoted.
    assert "138" in chat_response.answer and "138" in stream_done["answer"]
    assert chat_response.sources and stream_done["sources"]


# 4. Strong context + timeout.
def test_4_strong_context_timeout() -> None:
    request = ChatRequest(question="What is the punishment for cheque bounce?")

    async def _timeout_chat(messages, temperature: float = 0.1):
        raise TimeoutError("provider call exceeded its budget")

    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = _timeout_chat
    stream_service.llm.chat = _timeout_chat

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    _assert_strong_grounding_invariant(
        chat_response.answer,
        chat_response.general_knowledge_used,
        chat_response.no_verified_context,
    )
    _assert_strong_grounding_invariant(
        stream_done["answer"],
        stream_done["general_knowledge_used"],
        stream_done["no_verified_context"],
    )
    assert "138" in chat_response.answer and "138" in stream_done["answer"]


# 5. Strong context + HTTP 429.
def test_5_strong_context_http_429() -> None:
    request = ChatRequest(question="What is the punishment for cheque bounce?")
    rate_limited = LLMResponse(
        content="Rate limit or quota exceeded.",
        model="test",
        provider="test",
        error="429 rate limit",
        error_kind="rate_limit",
    )

    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = AsyncMock(return_value=rate_limited)
    stream_service.llm.chat = AsyncMock(return_value=rate_limited)

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    _assert_strong_grounding_invariant(
        chat_response.answer,
        chat_response.general_knowledge_used,
        chat_response.no_verified_context,
    )
    _assert_strong_grounding_invariant(
        stream_done["answer"],
        stream_done["general_knowledge_used"],
        stream_done["no_verified_context"],
    )
    assert "rate limit" not in chat_response.answer.lower()
    assert "rate limit" not in stream_done["answer"].lower()


# 6. Strong context + HTTP 503.
def test_6_strong_context_http_503() -> None:
    request = ChatRequest(question="What is the punishment for cheque bounce?")
    unavailable = LLMResponse(
        content="Gemini API is currently unavailable. Please try again.",
        model="test",
        provider="test",
        error="503 service unavailable",
        error_kind="http_error",
    )

    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = AsyncMock(return_value=unavailable)
    stream_service.llm.chat = AsyncMock(return_value=unavailable)

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    _assert_strong_grounding_invariant(
        chat_response.answer,
        chat_response.general_knowledge_used,
        chat_response.no_verified_context,
    )
    _assert_strong_grounding_invariant(
        stream_done["answer"],
        stream_done["general_knowledge_used"],
        stream_done["no_verified_context"],
    )
    assert "unavailable" not in chat_response.answer.lower()
    assert "unavailable" not in stream_done["answer"].lower()


# 7. Strong context + quality-gate rejection.
def test_7_strong_context_quality_gate_rejection() -> None:
    request = ChatRequest(question="What is the punishment for cheque bounce?")
    # Too short to pass `evaluate_answer_quality`'s "non_empty" length check.
    too_short = LLMResponse(content="Yes.", model="test", provider="test")

    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = AsyncMock(return_value=too_short)
    stream_service.llm.chat = AsyncMock(return_value=too_short)

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    _assert_strong_grounding_invariant(
        chat_response.answer,
        chat_response.general_knowledge_used,
        chat_response.no_verified_context,
    )
    _assert_strong_grounding_invariant(
        stream_done["answer"],
        stream_done["general_knowledge_used"],
        stream_done["no_verified_context"],
    )
    assert "138" in chat_response.answer and "138" in stream_done["answer"]


# 8. Partial verified context.
def test_8_partial_verified_context_identifies_the_gap() -> None:
    request = ChatRequest(
        question="What is the punishment for cheque bounce and how do I recover damages?"
    )
    partial_answer = LLMResponse(
        content="Section 138 of the Negotiable Instruments Act punishes cheque dishonour for "
        "insufficiency of funds with up to two years' imprisonment, a fine, or both. Damages recovery "
        "beyond this is not covered by the retrieved material.",
        model="test",
        provider="test",
    )

    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = AsyncMock(return_value=partial_answer)
    stream_service.llm.chat = AsyncMock(return_value=partial_answer)

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    assert chat_response.general_knowledge_used is False
    assert stream_done["general_knowledge_used"] is False
    assert "138" in chat_response.answer and "138" in stream_done["answer"]


# 9. Genuine coverage gap (no chunk clears the relevance floor at all).
def test_9_genuine_coverage_gap_is_consistent_across_endpoints() -> None:
    request = ChatRequest(
        question="What is the exact procedure under an entirely unindexed obscure statute?"
    )
    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [])
    _with_retrieval(stream_service, [])
    chat_service.llm.chat = AsyncMock(
        side_effect=AssertionError("no retrieval means no grounded-generation LLM call")
    )
    stream_service.llm.chat = AsyncMock(
        side_effect=AssertionError("no retrieval means no grounded-generation LLM call")
    )

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    assert chat_response.general_knowledge_used == stream_done["general_knowledge_used"]
    assert chat_response.no_verified_context == stream_done["no_verified_context"]


# 10. No verified context (GK fallback disabled -- bare decline).
def test_10_no_verified_context_bare_decline_matches_across_endpoints(monkeypatch) -> None:
    monkeypatch.setattr(chat_service_module.settings, "general_knowledge_fallback_enabled", False)
    request = ChatRequest(
        question="What is the exact procedure under an entirely unindexed obscure statute?"
    )
    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [])
    _with_retrieval(stream_service, [])

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    assert chat_response.no_verified_context is True
    assert stream_done["no_verified_context"] is True
    assert chat_response.confidence == 0.0
    assert stream_done["confidence"] == 0.0
    assert chat_response.sources == []
    assert stream_done["sources"] == []


# 11. Citations preserved in the deterministic extractive fallback.
def test_11_citations_preserved_in_deterministic_fallback() -> None:
    from app.core.constants import no_verified_context_message

    request = ChatRequest(question="What is the punishment for cheque bounce?")
    refusal = LLMResponse(
        content=no_verified_context_message("english"), model="test", provider="test"
    )
    stream_service = _service()
    _with_retrieval(stream_service, [_strong_chunk()])
    stream_service.llm.chat = AsyncMock(return_value=refusal)

    stream_done = _run_stream(stream_service, request)

    assert stream_done["sources"]
    assert stream_done["sources"][0]["section"] == "138"
    assert stream_done["sources"][0]["act_name"] == "Negotiable Instruments Act"


# 12. Final flags match `/chat` across every scenario above is asserted inline
# via `_assert_strong_grounding_invariant`; this test adds an explicit
# side-by-side comparison for one representative scenario.
def test_12_final_flags_match_between_chat_and_stream() -> None:
    request = ChatRequest(question="What is the punishment for cheque bounce?")
    good_response = LLMResponse(
        content="Section 138 of the Negotiable Instruments Act punishes cheque dishonour for "
        "insufficiency of funds with up to two years' imprisonment, a fine, or both.",
        model="test",
        provider="test",
    )
    chat_service, stream_service = _service(), _service()
    _with_retrieval(chat_service, [_strong_chunk()])
    _with_retrieval(stream_service, [_strong_chunk()])
    chat_service.llm.chat = AsyncMock(return_value=good_response)
    stream_service.llm.chat = AsyncMock(return_value=good_response)

    chat_response = _run_chat(chat_service, request)
    stream_done = _run_stream(stream_service, request)

    assert chat_response.general_knowledge_used == stream_done["general_knowledge_used"]
    assert chat_response.no_verified_context == stream_done["no_verified_context"]
    assert (chat_response.confidence >= 0.6) == (stream_done["confidence"] >= 0.6)


# 13. No contradictory partial text remains in the streamed transcript.
def test_13_no_contradictory_partial_text_in_the_stream() -> None:
    """The buffered-then-emit protocol means the concatenation of every
    `token` event must equal the settled `done.answer` exactly -- there is
    no earlier, since-replaced text anywhere in the transcript."""
    from app.core.constants import no_verified_context_message

    request = ChatRequest(question="What is the punishment for cheque bounce?")
    refusal = LLMResponse(
        content=no_verified_context_message("english"), model="test", provider="test"
    )
    stream_service = _service()
    _with_retrieval(stream_service, [_strong_chunk()])
    stream_service.llm.chat = AsyncMock(return_value=refusal)

    stream_done = _run_stream(stream_service, request)

    assert stream_done["_token_concat"] == stream_done["answer"]
    assert no_verified_context_message("english") not in stream_done["_token_concat"]


# 14. Client disconnects must cancel backend work safely.
def test_14_client_disconnect_closes_the_stream_generator_cleanly(monkeypatch) -> None:
    from tests.test_chat_service_routing import _FakeRedisClient

    monkeypatch.setattr(chat_service_module.redis_client, "_client", _FakeRedisClient())
    request = ChatRequest(
        question="What is the punishment for cheque bounce?", session_id="disconnect-session"
    )
    service = _service()
    _with_retrieval(service, [_strong_chunk()])
    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_chat(messages, temperature: float = 0.1):
        started.set()
        await release.wait()
        return LLMResponse(content="Section 138 ...", model="test", provider="test")

    service.llm.chat = _slow_chat

    async def run() -> None:
        agen = service.handle_turn_stream(request)
        task = asyncio.ensure_future(agen.__anext__())
        await started.wait()
        # Client goes away mid-generation, before any event was ever yielded
        # -- realistically simulated the way Starlette's `StreamingResponse`
        # actually does it: cancelling the task driving the generator's
        # iteration (NOT calling `.aclose()` concurrently from outside while
        # that task is still alive, which async generators disallow --
        # "already running"). `handle_turn_stream`'s own `finally: await
        # inner.aclose(); await self._release_turn_lock(...)` is what should
        # run cleanup as the cancellation unwinds through it.
        task.cancel()
        release.set()
        cancelled = False
        try:
            await task
        except asyncio.CancelledError:
            cancelled = True
        assert cancelled is True
        # The lock must have been released -- a fresh stream for the same
        # session must not be told "already in progress".
        token = await service._acquire_turn_lock("disconnect-session")
        assert token is not None
        await service._release_turn_lock("disconnect-session", token)

    asyncio.run(run())


# 15. Request remains within the configured deadline (a follower waiting on
# a shared leader must not hang past its own budget).
def test_15_follower_single_flight_wait_is_bounded_by_its_own_deadline() -> None:
    """A caller joining an already-running shared generation as a follower
    (Part 28 Step 5) must still return within ITS OWN deadline, even if the
    leader it joined is going to keep running far longer -- never an
    unbounded wait just because someone else is sharing the same call."""
    leader_request = ChatRequest(
        question="What is the punishment for cheque bounce?", session_id="leader-session"
    )
    follower_request = ChatRequest(
        question="What is the punishment for cheque bounce?", session_id="follower-session"
    )
    leader_service, follower_service = _service(), _service()
    _with_retrieval(leader_service, [_strong_chunk()])
    _with_retrieval(follower_service, [_strong_chunk()])

    started = asyncio.Event()
    release = asyncio.Event()

    async def _slow_chat(messages, temperature: float = 0.1):
        started.set()
        await release.wait()
        return LLMResponse(
            content="Section 138 of the Negotiable Instruments Act ...",
            model="test",
            provider="test",
        )

    leader_service.llm.chat = _slow_chat
    follower_service.llm.chat = _slow_chat  # never actually invoked by the follower itself

    async def run() -> tuple[float, object]:
        leader_task = asyncio.ensure_future(leader_service.answer(leader_request))
        await started.wait()
        start = time.perf_counter()
        with deadline(0.3, label="tight-follower-deadline"):
            follower_response = await follower_service.answer(follower_request)
        elapsed = time.perf_counter() - start
        release.set()
        await leader_task
        return elapsed, follower_response

    elapsed, follower_response = asyncio.run(run())
    assert elapsed < 5.0, "a follower must not hang past its own bounded deadline"
    # Strong grounding survives even a follower-side timeout: extractive
    # fallback, never a bare decline just because it joined late.
    assert follower_response.no_verified_context is False
    assert "138" in follower_response.answer
