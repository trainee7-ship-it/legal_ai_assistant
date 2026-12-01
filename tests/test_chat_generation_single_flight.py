"""Part 28 Step 5 ("single-flight duplicate-request protection"),
ChatService-level integration: proves concurrent, genuinely identical
requests -- including across two different `ChatService()` instances and two
different sessions, exactly like two different HTTP requests in the real,
single-worker deployment -- share ONE underlying Gemini call, and that
requests differing in jurisdiction/matter context never get merged.

Unit-level coordinator behavior (dedup, cancellation-safety, capacity guard,
failure release) is covered by `tests/test_single_flight.py`; this file only
covers the ChatService wiring on top of it.
"""

import asyncio
from unittest.mock import AsyncMock

from app.llm.base import LLMResponse
from app.rag.matter_context import MatterContext
from app.schemas.chat import ChatRequest
from app.schemas.common import RetrievedChunk
from app.schemas.phase3 import UserPreferencesResponse
from app.services import chat_service as chat_service_module
from app.services.chat_service import ChatService


def _service_with_mocks() -> ChatService:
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
    # A second, unrelated LLM call this module doesn't care about -- left
    # uncontrolled it would add noise to every `.llm.chat` call-count
    # assertion below, which is about the single-flight-guarded GROUNDED
    # generation call specifically.
    service._generate_related_questions = AsyncMock(return_value=[])
    return service


def _chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        text="An FIR is a First Information Report.",
        score=0.9,
        metadata={
            "source_document": "CrPC",
            "act_name": "Code of Criminal Procedure",
            "section_number": "154",
        },
    )


def _gated_chat(call_log: list[str], started: asyncio.Event, release: asyncio.Event):
    async def _chat(messages, temperature: float = 0.1):
        call_log.append("call")
        started.set()
        await release.wait()
        return LLMResponse(content="An FIR is a police report.", model="test", provider="test")

    return _chat


def test_two_different_sessions_asking_the_identical_question_share_one_generation_call() -> None:
    """Mirrors two different browser tabs/users hitting `/chat` for the
    exact same question at the same moment -- the concrete "duplicate Gemini
    calls" scenario Part 28 Step 5 exists to prevent."""
    chunk = _chunk()
    service_a, service_b = _service_with_mocks(), _service_with_mocks()
    for service in (service_a, service_b):
        service.retriever.retrieve = AsyncMock(return_value=("what is fir", [chunk]))
        service.reranker.rerank = AsyncMock(return_value=[chunk])

    call_log: list[str] = []
    started = asyncio.Event()
    release = asyncio.Event()
    gated_chat = _gated_chat(call_log, started, release)
    service_a.llm.chat = gated_chat
    service_b.llm.chat = gated_chat

    async def run():
        request_a = ChatRequest(question="What is FIR?", session_id="session-a")
        request_b = ChatRequest(question="What is FIR?", session_id="session-b")
        task_a = asyncio.ensure_future(service_a.answer(request_a))
        await started.wait()
        task_b = asyncio.ensure_future(service_b.answer(request_b))
        await asyncio.sleep(0.05)
        release.set()
        return await asyncio.gather(task_a, task_b)

    response_a, response_b = asyncio.run(run())
    assert len(call_log) == 1, (
        "expected exactly one underlying Gemini call for two identical concurrent requests"
    )
    assert "An FIR is a police report." in response_a.answer
    assert "An FIR is a police report." in response_b.answer


def test_a_follower_that_disconnects_does_not_cancel_the_shared_leader() -> None:
    """ "Cancellation by one follower must not cancel the shared leader for
    everyone" -- a client that goes away while a duplicate concurrent
    request is being served by a shared in-flight generation must not take
    down the answer the OTHER (still-connected) caller is waiting on."""
    chunk = _chunk()
    service_a, service_b = _service_with_mocks(), _service_with_mocks()
    for service in (service_a, service_b):
        service.retriever.retrieve = AsyncMock(return_value=("what is fir", [chunk]))
        service.reranker.rerank = AsyncMock(return_value=[chunk])

    call_log: list[str] = []
    started = asyncio.Event()
    release = asyncio.Event()
    gated_chat = _gated_chat(call_log, started, release)
    service_a.llm.chat = gated_chat
    service_b.llm.chat = gated_chat

    async def run():
        request_a = ChatRequest(question="What is FIR?", session_id="session-a")
        request_b = ChatRequest(question="What is FIR?", session_id="session-b")
        task_a = asyncio.ensure_future(service_a.answer(request_a))
        await started.wait()
        task_b = asyncio.ensure_future(service_b.answer(request_b))
        await asyncio.sleep(0.05)
        task_b.cancel()
        release.set()
        response_a = await task_a
        cancelled = False
        try:
            await task_b
        except asyncio.CancelledError:
            cancelled = True
        return response_a, cancelled

    response_a, follower_cancelled = asyncio.run(run())
    assert follower_cancelled is True
    assert "An FIR is a police report." in response_a.answer
    assert len(call_log) == 1


def test_different_jurisdictions_never_share_a_generation_call(monkeypatch) -> None:
    """ "Never merge requests with different jurisdiction or matter
    context" -- two identical questions resolved to different States must
    each get their own real generation, never a shared/cross-contaminated
    one."""
    chunk = _chunk()
    service_a, service_b = _service_with_mocks(), _service_with_mocks()
    for service in (service_a, service_b):
        service.retriever.retrieve = AsyncMock(return_value=("eviction notice period", [chunk]))
        service.reranker.rerank = AsyncMock(return_value=[chunk])

    monkeypatch.setattr(
        chat_service_module,
        "resolve_matter_context",
        lambda question, memory, profile_state_code, legal_category, **kw: MatterContext(
            state_codes=["MP"]
        ),
    )
    call_log_a: list[str] = []
    service_a.llm.chat = AsyncMock(
        side_effect=lambda messages, temperature=0.1: (
            call_log_a.append("call"),
            LLMResponse(
                content="The eviction notice period under Madhya Pradesh tenancy rules is thirty days.",
                model="test",
                provider="test",
            ),
        )[1]
    )

    async def run_a():
        return await service_a.answer(
            ChatRequest(question="eviction notice period", session_id="session-a")
        )

    response_a = asyncio.run(run_a())

    monkeypatch.setattr(
        chat_service_module,
        "resolve_matter_context",
        lambda question, memory, profile_state_code, legal_category, **kw: MatterContext(
            state_codes=["UP"]
        ),
    )
    call_log_b: list[str] = []
    service_b.llm.chat = AsyncMock(
        side_effect=lambda messages, temperature=0.1: (
            call_log_b.append("call"),
            LLMResponse(
                content="The eviction notice period under Uttar Pradesh tenancy rules is fifteen days.",
                model="test",
                provider="test",
            ),
        )[1]
    )

    async def run_b():
        return await service_b.answer(
            ChatRequest(question="eviction notice period", session_id="session-b")
        )

    response_b = asyncio.run(run_b())

    assert len(call_log_a) == 1
    assert len(call_log_b) == 1
    assert "Madhya Pradesh" in response_a.answer
    assert "Uttar Pradesh" in response_b.answer
