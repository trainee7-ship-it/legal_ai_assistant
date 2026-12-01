"""Provider failure + cache: a degraded answer must never be another statute's.

Drives the real `ChatService.answer` with a real `ResponseCache` (fake Redis)
that holds a poisoned BNSS entry under the BNS question's own key, while the LLM
is down. The answer must come only from the retrieved (BNS) chunk.
"""

import asyncio
from unittest.mock import AsyncMock

import orjson
import pytest
from test_cache_statute_isolation import (  # type: ignore[import-not-found]
    FakeRedis,
    _SameVectorEmbedder,
)

from app.cache import response_cache as rc_module
from app.cache.redis_client import redis_client
from app.llm.base import LLMResponse
from app.schemas.chat import ChatRequest
from app.schemas.common import RetrievedChunk
from app.services.chat_service import ChatService

BNS_DOC = "BNS_2023_Official_Gazette.pdf"
BNSS_SRC = {
    "act_name": "Bharatiya Nagarik Suraksha Sanhita, 2023",
    "source_document": "BNSS_2023_Official_Gazette.pdf",
    "label": "BNSS",
}


def _service() -> ChatService:
    service = ChatService()
    service.prompt_scanner.scan = lambda text: (False, [])
    service.memory.append = AsyncMock(
        return_value={"messages": [], "summary": "", "current_intent": None, "legal_category": None}
    )
    service.memory.update = AsyncMock(return_value={})
    service.memory.summarize_if_needed = AsyncMock(return_value={})
    service.history.insert = AsyncMock(return_value="history-id")
    service.query_log.insert = AsyncMock(return_value="query-log-id")
    service.response_cache.embeddings = _SameVectorEmbedder()
    return service


@pytest.fixture
def fake_redis(monkeypatch: pytest.MonkeyPatch) -> FakeRedis:
    fake = FakeRedis()
    monkeypatch.setattr(redis_client, "_client", fake)

    async def active(docs, generation):  # every cited doc is active in this test
        return []

    monkeypatch.setattr(rc_module, "unusable_sources", active)
    return fake


def test_rate_limited_llm_plus_poisoned_bnss_cache_never_yields_bnss_for_a_bns_question(
    fake_redis: FakeRedis,
) -> None:
    service = _service()
    question = "BNS commencement date"
    # Plant a BNSS answer exactly where the BNS question's lookup will look,
    # with every stamp a legitimate entry would carry except the right sources.
    normalized = service.response_cache.normalize(question)
    _, entry_key = asyncio.run(
        service.response_cache._keys("english", "General Legal Query", normalized)
    )
    fake_redis.kv[entry_key] = orjson.dumps(
        {
            "response": {
                "answer": "POISON: BNSS came into force 1 July 2024",
                "sources": [BNSS_SRC],
            },
            "embedding": [1.0, 0.0, 0.0],
            "statute_scope": "bns",
            "kb_generation": 0,
            "policy_version": rc_module.ANSWER_CACHE_POLICY_VERSION,
        }
    )
    chunk = RetrievedChunk(
        chunk_id="b1",
        text="1. (1) This Act may be called the Bharatiya Nyaya Sanhita, 2023.",
        score=0.9,
        metadata={
            "source_document": BNS_DOC,
            "act_name": "Bharatiya Nyaya Sanhita, 2023",
            "section_number": "1",
            "verification_status": "verified",
        },
    )
    service.retriever.retrieve = AsyncMock(return_value=("bns commencement", [chunk]))
    service.reranker.rerank = AsyncMock(return_value=[chunk])
    service.llm.chat = AsyncMock(
        return_value=LLMResponse(
            content="",
            model="m",
            provider="gemini",
            error="rate limited",
            error_kind="rate_limit",
            retry_after_seconds=30,
        )
    )

    response = asyncio.run(service.answer(ChatRequest(question=question)))

    assert response.cache_hit is None  # the poisoned entry was refused
    assert "POISON" not in response.answer
    assert "Nagarik" not in response.answer
    assert {s.source_document for s in response.sources} <= {BNS_DOC}
    # degraded mode is internal: the user-visible reason names no provider/limit
    assert "rate limit" not in response.confidence_reason.lower()
    assert "provider" not in response.confidence_reason.lower()
