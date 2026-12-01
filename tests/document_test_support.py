"""Shared fakes for the document analysis / lifecycle tests."""

import json
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

from app.llm.base import ChatMessage, LLMProvider, LLMResponse
from app.schemas.common import LawyerRecommendation
from app.services.document_service import DocumentService

TERMINATION = (
    "14.2 Either party may terminate this Agreement by giving the other party ninety days' "
    "written notice of termination."
)
JURISDICTION = (
    "15.1 This Agreement is governed by the laws of India and the courts at Lucknow shall have "
    "exclusive jurisdiction over any dispute."
)


class ScriptedLLM(LLMProvider):
    provider_name = "test"

    def __init__(self, handler: Callable[[str], LLMResponse]) -> None:
        self.handler = handler
        self.prompts: list[str] = []

    async def chat(self, messages: list[ChatMessage], temperature: float = 0.1) -> LLMResponse:
        prompt = messages[0].content
        self.prompts.append(prompt)
        return self.handler(prompt)

    async def stream(self, messages: list[ChatMessage], temperature: float = 0.1):
        yield ""

    async def health(self) -> bool:
        return True


def ok(payload: dict[str, Any]) -> LLMResponse:
    return LLMResponse(content=json.dumps(payload), model="t", provider="t")


def error(kind: str) -> LLMResponse:
    return LLMResponse(content="", model="t", provider="t", error="boom", error_kind=kind)


def document_text(prompt: str) -> str:
    return prompt.split("<untrusted_document>")[1].split("</untrusted_document>")[0]


def is_segment(prompt: str) -> bool:
    return "This section:" in prompt


def is_synthesis(prompt: str) -> bool:
    return "<findings>" in prompt


def segment_payload(body: str) -> dict[str, Any]:
    clauses = []
    if "terminate this Agreement" in body:
        clauses.append(
            {
                "name": "Termination",
                "category": "termination",
                "clause_ref": "14.2",
                "text": TERMINATION,
                "explanation": "Either party can end the agreement on 90 days' written notice.",
                "risk_level": "medium",
                "risk_reason": "Long notice period.",
            }
        )
    if "exclusive jurisdiction" in body:
        clauses.append(
            {
                "name": "Jurisdiction",
                "category": "jurisdiction",
                "clause_ref": "15.1",
                "text": JURISDICTION,
                "explanation": "Lucknow courts decide disputes.",
                "risk_level": "low",
                "risk_reason": "",
            }
        )
    return {
        "segment_summary": "A section of the agreement.",
        "important_clauses": [c["name"] for c in clauses],
        "analyzed_clauses": clauses,
        "important_dates": [],
        "timeline": [],
        "important_names": [],
        "important_sections": [],
        "key_risks": [],
        "parties": [],
        "obligations": [],
    }


def synthesis_payload() -> dict[str, Any]:
    return {
        "executive_summary": "A services agreement covering the whole document, including its end.",
        "legal_summary": "Plain-language summary.",
        "key_risks": [],
        "action_items": ["Confirm the notice period."],
        "missing_information": [],
        "conflicts": [],
        "structured_data": {"document_type": "agreement", "parties": [], "obligations": []},
        "confidence": 0.9,
    }


def happy_handler(prompt: str) -> LLMResponse:
    if is_synthesis(prompt):
        return ok(synthesis_payload())
    return ok(segment_payload(document_text(prompt)))


class Cursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for row in self.rows:
            yield row


def long_rows(
    pages: int = 14,
    *,
    filler_chars: int = 2_800,
    owner_user_id: str = "u1",
    owner_session_id: str = "s1",
    marker: str = "",
) -> list[dict[str, Any]]:
    """One chunk per page; termination and jurisdiction sit on the last two
    pages, far beyond the old 30,000-character cut-off."""
    rows = []
    for page in range(1, pages + 1):
        body = f"Page {page} general provisions about the services and deliverables. {marker}" + (
            "Routine operational text for this section of the contract. " * (filler_chars // 55)
        )
        if page == pages - 1:
            body = TERMINATION + "\n\n" + body
        if page == pages:
            body = JURISDICTION + "\n\n" + body
        rows.append(
            {
                "text": body,
                "chunk_index": page,
                "metadata": {
                    "page_number": page,
                    "owner_user_id": owner_user_id,
                    "owner_session_id": owner_session_id,
                    "document_hash": "hash-long",
                },
            }
        )
    return rows


def make_service(
    handler: Callable[[str], LLMResponse], rows: list[dict[str, Any]] | None = None
) -> tuple[DocumentService, ScriptedLLM]:
    llm = ScriptedLLM(handler)
    service = DocumentService(llm=llm)
    service.recommendations.recommend = AsyncMock(
        return_value=LawyerRecommendation(category="General Law", confidence=0.5, reason="t")
    )
    if rows is not None:
        service.embeddings = AsyncMock()
        service.embeddings.collection.find = lambda *a, **k: Cursor(rows)
    return service, llm


class FakeRedis:
    """Just enough of redis.asyncio.Redis for the analysis cache."""

    def __init__(self) -> None:
        self.kv: dict[str, bytes] = {}
        self.sets: dict[str, set[str]] = {}
        self.fail = False

    def _check(self) -> None:
        if self.fail:
            raise ConnectionError("redis down")

    async def get(self, key: str) -> bytes | None:
        self._check()
        return self.kv.get(key)

    async def set(self, key: str, value: bytes, ex: int | None = None) -> bool:
        self._check()
        self.kv[key] = value
        return True

    async def sadd(self, key: str, *values: str) -> int:
        self._check()
        self.sets.setdefault(key, set()).update(values)
        return len(values)

    async def expire(self, key: str, seconds: int) -> bool:
        self._check()
        return True

    async def sscan_iter(self, key: str):
        self._check()
        for member in list(self.sets.get(key, set())):
            yield member.encode()

    async def delete(self, *keys: str) -> int:
        self._check()
        removed = 0
        for key in keys:
            removed += int(self.kv.pop(key, None) is not None)
            removed += int(self.sets.pop(key, None) is not None)
        return removed
