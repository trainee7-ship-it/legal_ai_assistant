"""Long-document analysis: nothing is silently dropped, failures are explicit.

Root cause being guarded: `_llm_analysis` fed the model `text[:30000]`, so a
termination or jurisdiction clause near the end of a long agreement was never
read -- and the result still described "the document".
"""

import asyncio
import json
from collections.abc import Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.core.config import settings
from app.llm.base import ChatMessage, LLMProvider, LLMResponse
from app.schemas.common import LawyerRecommendation
from app.schemas.document import DocumentAnalysisRequest
from app.services.document_service import FALLBACK_WARNING, DocumentService
from app.services.document_text import TextBlock, build_segments, locate_page
from app.services.phase3 import AuditService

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


def _ok(payload: dict[str, Any]) -> LLMResponse:
    return LLMResponse(content=json.dumps(payload), model="t", provider="t")


def _error(kind: str) -> LLMResponse:
    return LLMResponse(content="", model="t", provider="t", error="boom", error_kind=kind)


def _document_text(prompt: str) -> str:
    return prompt.split("<untrusted_document>")[1].split("</untrusted_document>")[0]


def _is_segment(prompt: str) -> bool:
    return "This section:" in prompt


def _is_synthesis(prompt: str) -> bool:
    return "<findings>" in prompt


def _segment_payload(body: str) -> dict[str, Any]:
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


def _synthesis_payload() -> dict[str, Any]:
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


def _happy_handler(prompt: str) -> LLMResponse:
    if _is_synthesis(prompt):
        return _ok(_synthesis_payload())
    return _ok(_segment_payload(_document_text(prompt)))


class _Cursor:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self.rows = rows

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for row in self.rows:
            yield row


def _long_rows(pages: int = 14, *, filler_chars: int = 2_800) -> list[dict[str, Any]]:
    """One chunk per page; the termination and jurisdiction clauses sit on the
    last two pages, far beyond the old 30,000-character cut-off."""
    rows = []
    for page in range(1, pages + 1):
        body = (f"Page {page} general provisions about the services and deliverables. " * 1) + (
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
                    "owner_user_id": "u1",
                    "owner_session_id": "s1",
                    "document_hash": "hash-long",
                },
            }
        )
    return rows


def _service(handler: Callable[[str], LLMResponse], rows: list[dict[str, Any]] | None = None):
    llm = ScriptedLLM(handler)
    service = DocumentService(llm=llm)
    service.recommendations.recommend = AsyncMock(
        return_value=LawyerRecommendation(category="General Law", confidence=0.5, reason="t")
    )
    if rows is not None:
        service.embeddings = AsyncMock()
        service.embeddings.collection.find = lambda *a, **k: _Cursor(rows)
    return service, llm


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_audit(self: AuditService, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(AuditService, "record", _no_audit)
    monkeypatch.setattr(settings, "document_analysis_max_chars", 12_000)
    monkeypatch.setattr(settings, "document_analysis_cache_enabled", False)
    monkeypatch.setattr(settings, "document_analysis_segment_retries", 0)


def _analyze(service: DocumentService, **kwargs: Any):
    request = DocumentAnalysisRequest(document_id="doc-1", session_id="s1", **kwargs)
    return asyncio.run(service.analyze(request, authenticated_user_id="u1"))


# ---------------------------------------------------------------- segmenter


def test_segmenter_drops_no_text_and_respects_the_budget() -> None:
    blocks = [TextBlock("A" * 5_000, 1), TextBlock("B" * 100, 2), TextBlock("C" * 9_000, 3)]
    segments = build_segments(blocks, 4_000)
    assert all(len(segment.text) <= 4_000 for segment in segments)
    joined = "".join(segment.text for segment in segments)
    assert joined.count("A") == 5_000
    assert joined.count("B") == 100
    assert joined.count("C") == 9_000
    assert segments[0].pages[0] == 1 and segments[-1].pages[-1] == 3


def test_segmenter_never_invents_a_page_for_text_without_pages() -> None:
    segments = build_segments([TextBlock("plain text " * 100, None)], 400)
    assert len(segments) > 1
    assert all(segment.pages == () for segment in segments)
    assert "[Page" not in segments[0].text


def test_locate_page_only_matches_text_that_is_really_there() -> None:
    blocks = [TextBlock("The tenant shall pay rent monthly.", 4)]
    assert locate_page(blocks, "the tenant shall PAY rent monthly") == 4
    assert locate_page(blocks, "The landlord shall repaint annually.") is None


# -------------------------------------------------------------- the regression


def test_clauses_near_the_end_of_a_long_document_are_detected() -> None:
    rows = _long_rows()
    assert sum(len(r["text"]) for r in rows) > 30_000
    service, llm = _service(_happy_handler, rows)

    result = _analyze(service)

    names = {clause.name for clause in result.analyzed_clauses}
    assert {"Termination", "Jurisdiction"} <= names
    pages = {clause.name: clause.page for clause in result.analyzed_clauses}
    assert pages["Termination"] == 13
    assert pages["Jurisdiction"] == 14
    assert result.analysis_method == "llm_map_reduce"
    assert result.analysis_status == "completed"
    assert result.warning is None
    assert result.coverage is not None and result.coverage.fully_reviewed
    assert result.coverage.pages_not_analyzed == []
    # The last page really was sent to the model.
    assert any("exclusive jurisdiction" in p for p in llm.prompts if _is_segment(p))
    # ...and the synthesis saw the findings, not a truncated document.
    assert sum(1 for p in llm.prompts if _is_synthesis(p)) == 1


def test_keyword_scan_surfaces_critical_clauses_even_when_the_model_misses_them() -> None:
    def blind(prompt: str) -> LLMResponse:
        if _is_synthesis(prompt):
            return _ok(_synthesis_payload())
        empty = _segment_payload("")
        return _ok(empty)

    service, _ = _service(blind, _long_rows())
    result = _analyze(service)

    joined = " ".join(result.important_clauses).lower()
    assert "ninety days" in joined and "lucknow" in joined
    categories = {hit["category"] for hit in result.structured_data["critical_clauses"]}
    assert {"termination", "jurisdiction"} <= categories
    pages = {
        hit["category"]: hit["page"]
        for hit in result.structured_data["critical_clauses"]
        if hit["category"] in {"termination", "jurisdiction"}
    }
    assert pages["termination"] == 13
    assert pages["jurisdiction"] == 14


# ------------------------------------------------- explicit partial / fallback


def test_failed_sections_are_disclosed_and_never_claimed_as_reviewed() -> None:
    def flaky(prompt: str) -> LLMResponse:
        if _is_synthesis(prompt):
            return _ok(_synthesis_payload())
        if "exclusive jurisdiction" in prompt:  # the last section
            return _error("provider_error")
        return _ok(_segment_payload(_document_text(prompt)))

    service, _ = _service(flaky, _long_rows())
    result = _analyze(service)

    assert result.analysis_status == "partial"
    assert result.warning is not None and "partial" in result.warning.lower()
    assert result.coverage is not None and not result.coverage.fully_reviewed
    assert result.coverage.pages_not_analyzed
    assert 14 in result.coverage.pages_not_analyzed
    assert any("did not cover" in item and "14" in item for item in result.limitations)
    # The model never saw page 14, but the keyword scan still found its clause.
    assert "lucknow" in " ".join(result.important_clauses).lower()
    # No overclaim: confidence is scaled down by the unanalysed share.
    assert result.confidence < 0.9


def test_a_failed_synthesis_still_returns_the_section_findings_as_partial() -> None:
    def no_synthesis(prompt: str) -> LLMResponse:
        if _is_synthesis(prompt):
            return _error("timeout")
        return _ok(_segment_payload(_document_text(prompt)))

    service, _ = _service(no_synthesis, _long_rows())
    result = _analyze(service)

    assert result.analysis_status == "partial"
    assert {"Termination", "Jurisdiction"} <= {c.name for c in result.analyzed_clauses}
    assert any("final cross-section summary" in item for item in result.limitations)


def test_total_llm_failure_is_an_explicit_fallback_not_a_silent_one() -> None:
    service, _ = _service(lambda prompt: _error("timeout"), _long_rows())
    result = _analyze(service)

    assert result.analysis_status == "fallback"
    assert result.analysis_method == "deterministic_extraction"
    assert result.warning == FALLBACK_WARNING
    assert "not a complete AI legal analysis" in result.warning
    assert result.structured_data["analysis_source"] == "deterministic_fallback"
    assert any("timed out" in item for item in result.limitations)
    # Basic extraction still finds the end-of-document clauses.
    assert "lucknow" in " ".join(result.important_clauses).lower()


def test_segment_cap_pages_are_reported_not_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "document_analysis_max_segments", 2)
    service, llm = _service(_happy_handler, _long_rows())
    result = _analyze(service)

    assert result.analysis_status == "partial"
    assert sum(1 for p in llm.prompts if _is_segment(p)) == 2
    assert result.coverage is not None
    assert result.coverage.segments_failed == result.coverage.segments_total - 2
    assert 14 in result.coverage.pages_not_analyzed
    assert any("section limit" in item for item in result.limitations)


def test_no_time_left_is_reported_as_a_budget_limit_not_a_crash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.services import document_analysis_pipeline as pipeline_module

    monkeypatch.setattr(pipeline_module, "has_time_for", lambda *_a, **_k: False)
    service, llm = _service(_happy_handler, _long_rows())
    result = _analyze(service)

    assert llm.prompts == []
    assert result.analysis_status == "fallback"
    assert any("time budget" in item for item in result.limitations)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (_error("timeout"), "timed out"),
        (_error("rate_limit"), "rate limiting"),
        (_error("auth"), "rejected the credentials"),
        (LLMResponse(content="not json at all", model="t", provider="t"), "unreadable reply"),
        (LLMResponse(content="   ", model="t", provider="t"), "empty reply"),
        (LLMResponse(content="[1, 2]", model="t", provider="t"), "unreadable reply"),
    ],
)
def test_every_provider_failure_mode_is_classified_for_the_user(
    response: LLMResponse, expected: str
) -> None:
    service, _ = _service(lambda prompt: response)
    result = asyncio.run(
        service.analyze(DocumentAnalysisRequest(text="Rent is payable on 01/02/2026."))
    )
    assert result.analysis_status == "fallback"
    assert any(expected in item for item in result.limitations), result.limitations


def test_a_provider_exception_degrades_to_fallback_instead_of_a_500() -> None:
    def explode(prompt: str) -> LLMResponse:
        raise RuntimeError("SECRET-KEY-123 leaked in message")

    service, _ = _service(explode)
    result = asyncio.run(service.analyze(DocumentAnalysisRequest(text="Short agreement text.")))
    assert result.analysis_status == "fallback"
    assert "SECRET-KEY-123" not in json.dumps(result.model_dump())


def test_a_transient_failure_is_retried_before_giving_up(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "document_analysis_segment_retries", 1)
    calls = {"n": 0}

    def flaky_once(prompt: str) -> LLMResponse:
        calls["n"] += 1
        if calls["n"] == 1:
            return _error("rate_limit")
        return _ok(
            {
                "executive_summary": "ok",
                "legal_summary": "ok",
                "important_clauses": [],
                "important_dates": [],
                "important_names": [],
                "important_sections": [],
                "key_risks": [],
                "action_items": [],
                "missing_information": [],
                "structured_data": {},
                "confidence": 0.8,
            }
        )

    service, _ = _service(flaky_once)
    result = asyncio.run(service.analyze(DocumentAnalysisRequest(text="Short agreement text.")))
    assert calls["n"] == 2
    assert result.analysis_status == "completed"


def test_a_short_document_stays_a_single_pass_completed_analysis() -> None:
    def single(prompt: str) -> LLMResponse:
        assert not _is_segment(prompt)
        return _ok(
            {
                "executive_summary": "Short.",
                "legal_summary": "Short.",
                "important_clauses": [],
                "important_dates": [],
                "important_names": [],
                "important_sections": [],
                "key_risks": [],
                "action_items": [],
                "missing_information": [],
                "structured_data": {},
                "confidence": 0.7,
            }
        )

    service, llm = _service(single)
    result = asyncio.run(
        service.analyze(
            DocumentAnalysisRequest(text="Either party may terminate on thirty days notice.")
        )
    )
    assert result.analysis_method == "llm_single_pass"
    assert result.analysis_status == "completed"
    assert len(llm.prompts) == 1
    assert result.coverage is not None and result.coverage.fully_reviewed
    # The single pass also gets the keyword scan's critical-clause hits.
    assert any("terminat" in item.lower() for item in result.important_clauses)


def test_conflicting_values_are_reported_not_resolved() -> None:
    def with_conflict(prompt: str) -> LLMResponse:
        if _is_synthesis(prompt):
            payload = _synthesis_payload()
            payload["conflicts"] = ["Notice period is 30 days (p.3) but 90 days (p.13)."]
            return _ok(payload)
        return _ok(_segment_payload(_document_text(prompt)))

    service, _ = _service(with_conflict, _long_rows())
    result = _analyze(service)
    assert result.structured_data["conflicts"] == [
        "Notice period is 30 days (p.3) but 90 days (p.13)."
    ]
