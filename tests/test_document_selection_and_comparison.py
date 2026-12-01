"""Choosing between uploads, and comparing two without guessing or leaking."""

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

import app.chatops.orchestrator  # noqa: F401 - registers every workflow
from app.chatops import selection
from app.chatops.orchestrator import ChatOrchestrator
from app.chatops.workflows import documents
from app.core.exceptions import ForbiddenError, NotFoundError
from app.memory.store import ConversationMemoryStore
from app.services import document_comparison, document_insight
from app.services.document_insight import DocumentChunk, LoadedDocument
from app.services.document_service import DocumentService

NOTICE = "Either party may terminate this Agreement by giving thirty days written notice."
PAYMENT = "The tenant shall pay monthly rent of Rs. 12,000 on or before the 5th of each month."
LONG = " Routine provision about the premises and the parties. " * 14


def _doc(document_id: str, filename: str, sentences: list[str], **extra: Any) -> LoadedDocument:
    chunks = [
        DocumentChunk(sentence + LONG, page_number=index, index=index)
        for index, sentence in enumerate(sentences, start=1)
    ]
    return LoadedDocument(document_id=document_id, filename=filename, chunks=chunks, **extra)


# ---------------------------------------------------------------- selection


def test_an_ordinal_that_does_not_exist_is_not_silently_mapped_to_another_document() -> None:
    assert selection.ordinal_out_of_range("dusra agreement ka summary do", 1)
    assert selection.ordinal_out_of_range("second document please", 1)
    assert not selection.ordinal_out_of_range("pehla agreement", 2)
    # An ordinal about a CLAUSE is not a request for another upload.
    assert not selection.ordinal_out_of_range("what does the second clause say", 1)


def _orchestrate(message: str, memory: dict[str, Any]):
    return asyncio.run(
        ChatOrchestrator().handle_turn(
            session_id="s1",
            message=message,
            language="english",
            memory=memory,
            authenticated_user_id="u1",
            claims={"sub": "u1", "role": "user"},
        )
    )


def _two_documents() -> dict[str, Any]:
    return {
        "uploaded_documents": [
            {"document_id": "doc-a", "filename": "rent-agreement.pdf"},
            {"document_id": "doc-b", "filename": "loan-contract.pdf"},
        ],
        "last_uploaded_document_id": "doc-b",
    }


@pytest.fixture
def summaries(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Records which document each summary was actually produced from."""
    loaded: list[str] = []

    async def _load(document_id, user_id, session_id):
        loaded.append(document_id)
        return _doc(document_id, f"{document_id}.pdf", [PAYMENT])

    class _Service:
        async def analyze(self, request, authenticated_user_id=None):
            return SimpleNamespace(
                executive_summary=f"Summary of {request.document_id}",
                important_dates=[],
                important_names=[],
                missing_information=[],
                limitations=[],
                warning=None,
            )

    monkeypatch.setattr(documents.document_insight, "load_document", _load)
    monkeypatch.setattr(documents, "DocumentService", _Service)
    return loaded


def test_pehla_and_dusra_map_to_the_actual_documents_in_this_conversation(
    summaries: list[str],
) -> None:
    first = _orchestrate("pehla agreement ka summary do", _two_documents())
    assert first is not None and "Summary of doc-a" in first.message
    second = _orchestrate("dusra agreement ka summary do", _two_documents())
    assert second is not None and "Summary of doc-b" in second.message
    assert summaries == ["doc-a", "doc-b"]


def test_a_reference_to_a_document_that_does_not_exist_asks_instead_of_guessing(
    summaries: list[str],
) -> None:
    memory = {
        "uploaded_documents": [{"document_id": "doc-a", "filename": "rent-agreement.pdf"}],
        "last_uploaded_document_id": "doc-a",
    }
    turn = _orchestrate("dusra agreement ka summary do", memory)
    assert turn is not None
    assert "You have 1 document in this chat" in turn.message
    assert "Which document did you mean?" in turn.message
    assert summaries == []  # nothing was read from the wrong file


def test_an_ambiguous_name_asks_which_document(summaries: list[str]) -> None:
    memory = {
        "uploaded_documents": [
            {"document_id": "doc-a", "filename": "rent-agreement.pdf"},
            {"document_id": "doc-b", "filename": "sale-agreement.pdf"},
        ],
        "last_uploaded_document_id": "doc-b",
    }
    turn = _orchestrate("agreement ka summary do", memory)
    assert turn is not None and "Which document did you mean?" in turn.message
    assert summaries == []


# --------------------------------------------------------- active document


def _service_with(record: dict[str, Any] | None, memory: dict[str, Any] | None = None):
    service = DocumentService(llm=MagicMock())
    service.documents = MagicMock()
    service.documents.find_by_id = AsyncMock(return_value=record)
    service.memory = MagicMock()
    service.memory.load = AsyncMock(return_value=memory if memory is not None else {})
    service.memory.update = AsyncMock(return_value={})
    return service


def test_the_owner_can_make_any_of_their_documents_active() -> None:
    record = {"_id": "doc-x", "owner_user_id": "u1", "original_filename": "lease.pdf"}
    service = _service_with(record, {"uploaded_documents": [], "last_uploaded_document_id": None})
    chosen = asyncio.run(service.set_active("s2", "doc-x", "u1"))
    assert chosen == {"active_document_id": "doc-x", "filename": "lease.pdf"}
    update = service.memory.update.await_args.kwargs
    assert update["last_uploaded_document_id"] == "doc-x"
    # A document from another session of the same account joins this conversation.
    assert [d["document_id"] for d in update["uploaded_documents"]] == ["doc-x"]


def test_nobody_can_activate_someone_elses_shared_or_deleted_documents() -> None:
    with pytest.raises(ForbiddenError):
        asyncio.run(
            _service_with({"_id": "d", "owner_user_id": "u1"}).set_active("s", "d", "intruder")
        )
    with pytest.raises(NotFoundError):  # a knowledge-base document has no owner
        asyncio.run(_service_with({"_id": "kb"}).set_active("s", "kb", "u1"))
    with pytest.raises(NotFoundError):
        asyncio.run(_service_with(None).set_active("s", "gone", "u1"))
    with pytest.raises(NotFoundError):
        asyncio.run(
            _service_with(
                {"_id": "d", "owner_user_id": "u1", "deletion_state": "partial"}
            ).set_active("s", "d", "u1")
        )


def test_active_and_listing_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import create_app

    async def _check(self, session_id, user_id):
        return {}

    async def _load(self, session_id):
        return {"last_uploaded_document_id": "doc-2"}

    monkeypatch.setattr(ConversationMemoryStore, "check_access", _check)
    monkeypatch.setattr(ConversationMemoryStore, "load", _load)
    monkeypatch.setattr(
        DocumentService,
        "list_owned",
        AsyncMock(
            return_value=[
                {"document_id": "doc-1", "filename": "a.pdf", "status": "indexed"},
                {"document_id": "doc-2", "filename": "b.pdf", "status": "indexed"},
            ]
        ),
    )
    monkeypatch.setattr(
        DocumentService,
        "set_active",
        AsyncMock(return_value={"active_document_id": "doc-1", "filename": "a.pdf"}),
    )
    client = TestClient(create_app())
    listing = client.get("/documents", params={"session_id": "s1"}).json()
    assert listing["active_document_id"] == "doc-2"
    assert [d["active"] for d in listing["documents"]] == [False, True]
    chosen = client.post("/documents/active", json={"session_id": "s1", "document_id": "doc-1"})
    assert chosen.status_code == 200 and chosen.json()["active_document_id"] == "doc-1"


# --------------------------------------------------------------- comparison


def test_a_clause_missing_from_a_fully_read_document_is_a_real_absence() -> None:
    old = _doc("old", "v1.pdf", [NOTICE, PAYMENT])
    new = _doc("new", "v2.pdf", [PAYMENT])
    result = document_comparison.compare(old, new)
    removed = next(i for i in result.items if i.change_type == "removed")
    assert removed.aspect in {"termination", "notice_period"}
    assert removed.absence_certainty == "not_in_extracted_text"
    assert "read in full" in removed.evidence_warning
    assert removed.old_page == 1  # quoted with the page it was read from


def test_a_clause_missing_from_a_poorly_extracted_document_is_flagged_as_an_extraction_gap() -> (
    None
):
    old = _doc("old", "v1.pdf", [NOTICE, PAYMENT])
    new = _doc("new", "v2.pdf", [PAYMENT], ocr_failed_pages=[3], ocr_low_confidence_pages=[2])
    result = document_comparison.compare(old, new)
    removed = next(i for i in result.items if i.change_type == "removed")
    assert removed.absence_certainty == "extraction_incomplete"
    assert "page(s) 3 could not be read" in removed.evidence_warning
    assert "extraction gap rather than a real difference" in removed.evidence_warning
    assert any("v2.pdf" in note and "extraction rather than" in note for note in result.unresolved)


def test_a_quote_from_a_low_confidence_page_carries_a_warning() -> None:
    old = _doc("old", "v1.pdf", [PAYMENT])
    new = _doc(
        "new",
        "v2.pdf",
        ["The tenant shall pay monthly rent of Rs. 15,000 on or before the 5th of each month."],
        ocr_low_confidence_pages=[1],
    )
    changed = next(
        i for i in document_comparison.compare(old, new).items if i.change_type == "changed"
    )
    assert "Page 1 of the newer document" in changed.evidence_warning
    assert "estimated" in changed.evidence_warning


def test_dono_ko_compare_uses_the_two_documents_independently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded: list[str] = []
    texts = {
        "doc-a": _doc("doc-a", "v1.pdf", [NOTICE]),
        "doc-b": _doc("doc-b", "v2.pdf", [PAYMENT]),
    }

    async def _load(document_id, user_id, session_id):
        loaded.append(document_id)
        return texts[document_id]

    monkeypatch.setattr(documents.document_insight, "load_document", _load)
    turn = _orchestrate("in dono ko compare karo", _two_documents())
    assert turn is not None and turn.status == "completed"
    assert loaded == ["doc-a", "doc-b"]  # earlier first, each loaded on its own
    assert "v1.pdf → v2.pdf" in turn.message


def test_with_more_than_two_documents_comparison_asks_which(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        documents.document_insight, "load_document", AsyncMock(side_effect=AssertionError)
    )
    memory = {
        "uploaded_documents": [
            {"document_id": f"doc-{n}", "filename": f"file-{n}.pdf"} for n in range(3)
        ]
    }
    turn = _orchestrate("in dono ko compare karo", memory)
    assert turn is not None and "earlier version" in turn.message


# ---------------------------------------------------------- REST comparison


@pytest.fixture
def rest(monkeypatch: pytest.MonkeyPatch):
    from app.main import create_app

    async def _check(self, session_id, user_id):
        return {}

    monkeypatch.setattr(ConversationMemoryStore, "check_access", _check)
    return TestClient(create_app())


def test_compare_endpoint_returns_a_structured_page_level_comparison(
    rest: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = {
        "a": _doc("a", "v1.pdf", [NOTICE, PAYMENT]),
        "b": _doc("b", "v2.pdf", [PAYMENT]),
    }

    async def _load(document_id, user_id, session_id):
        return docs[document_id]

    monkeypatch.setattr(document_insight, "load_document", _load)
    response = rest.post(
        "/documents/compare", json={"document_ids": ["a", "b"], "session_id": "s1"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["old_document_id"], body["new_document_id"]) == ("a", "b")
    removed = [i for i in body["items"] if i["change_type"] == "removed"]
    assert removed and removed[0]["old_page"] == 1
    assert removed[0]["absence_certainty"] == "not_in_extracted_text"


def test_compare_endpoint_refuses_the_same_foreign_or_shared_documents(
    rest: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    same = rest.post("/documents/compare", json={"document_ids": ["a", "a"]})
    assert same.status_code == 400

    async def _foreign(document_id, user_id, session_id):
        if document_id == "theirs":
            raise ForbiddenError("no")
        return _doc(document_id, "mine.pdf", [PAYMENT])

    monkeypatch.setattr(document_insight, "load_document", _foreign)
    forbidden = rest.post("/documents/compare", json={"document_ids": ["mine", "theirs"]})
    assert forbidden.status_code == 403

    async def _shared(document_id, user_id, session_id):
        return _doc(document_id, "kb.pdf", [PAYMENT], owner_scoped=document_id != "kb")

    monkeypatch.setattr(document_insight, "load_document", _shared)
    shared = rest.post("/documents/compare", json={"document_ids": ["mine", "kb"]})
    assert shared.status_code == 404

    wrong_count = rest.post("/documents/compare", json={"document_ids": ["only-one"]})
    assert wrong_count.status_code == 422
