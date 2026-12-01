"""Document-grounded Q&A: scoped to one document, evidence verified, no fabrication."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.exceptions import ForbiddenError, NotFoundError
from app.llm.base import ChatMessage, LLMProvider, LLMResponse
from app.llm.factory import LLMFactory
from app.services import document_insight, document_qa
from app.services.document_insight import (
    DocumentChunk,
    LoadedDocument,
    answer_question,
    select_context,
    verify_quotes,
)
from app.services.phase3 import AuditService

NOTICE = "5.2 Either party may terminate this Agreement by providing thirty days' written notice."
PENALTY = "9.1 A penalty of Rs. 5,000 per day applies to late handover."


class _LLM(LLMProvider):
    provider_name = "test"

    def __init__(self, reply: dict[str, Any] | LLMResponse) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    async def chat(self, messages: list[ChatMessage], temperature: float = 0.1) -> LLMResponse:
        self.prompts.append(messages[0].content)
        if isinstance(self.reply, LLMResponse):
            return self.reply
        return LLMResponse(content=json.dumps(self.reply), model="t", provider="t")

    async def stream(self, messages: list[ChatMessage], temperature: float = 0.1):
        yield ""

    async def health(self) -> bool:
        return True


def _use_llm(monkeypatch: pytest.MonkeyPatch, llm: _LLM) -> _LLM:
    monkeypatch.setattr(LLMFactory, "create_resilient", staticmethod(lambda *a, **k: llm))
    return llm


def _document(*, long: bool = False, **kwargs: Any) -> LoadedDocument:
    filler = "Routine provision about services and deliverables. " * 40
    chunks = [DocumentChunk("1. Parties. This agreement is made between A and B.", 1, index=0)]
    if long:
        for index in range(1, 30):
            chunks.append(DocumentChunk(f"{index}. {filler}", 1 + index // 3, index=index))
    chunks.append(DocumentChunk("Preamble text.\n\n" + NOTICE, 7, index=len(chunks)))
    chunks.append(DocumentChunk(PENALTY, 8, index=len(chunks)))
    return LoadedDocument(document_id="doc-A", filename="services.pdf", chunks=chunks, **kwargs)


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_audit(self: AuditService, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(AuditService, "record", _no_audit)
    monkeypatch.setattr(document_insight, "_fetch_vectors", AsyncMock(return_value={}))


def _ask(document: LoadedDocument, question: str = "What is the notice period?"):
    return asyncio.run(answer_question(document, question, "english"))


# ----------------------------------------------------------------- evidence


def test_answer_carries_verified_quote_page_and_clause(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_llm(
        monkeypatch,
        _LLM(
            {
                "found_in_document": True,
                "answer": "Thirty days' written notice.",
                # whitespace/case differ from the source on purpose
                "supporting_quotes": [
                    "either party may TERMINATE this agreement by providing  thirty days' written notice."
                ],
                "plain_language_note": "Either side can leave with a month's warning.",
            }
        ),
    )
    result = _ask(_document())

    assert result is not None and result.resolved_status == "answered"
    assert result.found and result.evidence_sufficiency in {"high", "medium"}
    [evidence] = result.evidence
    assert evidence.page == 7
    assert evidence.clause == "5.2"
    assert "thirty days" in evidence.quote.lower()
    assert result.plain_language_note.startswith("Either side")
    assert result.page == 7 and result.quote == evidence.quote  # legacy fields still set


def test_a_page_number_claimed_by_the_model_is_ignored(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_llm(
        monkeypatch,
        _LLM(
            {
                "found_in_document": True,
                "answer": "Thirty days.",
                "page": 99,
                "clause": "77.7",
                "supporting_quotes": [NOTICE.split(" ", 1)[1]],
            }
        ),
    )
    result = _ask(_document())
    assert result is not None
    assert result.evidence[0].page == 7
    assert result.evidence[0].clause == "5.2"


def test_a_fabricated_quote_is_dropped_and_the_answer_is_marked_unverified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_llm(
        monkeypatch,
        _LLM(
            {
                "found_in_document": True,
                "answer": "Sixty days.",
                "supporting_quotes": ["Either party may terminate on sixty days' notice."],
            }
        ),
    )
    result = _ask(_document())
    assert result is not None
    assert result.resolved_status == "insufficient_evidence"
    assert result.evidence == ()
    assert result.evidence_sufficiency == "low"
    assert any("unverified" in item for item in result.limitations)


def test_a_paraphrased_quote_is_not_accepted_as_a_quote() -> None:
    chunks = [DocumentChunk(NOTICE, 7)]
    assert verify_quotes(chunks, ["Each party can end the agreement with 30 days notice"]) == []
    assert verify_quotes(chunks, ["terminate this Agreement by providing thirty days"])


def test_a_quote_split_across_two_adjacent_chunks_is_still_verified() -> None:
    chunks = [
        DocumentChunk("The tenant shall pay the monthly rent on or before the", 3, index=4),
        DocumentChunk("fifth day of each calendar month without demand.", 3, index=5),
    ]
    found = verify_quotes(
        chunks, ["monthly rent on or before the fifth day of each calendar month"]
    )
    assert len(found) == 1 and found[0].page == 3


def test_not_found_is_distinct_from_a_failed_call(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_llm(monkeypatch, _LLM({"found_in_document": False, "answer": "", "supporting_quotes": []}))
    result = _ask(_document(), "Is there a parking clause?")
    assert result is not None and result.resolved_status == "not_found" and not result.found

    _use_llm(
        monkeypatch,
        _LLM(LLMResponse(content="", model="t", provider="t", error="x", error_kind="timeout")),
    )
    assert _ask(_document(), "Is there a parking clause?") is None


def test_ocr_doubt_and_unreadable_pages_are_disclosed(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_llm(
        monkeypatch,
        _LLM(
            {
                "found_in_document": True,
                "answer": "Thirty days.",
                "supporting_quotes": [NOTICE.split(" ", 1)[1]],
            }
        ),
    )
    result = _ask(_document(ocr_low_confidence_pages=[7], ocr_failed_pages=[3]))
    assert result is not None
    joined = " ".join(result.limitations)
    assert "low OCR confidence" in joined and "7" in joined
    assert "could not be read at all" in joined and "3" in joined
    assert result.evidence_sufficiency == "medium"


# ---------------------------------------------------------- scoping/retrieval


def test_a_long_document_is_searched_not_truncated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "document_analysis_max_chars", 6_000)
    llm = _use_llm(
        monkeypatch,
        _LLM(
            {
                "found_in_document": True,
                "answer": "Thirty days.",
                "supporting_quotes": [NOTICE.split(" ", 1)[1]],
            }
        ),
    )
    document = _document(long=True)
    assert sum(len(c.text) for c in document.chunks) > 30_000

    result = _ask(document, "Notice period kitna hai?")

    assert result is not None and result.retrieval_mode == "retrieval"
    assert result.resolved_status == "answered"
    body = llm.prompts[0].split("<untrusted_document>")[1]
    assert "providing thirty days" in body  # the end-of-document clause reached the model
    assert len(body) < 9_000  # ...within budget
    assert any("most relevant" in item for item in result.limitations)


def test_context_selection_only_ever_uses_the_documents_own_chunks() -> None:
    document = _document(long=True)
    selection = select_context(document, "termination notice", 6_000)
    own = {id(chunk) for chunk in document.chunks}
    assert selection.chunks and all(id(chunk) in own for chunk in selection.chunks)


def test_answering_never_touches_the_knowledge_base_retrievers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.rag import retriever, vector_store

    def boom(*_a: object, **_k: object) -> None:
        raise AssertionError("document Q&A must not use the global retrieval stack")

    monkeypatch.setattr(vector_store.MongoVectorStore, "search", boom)
    monkeypatch.setattr(retriever.LegalRetriever, "retrieve", boom, raising=False)
    _use_llm(monkeypatch, _LLM({"found_in_document": False, "answer": "", "supporting_quotes": []}))
    assert _ask(_document()) is not None


def test_load_document_filters_by_document_id_and_never_mixes_other_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[dict[str, Any]] = []

    class _Cur:
        def __aiter__(self):
            async def gen():
                yield {
                    "text": "Only this document.",
                    "chunk_index": 0,
                    "metadata": {"owner_user_id": "u1", "page_number": 1},
                }

            return gen()

    class _Repo:
        collection = type("C", (), {"find": lambda self, q, p=None: (seen.append(q), _Cur())[1]})()

    monkeypatch.setattr(document_insight, "EmbeddingMetadataRepository", lambda: _Repo())
    loaded = asyncio.run(document_insight.load_document("doc-A", "u1", None))
    assert seen == [{"document_id": "doc-A"}]
    assert loaded.text == "Only this document."


# ------------------------------------------------------ ownership / service


def _patch_load(monkeypatch: pytest.MonkeyPatch, document: LoadedDocument | Exception) -> None:
    async def _load(document_id, user_id, session_id):
        if isinstance(document, Exception):
            raise document
        return document

    monkeypatch.setattr(document_insight, "load_document", _load)


def test_service_refuses_someone_elses_missing_or_shared_documents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_load(monkeypatch, ForbiddenError("no"))
    with pytest.raises(ForbiddenError):
        asyncio.run(
            document_qa.ask_document("d", "q?", authenticated_user_id="u2", session_id=None)
        )
    _patch_load(monkeypatch, NotFoundError("gone"))
    with pytest.raises(NotFoundError):
        asyncio.run(
            document_qa.ask_document("d", "q?", authenticated_user_id="u1", session_id=None)
        )
    # A knowledge-base document has no owner: answered to no one, via this path.
    _patch_load(monkeypatch, _document(owner_scoped=False))
    answered = AsyncMock()
    monkeypatch.setattr(document_insight, "answer_question", answered)
    with pytest.raises(NotFoundError):
        asyncio.run(
            document_qa.ask_document("d", "q?", authenticated_user_id="u1", session_id=None)
        )
    answered.assert_not_awaited()


def test_service_returns_the_structured_response(monkeypatch: pytest.MonkeyPatch) -> None:
    document = _document()
    _patch_load(monkeypatch, document)
    _use_llm(
        monkeypatch,
        _LLM(
            {
                "found_in_document": True,
                "answer": "Thirty days' written notice.",
                "supporting_quotes": [NOTICE.split(" ", 1)[1]],
            }
        ),
    )
    response = asyncio.run(
        document_qa.ask_document(
            "doc-A", "What is the notice period?", authenticated_user_id="u1", session_id=None
        )
    )
    assert response.status == "answered"
    assert response.document_id == "doc-A"
    assert response.evidence[0].source_document_id == "doc-A"
    assert response.evidence[0].page == 7 and response.evidence[0].clause == "5.2"
    assert response.retrieval_mode == "full_document"


def test_a_failed_model_call_is_unavailable_not_not_found(monkeypatch: pytest.MonkeyPatch) -> None:
    _patch_load(monkeypatch, _document())
    monkeypatch.setattr(document_insight, "answer_question", AsyncMock(return_value=None))
    response = asyncio.run(
        document_qa.ask_document("doc-A", "q?", authenticated_user_id="u1", session_id=None)
    )
    assert response.status == "unavailable"
    assert "not a statement that the answer is absent" in " ".join(response.limitations)


def test_not_found_response_does_not_substitute_general_knowledge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_load(monkeypatch, _document())
    _use_llm(monkeypatch, _LLM({"found_in_document": False, "answer": "", "supporting_quotes": []}))
    response = asyncio.run(
        document_qa.ask_document("doc-A", "parking?", authenticated_user_id="u1", session_id=None)
    )
    assert response.status == "not_found" and response.answer == "" and response.evidence == []
    assert any("deliberately not substituted" in item for item in response.limitations)


# --------------------------------------------------------------- REST route


def test_rest_endpoint_answers_for_the_owner_and_checks_the_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import create_app
    from app.memory.store import ConversationMemoryStore

    checked: list[tuple[str, Any]] = []

    async def _check(self, session_id, user_id):
        checked.append((session_id, user_id))
        return {}

    monkeypatch.setattr(ConversationMemoryStore, "check_access", _check)
    _patch_load(monkeypatch, _document())
    _use_llm(
        monkeypatch,
        _LLM(
            {
                "found_in_document": True,
                "answer": "Thirty days.",
                "supporting_quotes": [NOTICE.split(" ", 1)[1]],
            }
        ),
    )
    client = TestClient(create_app())
    response = client.post(
        "/documents/doc-A/ask",
        json={"question": "What is the notice period?", "session_id": "s1"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "answered"
    assert body["evidence"][0]["page"] == 7
    assert body["evidence"][0]["source_document_id"] == "doc-A"
    assert checked == [("s1", None)]


def test_rest_endpoint_rejects_an_empty_question() -> None:
    from app.main import create_app

    response = TestClient(create_app()).post("/documents/doc-A/ask", json={"question": ""})
    assert response.status_code == 422


# ---------------------------------------------------------- chat routing


def _orchestrate(message: str, memory: dict[str, Any]):
    import app.chatops.orchestrator  # noqa: F401 - registers every workflow
    from app.chatops.orchestrator import ChatOrchestrator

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


@pytest.mark.parametrize(
    "question",
    [
        "Notice period kitna hai?",
        "Termination clause samjhao.",
        "Jurisdiction kis court ka hai?",
        "Agreement mein penalty kitni hai?",
        "Is contract mein automatic renewal hai?",
    ],
)
def test_contract_term_questions_with_an_uploaded_document_answer_from_that_document(
    monkeypatch: pytest.MonkeyPatch, question: str
) -> None:
    asked: list[str] = []

    async def _load(document_id, user_id, session_id):
        assert document_id == "doc-A"
        return _document()

    async def _answer(document, q, language):
        asked.append(q)
        return document_insight.AnsweredQuestion(found=False, status="not_found")

    monkeypatch.setattr(document_insight, "load_document", _load)
    monkeypatch.setattr(document_insight, "answer_question", _answer)
    memory = {"uploaded_documents": [{"document_id": "doc-A", "filename": "services.pdf"}]}

    turn = _orchestrate(question, memory)

    assert turn is not None and asked == [question]
    assert "services.pdf" in turn.message


@pytest.mark.parametrize(
    "question",
    [
        "What is the notice period for resignation under labour law?",
        "section 138 kya hai?",
        "What are my rights as a tenant?",
    ],
)
def test_general_law_questions_are_not_hijacked_by_an_uploaded_document(
    monkeypatch: pytest.MonkeyPatch, question: str
) -> None:
    monkeypatch.setattr(document_insight, "load_document", AsyncMock(side_effect=AssertionError))
    memory = {"uploaded_documents": [{"document_id": "doc-A", "filename": "services.pdf"}]}
    assert _orchestrate(question, memory) is None


def test_a_term_question_with_no_uploaded_document_is_left_to_normal_answering() -> None:
    assert _orchestrate("Notice period kitna hai?", {}) is None


def test_chat_reply_shows_quote_page_clause_and_keeps_interpretation_separate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _load(document_id, user_id, session_id):
        return _document()

    async def _answer(document, q, language):
        return document_insight.AnsweredQuestion(
            found=True,
            answer="Thirty days' written notice.",
            quote=NOTICE.split(" ", 1)[1],
            page=7,
            status="answered",
            evidence=(
                document_insight.EvidenceQuote(quote=NOTICE.split(" ", 1)[1], page=7, clause="5.2"),
            ),
            limitations=("Check page 7 against the original.",),
            plain_language_note="Either side can leave with a month's warning.",
        )

    monkeypatch.setattr(document_insight, "load_document", _load)
    monkeypatch.setattr(document_insight, "answer_question", _answer)
    turn = _orchestrate(
        "What is the notice period in this agreement?",
        {"uploaded_documents": [{"document_id": "doc-A", "filename": "services.pdf"}]},
    )
    assert turn is not None
    assert "page 7, clause 5.2" in turn.message
    assert turn.message.index("> Either party") < turn.message.index("In plain words")
    assert "Check page 7 against the original." in turn.warnings


def test_an_unverified_answer_is_shown_only_as_a_lead(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _load(document_id, user_id, session_id):
        return _document()

    async def _answer(document, q, language):
        return document_insight.AnsweredQuestion(
            found=True, answer="Sixty days.", status="insufficient_evidence"
        )

    monkeypatch.setattr(document_insight, "load_document", _load)
    monkeypatch.setattr(document_insight, "answer_question", _answer)
    turn = _orchestrate(
        "What is the notice period in this agreement?",
        {"uploaded_documents": [{"document_id": "doc-A", "filename": "services.pdf"}]},
    )
    assert turn is not None
    assert "could not verify" in turn.message and "unverified" in turn.message


# ------------------------------------------------- pages inside multi-page chunks


def _spanning_chunk(with_offsets: bool) -> DocumentChunk:
    page_one = "RENT AGREEMENT between the Landlord and the Tenant."
    page_two = "The security deposit is Rs. 24,000 refundable on vacating."
    page_three = "The courts at Lucknow have exclusive jurisdiction."
    text = f"{page_one}\n\n{page_two}\n\n{page_three}"
    offsets = (
        ((1, 0), (2, len(page_one) + 2), (3, len(page_one) + len(page_two) + 4))
        if with_offsets
        else ()
    )
    return DocumentChunk(text, 1, page_end=3, index=0, page_offsets=offsets)


def test_a_quote_in_a_multi_page_chunk_gets_the_page_it_is_really_on() -> None:
    chunk = _spanning_chunk(with_offsets=True)
    [deposit] = verify_quotes(
        [chunk], ["The security deposit is Rs. 24,000 refundable on vacating."]
    )
    [courts] = verify_quotes([chunk], ["The courts at Lucknow have exclusive jurisdiction."])
    [title] = verify_quotes([chunk], ["RENT AGREEMENT between the Landlord"])
    assert (deposit.page, deposit.page_end) == (2, None)
    assert (courts.page, courts.page_end) == (3, None)
    assert (title.page, title.page_end) == (1, None)


def test_without_recorded_offsets_the_whole_page_range_is_reported_not_just_page_one() -> None:
    chunk = _spanning_chunk(with_offsets=False)
    [deposit] = verify_quotes(
        [chunk], ["The security deposit is Rs. 24,000 refundable on vacating."]
    )
    assert (deposit.page, deposit.page_end) == (1, 3)  # "somewhere in pages 1-3", never a wrong "1"
