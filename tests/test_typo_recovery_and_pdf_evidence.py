import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.api.upload import original_document
from app.core.config import settings
from app.core.exceptions import ForbiddenError, NotFoundError
from app.language.typo_tolerance import normalize_for_routing
from app.rag.query_recovery import recovery_query


@pytest.mark.parametrize(
    "text, expected",
    [
        ("eplain this agreemnt", "explain this agreement"),
        ("consumer complant kaise kru", "consumer complaint"),
        ("exlpain the document", "explain the document"),
        ("जमानतत कैसे मिलेगी", "जमानत"),
    ],
)
def test_safe_typo_search_copy(text, expected):
    result = normalize_for_routing(text)
    assert result.original == text
    assert expected in result.normalized_for_routing
    assert text in result.retrieval_query


@pytest.mark.parametrize("text", ["Consumer complaint kaise karu", "mujhe complaint karni hai"])
def test_valid_hinglish_verb_forms_are_not_ambiguous(text):
    result = normalize_for_routing(text)
    assert not result.control_ambiguities
    assert result.normalized_for_routing == text


@pytest.mark.parametrize(
    "text",
    [
        "Name: exlpain\nAddress: agreemnt road 42\nSection १३८ invoice INV-2026/8",
        'Rajesh Sharma paid ₹12,000 on 10/10/2026; "exlpain agreemnt"',
        "name: जमानतत\nपता: जमानतत नगर १२",
    ],
)
def test_factual_spans_remain_exact(text):
    assert normalize_for_routing(text).normalized_for_routing == text


def test_search_recovery_is_bounded_and_keeps_numbers():
    result = recovery_query("chek bouns secshun 138")
    assert "138" in result
    assert "cheque" in result
    assert recovery_query("unrecognised-topic-123") is None


def _record(monkeypatch, tmp_path, **changes):
    monkeypatch.setattr(settings, "upload_storage_dir", tmp_path)
    record = {"filename": "stored.pdf", "owner_user_id": "owner", **changes}
    service = SimpleNamespace(documents=SimpleNamespace(find_by_id=AsyncMock(return_value=record)))
    monkeypatch.setattr("app.api.upload.DocumentService", lambda: service)
    return record


def test_original_pdf_requires_owner(monkeypatch, tmp_path):
    _record(monkeypatch, tmp_path)
    with pytest.raises(ForbiddenError):
        asyncio.run(original_document("doc", "session", "another-user"))


def test_original_pdf_never_serves_path_outside_uploads(monkeypatch, tmp_path):
    _record(monkeypatch, tmp_path, filename="../outside.pdf")
    with pytest.raises(NotFoundError):
        asyncio.run(original_document("doc", "session", "owner"))


def test_original_pdf_serves_existing_owned_file_inline(monkeypatch, tmp_path):
    _record(monkeypatch, tmp_path, original_filename="Agreement.pdf")
    (tmp_path / "stored.pdf").write_bytes(b"%PDF-1.4\n")
    response = asyncio.run(original_document("doc", "session", "owner"))
    assert response.media_type == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline;")


def test_original_pdf_rejects_shared_kb_file(monkeypatch, tmp_path):
    _record(monkeypatch, tmp_path, owner_user_id=None)
    with pytest.raises(NotFoundError):
        asyncio.run(original_document("doc", "session", None))


@pytest.mark.parametrize("has_irrelevant_hits", [False, True])
def test_second_search_preserves_ownership_and_jurisdiction_filters(has_irrelevant_hits):
    from app.schemas.chat import ChatRequest
    from app.schemas.common import RetrievedChunk
    from app.services.chat_service import ChatService

    service = ChatService()
    service.entity_extractor.extract = AsyncMock(return_value=SimpleNamespace(entities={}))
    service.recommendations.recommend = AsyncMock(return_value=None)
    pool = (
        [RetrievedChunk(chunk_id="irrelevant", text="irrelevant", score=0.01, metadata={})]
        if has_irrelevant_hits
        else []
    )
    service.retriever.retrieve = AsyncMock(return_value=("", pool))
    service.reranker.rerank = AsyncMock(return_value=[])
    query = "chek bouns secshun 138"
    matter = {"state_codes": ["MH"], "locality": "Mumbai"}
    asyncio.run(
        service._prepare_rag_context(
            query,
            "hinglish",
            ChatRequest(question=query),
            SimpleNamespace(intent="General Legal Query", legal_category="Civil Law"),
            {},
            "owned-session",
            "owned-user",
            {},
            matter,
        )
    )
    calls = service.retriever.retrieve.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["filters"] == calls[1].kwargs["filters"]
    assert calls[0].kwargs["matter_context"] == calls[1].kwargs["matter_context"] == matter


@pytest.mark.parametrize(
    "text, language, marker",
    [
        ("rent", "english", "draft a new rent agreement"),
        ("kiraya", "hinglish", "Aap naya rent agreement"),
        ("किराया", "hindi", "किराया समझौता"),
    ],
)
def test_bare_rent_topic_asks_which_workflow(text, language, marker):
    from app.intent.classifier import ConversationIntentClassifier

    match = ConversationIntentClassifier().classify(text, {}, language)
    assert match.intent == "Typo Clarification"
    assert marker in match.clarification_message


def test_rent_inside_a_real_question_is_not_intercepted():
    from app.intent.classifier import ConversationIntentClassifier

    match = ConversationIntentClassifier().classify("rent agreement kaise banaye", {}, "hinglish")
    assert match.intent != "Typo Clarification"


def test_state_only_provision_does_not_outrank_all_india_without_a_state():
    from app.rag.reranker import LegalReranker
    from app.schemas.common import RetrievedChunk

    def chunks():
        return [
            RetrievedChunk(
                chunk_id="state",
                text="bail organised crime",
                score=0.60,
                metadata={"applicability": "specific_states", "act_name": "MCOCA"},
            ),
            RetrievedChunk(
                chunk_id="central",
                text="bail regular",
                score=0.58,
                metadata={"applicability": "all_india", "act_name": "BNSS"},
            ),
        ]

    reranker = LegalReranker()
    plain = asyncio.run(reranker.rerank("bail", chunks()))
    scoped = asyncio.run(reranker.rerank("bail", chunks(), prefer_all_india=True))
    assert plain[0].chunk_id == "state"
    assert scoped[0].chunk_id == "central"
