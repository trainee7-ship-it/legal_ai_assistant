"""Fresh-25 audit: negated drafting, generic contract questions and follow-ups."""

import asyncio
from types import SimpleNamespace

import pytest

import app.chatops.orchestrator  # noqa: F401 -- register workflows
from app.chatops.orchestrator import ChatOrchestrator
from app.chatops.registry import best_match
from app.intent.classifier import ConversationIntentClassifier
from app.intent.followup_context import find_context_anchor, is_context_dependent
from app.services.chat_service import ChatService


@pytest.mark.parametrize(
    "message",
    [
        "Ab mere mixer wale case ke practical next steps batao, bina complaint draft kiye aur bina guaranteed result ka promise kiye.",
        "Show the next steps without drafting a notice.",
        "Explain the process, draft mat banao.",
        "अगले कदम बताओ, बिना ड्राफ्ट बनाए।",
        "Does signing a contract on plain paper automatically make it unenforceable in India, or do stamp duty and registration requirements depend on the document and state?",
    ],
)
def test_legal_questions_do_not_start_unrelated_workflows(message):
    assert best_match(message, "english") is None
    turn = asyncio.run(
        ChatOrchestrator().handle_turn(
            session_id="audit",
            message=message,
            language="english",
            memory={},
        )
    )
    assert turn is None
    intent = ConversationIntentClassifier().classify(message, {}, "english")
    assert intent.intent not in {"Draft Generation", "Document Analysis"}
    assert intent.intent != "Conversation Memory"


@pytest.mark.parametrize(
    "message,workflow",
    [
        ("Without drafting a new one, show my saved drafts", "saved_drafts"),
        ("मेरे saved drafts दिखाओ", "saved_drafts"),
        ("Show my saved drafts", "saved_drafts"),
        ("What does the document say about stamp duty?", "document_question"),
        ("Does this contract allow subletting?", "document_question"),
    ],
)
def test_positive_document_and_saved_draft_requests_still_route(message, workflow):
    match = best_match(message, "english")
    assert match is not None and match[0].name == workflow


@pytest.mark.parametrize(
    "anchor,question,label",
    [
        (
            "A customer paid my stationery shop by cheque, returned marked insufficient funds. What papers should I keep?",
            "Explain the notice and payment timeline for my cheque matter in three short points, without drafting a notice.",
            "Legal Explanation",
        ),
        (
            "Maine online mixer kharida jo band ho gaya. Consumer complaint ke liye kaunse proof chahiye?",
            "Usi mixer dispute mein seller dusre state mein hai. Kya complaint sirf seller ke shehar mein karni padegi?",
            "General Legal Information",
        ),
        (
            "मेरे भाई को चोरी के आरोप में गिरफ्तार किया गया है। गिरफ्तारी के बाद उसके अधिकार क्या हैं?",
            "उसी मामले में नियमित जमानत और अग्रिम जमानत का फर्क समझाइए। वह पुलिस हिरासत में है।",
            "Law Comparison",
        ),
        (
            "एक महिला घरेलू हिंसा के संरक्षण आदेश और निवास आदेश का अंतर पूछ रही है।",
            "उसी चर्चा में क्या अदालत से आर्थिक राहत भी मांगी जा सकती है?",
            "General Legal Information",
        ),
        (
            "I want municipal road expenditure records through RTI.",
            "For the same road-repair request, explain a first appeal versus a fresh RTI application.",
            "Law Comparison",
        ),
        (
            "मेरे भाई को चोरी के आरोप में गिरफ्तार किया गया है। उसके अधिकार बताइए।",
            "मेरे भाई के उसी मामले के जवाब को आसान हिंदी में छोटा करके बताइए।",
            "General Legal Information",
        ),
    ],
)
def test_audit_followups_preserve_the_user_matter_even_when_rewrite_fails(anchor, question, label):
    memory = {
        "messages": [
            {"role": "user", "content": anchor},
            {"role": "assistant", "content": "Previous answer."},
            {"role": "user", "content": question},
        ]
    }
    assert is_context_dependent(question)
    found = find_context_anchor(memory["messages"], question)
    assert found is not None and found.question == anchor
    assert ChatService._should_resolve_followup(label, question, memory)

    class FailedLLM:
        async def chat(self, *args, **kwargs):
            return SimpleNamespace(error="unavailable")

    service = ChatService.__new__(ChatService)
    service.llm = FailedLLM()
    resolved = asyncio.run(service._resolve_followup_question(question, memory))
    assert anchor in resolved and question in resolved
    assert ChatService._matter_query_for_followup(question, resolved, memory) == anchor


def test_hindi_chain_keeps_the_original_matter_not_just_the_last_followup():
    first = "मेरे भाई को चोरी के आरोप में गिरफ्तार किया गया है। उसके अधिकार बताइए।"
    previous = "उसी मामले में जमानत की प्रक्रिया क्या है?"
    question = "उसी मामले के लिए कौन से कागज़ चाहिए?"
    memory = [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": previous},
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": question},
    ]
    anchor = find_context_anchor(memory, question)
    assert anchor is not None and anchor.question == first
    assert anchor.intervening == (previous,)


def test_echoed_rewrite_does_not_drop_the_matter_retrieval_leg():
    question = (
        "Usi mixer dispute mein seller dusre state mein hai. Kya complaint yahan kar sakte hain?"
    )
    anchor = "Maine online mixer kharida jo band ho gaya. Consumer complaint ke liye proof batao."
    memory = {
        "messages": [
            {"role": "user", "content": anchor},
            {"role": "assistant", "content": "Answer"},
            {"role": "user", "content": question},
        ]
    }

    class EchoLLM:
        async def chat(self, *args, **kwargs):
            return SimpleNamespace(error=None, content=question)

    service = ChatService.__new__(ChatService)
    service.llm = EchoLLM()
    resolved = asyncio.run(service._resolve_followup_question(question, memory))
    assert resolved != question and anchor in resolved
    assert service._matter_query_for_followup(question, resolved, memory) == anchor


def test_rti_appeal_followup_retrieves_appeal_provision_before_application_route():
    from app.rag.query_rewriter import CONCEPT_SECTION_RULES

    question = "For the road-repair RTI request, explain the difference between a first appeal and a fresh application."
    act, sections = next(
        (act, sections)
        for pattern, act, sections, _ in CONCEPT_SECTION_RULES
        if pattern.search(question)
    )
    assert act == "RTI" and "19" in sections


@pytest.mark.parametrize(
    "question",
    ["Mera naam aur deposit amount batao", "Ab corrected deposit amount aur handover date batao"],
)
def test_genuine_fact_recall_is_preserved(question):
    memory = {"messages": [{"role": "assistant", "content": "Prior answer"}]}
    assert (
        ConversationIntentClassifier().classify(question, memory, "hinglish").intent
        == "Conversation Memory"
    )


def test_retry_notice_confidence_is_not_presented_as_high() -> None:
    from app.rag.chat_confidence import confidence_label
    from app.services.chat_service import _EXTRACTIVE_ANSWER_CONFIDENCE

    assert 0 < _EXTRACTIVE_ANSWER_CONFIDENCE
    assert confidence_label(_EXTRACTIVE_ANSWER_CONFIDENCE) == "Low"


def test_hindi_arrest_rights_rewrite_does_not_drop_bnss_procedure_sections() -> None:
    from app.rag.relevance import filter_relevant_context
    from app.schemas.common import RetrievedChunk

    question = "मेरे भाई को चोरी के आरोप में गिरफ्तार किया गया है। गिरफ्तारी के बाद अधिकार क्या हैं?"
    rewritten = (
        "arrest without warrant cognizable offence grounds of arrest rights of arrested person "
        "BNSS Section 35 theft dishonestly taking movable property Bharatiya Nyaya Sanhita Section 303"
    )

    def chunk(section: str, act: str) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=section,
            text=f"{section}. Person arrested shall be informed of the grounds of arrest.",
            score=0.8,
            metadata={"act_name": act, "section_number": section},
        )

    bnss = [chunk(s, "THE BHARA TIY A NAGARIK SURAKSHA SANHITA") for s in ("47", "48", "57")]
    kept = filter_relevant_context(question, rewritten, bnss, language="hindi")
    assert [c.chunk_id for c in kept] == ["47", "48", "57"]


def test_hindi_regular_vs_anticipatory_bail_in_custody_routes_to_bail_sections() -> None:
    from app.rag.query_rewriter import CONCEPT_SECTION_RULES, SmartQueryRewriter

    question = "उसी मामले में नियमित जमानत और अग्रिम जमानत का फर्क समझाइए। वह अभी पुलिस की हिरासत में है।"
    rewriter = SmartQueryRewriter()
    rewritten = rewriter.combine(rewriter.expand_queries(question))
    matched = next((r for r in CONCEPT_SECTION_RULES if r[0].search(rewritten)), None)
    assert matched is not None
    assert matched[1] == "BNSS"
    assert {"480", "482"} <= set(matched[2])


@pytest.mark.parametrize(
    "question",
    [
        "Mere employer ne do mahine ki salary nahi di. Main private company mein kaam karta hoon.",
        "My employer has not paid my wages for two months.",
    ],
)
def test_unpaid_salary_routes_to_code_on_wages_section_17(question: str) -> None:
    from app.rag.query_rewriter import CONCEPT_SECTION_RULES

    matched = next((r for r in CONCEPT_SECTION_RULES if r[0].search(question)), None)
    assert matched is not None
    assert matched[1] == "WAGES"
    assert "17" in matched[2]


@pytest.mark.parametrize(
    "message",
    ["हाँ", "हां, बनाइए", "ठीक है, जनरेट करें", "जी हाँ", "बना दो।", "haan kar do", "yes"],
)
def test_confirmation_words_include_devanagari(message: str) -> None:
    from app.drafting.conversation import _CONFIRMATION_WORD_PATTERN

    assert _CONFIRMATION_WORD_PATTERN.match(message)


@pytest.mark.parametrize("message", ["नहीं", "ठीक है लेकिन पता बदलो", "मेरा नाम रमेश है"])
def test_devanagari_non_confirmations_are_not_matched(message: str) -> None:
    from app.drafting.conversation import _CONFIRMATION_WORD_PATTERN

    assert not _CONFIRMATION_WORD_PATTERN.match(message)


def test_clean_generated_sections_keeps_user_supplied_dates_and_fir_sentence() -> None:
    from app.drafting.quality_policy import clean_generated_sections
    from app.drafting.templates import list_templates

    template = next(t for t in list_templates() if t.draft_id == "bail_application")
    fields = {
        "applicant_name": "Ramesh Kumar",
        "police_station": "Rohini North",
        "fir_number": "245/2026",
        "facts": "The applicant was arrested on 3 May 2026 in connection with a theft allegation.",
    }
    sentence = (
        "1. That the applicant was arrested on 3 May 2026 in connection with an allegation of theft "
        "registered vide FIR Number 245/2026 at Police Station Rohini North."
    )
    cleaned = clean_generated_sections(
        {"Facts of the Case": sentence}, fields, "english", "", template, "14 October 2026"
    )
    assert cleaned["Facts of the Case"] == sentence


def test_clean_generated_sections_still_strips_an_unsupplied_statute_year() -> None:
    from app.drafting.quality_policy import clean_generated_sections
    from app.drafting.templates import list_templates

    template = next(t for t in list_templates() if t.draft_id == "bail_application")
    fields = {"applicant_name": "Ramesh Kumar", "facts": "He was arrested."}
    invented = "That the offence is registered under the Indian Penal Code Act of 1860 mandatory."
    cleaned = clean_generated_sections(
        {"Facts of the Case": invented}, fields, "english", "", template, "14 October 2026"
    )
    assert "1860" not in cleaned["Facts of the Case"]


def test_sync_upload_rejects_a_file_above_the_sync_limit_with_an_async_hint() -> None:
    import io

    from starlette.datastructures import UploadFile

    from app.api import upload as upload_api
    from app.core.config import settings
    from app.core.exceptions import BadRequestError

    too_big = UploadFile(
        io.BytesIO(b"x"), size=(settings.sync_upload_max_mb + 1) * 1024 * 1024, filename="a.txt"
    )
    with pytest.raises(BadRequestError) as excinfo:
        asyncio.run(upload_api.upload(file=too_big, session_id=None, user_id="u1"))
    assert excinfo.value.details["async_endpoint"] == "/upload/async"


def test_draft_endpoint_detects_language_from_the_message(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.api import drafting as drafting_api
    from app.schemas.drafting import DraftMessageRequest

    seen: dict[str, str] = {}

    class FakeMemory:
        async def check_access(self, session_id: str, user_id: str | None) -> dict:
            return {}

        async def update(self, *args: object, **kwargs: object) -> dict:
            return {}

    class FakeEngine:
        async def handle_turn(self, session_id: str, message: str, language: str, memory: dict):
            seen["language"] = language

    monkeypatch.setattr(drafting_api, "ConversationMemoryStore", FakeMemory)
    monkeypatch.setattr(drafting_api, "DraftConversationEngine", FakeEngine)
    asyncio.run(
        drafting_api.draft_message(
            DraftMessageRequest(session_id="s1", message="मुझे जमानत अर्जी का ड्राफ्ट बनाना है"),
            user_id=None,
        )
    )
    assert seen["language"] == "hindi"
    asyncio.run(
        drafting_api.draft_message(
            DraftMessageRequest(
                session_id="s1", message="Draft a bail application", language="tamil"
            ),
            user_id=None,
        )
    )
    assert seen["language"] == "tamil"
