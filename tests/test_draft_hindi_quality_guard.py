import asyncio
from unittest.mock import AsyncMock

from app.drafting.engine import LegalDraftEngine
from app.drafting.fallback_phrases import phrase
from app.drafting.language_quality import audit_language_quality
from app.drafting.matrix_qa import EmptyLegalRetriever, synthetic_fields
from app.drafting.templates import get_template
from app.drafting.templates.base import structure_sections_for
from app.llm.base import LLMResponse
from app.schemas.drafting import DraftPreviewRequest


def _sectioned(content: str) -> str:
    return "\n\n".join(f"## {heading}\n{content}" for heading in structure_sections_for("Notice"))


def _request(language: str = "hindi") -> DraftPreviewRequest:
    template = get_template("legal_notice")
    assert template is not None
    return DraftPreviewRequest(
        draft_id=template.draft_id,
        language=language,
        fields=synthetic_fields(template, language),
    )


def test_hindi_legal_notice_generic_fallback_has_no_english_boilerplate() -> None:
    engine = LegalDraftEngine()
    template = get_template("legal_notice")
    assert template is not None

    subject = engine._subject_line_text(template, {}, "hindi")
    demand = phrase(
        "prayer_default_notice_demand",
        "hindi",
        "You are therefore called upon to comply with the demand and grant the relief set out in this notice.",
    )

    assert subject == "विधिक मांग के संबंध में कानूनी नोटिस"
    assert (
        demand
        == "अतः आपसे इस विधिक नोटिस में उल्लिखित मांग का अनुपालन कर अपेक्षित अनुतोष प्रदान करने की अपेक्षा की जाती है।"
    )
    assert not audit_language_quality(f"{subject}\n{demand}", "hindi")


def test_mixed_hindi_llm_reply_is_reasked_and_clean_retry_is_used() -> None:
    engine = LegalDraftEngine()
    engine.retriever = EmptyLegalRetriever()
    english = _sectioned(
        "The applicant respectfully requests appropriate relief under the law. " * 20
    )
    hindi = _sectioned("आवेदक उपलब्ध तथ्यों के आधार पर उचित राहत प्रदान करने का विनम्र अनुरोध करता है। " * 20)
    engine.llm.chat = AsyncMock(
        side_effect=[
            LLMResponse(content=english, model="test", provider="test"),
            LLMResponse(content=hindi, model="test", provider="test"),
        ]
    )

    response = asyncio.run(engine.preview(_request()))

    assert response.generation_mode == "llm"
    assert engine.llm.chat.await_count == 2
    assert not audit_language_quality(response.full_text, "hindi")


def test_three_mixed_hindi_llm_replies_fail_closed_to_clean_fallback() -> None:
    engine = LegalDraftEngine()
    engine.retriever = EmptyLegalRetriever()
    english = _sectioned(
        "The applicant respectfully requests appropriate relief under the law. " * 20
    )
    engine.llm.chat = AsyncMock(
        return_value=LLMResponse(content=english, model="test", provider="test")
    )

    response = asyncio.run(engine.preview(_request()))

    assert response.generation_mode == "deterministic"
    assert engine.llm.chat.await_count == 3
    assert response.generation_error == "LLM response failed Hindi language-quality validation"
    assert not audit_language_quality(response.full_text, "hindi")


def test_non_hindi_native_language_uses_the_same_fail_closed_guard() -> None:
    engine = LegalDraftEngine()
    engine.retriever = EmptyLegalRetriever()
    english = _sectioned(
        "The applicant respectfully requests appropriate relief under the law. " * 20
    )
    engine.llm.chat = AsyncMock(
        return_value=LLMResponse(content=english, model="test", provider="test")
    )

    response = asyncio.run(engine.preview(_request("tamil")))

    assert response.generation_mode == "deterministic"
    assert engine.llm.chat.await_count == 3
    assert response.generation_error == "LLM response failed Tamil language-quality validation"
    assert not audit_language_quality(response.full_text, "tamil")


def test_second_language_correction_can_recover_a_native_draft() -> None:
    engine = LegalDraftEngine()
    engine.retriever = EmptyLegalRetriever()
    english = _sectioned(
        "The applicant respectfully requests appropriate relief under the law. " * 20
    )
    hindi = _sectioned("आवेदक उपलब्ध तथ्यों के आधार पर उचित राहत प्रदान करने का विनम्र अनुरोध करता है। " * 20)
    engine.llm.chat = AsyncMock(
        side_effect=[
            LLMResponse(content=english, model="test", provider="test"),
            LLMResponse(content=english, model="test", provider="test"),
            LLMResponse(content=hindi, model="test", provider="test"),
        ]
    )

    response = asyncio.run(engine.preview(_request()))

    assert response.generation_mode == "llm"
    assert engine.llm.chat.await_count == 3
    assert not audit_language_quality(response.full_text, "hindi")
