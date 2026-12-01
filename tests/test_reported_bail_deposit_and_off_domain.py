from app.core.fallback_guidance import deposit_recovery_guidance
from app.intent.classifier import ConversationIntentClassifier
from app.intent.off_domain import OFF_DOMAIN_PATTERN
from app.language.explanation_level import detect_explanation_level
from app.rag.query_rewriter import CONCEPT_SECTION_RULES
from app.schemas.common import RetrievedChunk
from app.services.chat_service import _bnss_bail_note, _fixed_bnss_information_answer


def _verified_bnss_section(section: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk_id=f"bnss-{section}",
            text=f"{section}. Verified BNSS text.",
            score=0.95,
            metadata={
                "section_number": section,
                "source_document": "BNSS_2023_Official_Gazette.pdf",
            },
        )
    ]


def _first_concept_rule(query: str) -> tuple[str, tuple[str, ...]] | None:
    return next(
        (
            (act_key, sections)
            for pattern, act_key, sections, _expansion in CONCEPT_SECTION_RULES
            if pattern.search(query)
        ),
        None,
    )


def test_general_bnss_bail_question_forces_the_correct_bail_routes() -> None:
    matched = _first_concept_rule("Explain the BNSS bail process in simple language.")
    assert matched == ("BNSS", ("478", "480", "482", "483", "487", "492"))


def test_specific_anticipatory_bail_question_stays_focused() -> None:
    assert _first_concept_rule("How does anticipatory bail work under BNSS?") == ("BNSS", ("482",))


def test_bnss_bail_prompt_note_does_not_misstate_section_492() -> None:
    note = _bnss_bail_note("Explain the BNSS bail process")
    assert "Section 480 covers bail in non-bailable offences" in note
    assert "Section 492 is cancellation" in note
    assert "not a grant of bail" in note


def test_simple_language_uses_the_concise_explanation_mode() -> None:
    assert detect_explanation_level("Explain the BNSS bail process in simple language.") == "simple"


def test_security_deposit_gap_gives_practical_steps_and_a_draft_offer() -> None:
    guidance = deposit_recovery_guidance(
        "Help me understand the legal steps for recovering an unpaid security deposit.", "english"
    )
    assert "rental agreement" in guidance
    assert "itemised explanation" in guidance
    assert "Security Deposit Recovery Notice" in guidance


def test_pizaa_typo_is_recognised_as_off_domain() -> None:
    assert OFF_DOMAIN_PATTERN.search("pizaa bna do")
    assert (
        ConversationIntentClassifier().classify("pizaa bna do", {"messages": []}).intent
        == "Out of Domain"
    )


def test_common_bnss_questions_have_a_short_hinglish_answer_without_a_source_dump() -> None:
    answer = _fixed_bnss_information_answer(
        "anticipatry bail BNSS me kaise milti hai?", "hinglish", _verified_bnss_section("482")
    )
    assert answer is not None
    assert "High Court" in answer
    assert "Aapke sawaal se sambandhit" not in answer
    assert "verified Knowledge Base provision" not in answer


def test_bnss_fast_answer_never_runs_without_its_retrieved_section() -> None:
    assert (
        _fixed_bnss_information_answer(
            "FIR kya hota hai?", "hinglish", _verified_bnss_section("482")
        )
        is None
    )


def test_only_a_short_hinglish_fir_definition_uses_the_fast_answer() -> None:
    assert (
        _fixed_bnss_information_answer(
            "FIR kya hota hai?", "hinglish", _verified_bnss_section("173")
        )
        is not None
    )
    assert (
        _fixed_bnss_information_answer("What is FIR?", "english", _verified_bnss_section("173"))
        is None
    )
