""" "16 failures" regression, Task 5 (2026-09-29): the answer guard.

For an explicit Act+Section/Article citation, `ChatService.answer()`'s final
response must never (a) ask which Act when one was already named, (b)
request sign-in/upload, (c) enter drafting mode, or (d) cite only a
registered AMENDING Act's own document when the PRINCIPAL Act was named.
Tasks 1-3 already prevent all four structurally (routing/retrieval fixes,
each independently tested in `tests/test_explicit_citation_routing_guard.py`
and `tests/test_bns_bnss_act_disambiguation.py`); this file pins the
SEPARATE, independent detection layer added in `app.services.chat_service.
_explicit_citation_answer_violation`, wired into `answer()`'s single return
choke point.

Deliberately unit-level (constructs `ChatResponse` objects directly rather
than driving the full pipeline) -- `tests/test_explicit_citation_routing_
guard.py`'s own live-retrieval layer already proves the upstream fixes work
end to end; this file's job is narrower: prove the DETECTOR itself correctly
recognises each violation shape and correctly stays silent for a clean
answer, independent of whichever upstream mechanism produced it.
"""

from __future__ import annotations

from app.schemas.chat import ChatResponse
from app.schemas.common import LawyerRecommendation, SourceCitation
from app.services.chat_service import _explicit_citation_answer_violation


def _response(
    answer: str, sources: list[SourceCitation] | None = None, active_workflow: str | None = None
) -> ChatResponse:
    return ChatResponse(
        answer=answer,
        sources=sources or [],
        confidence=0.7,
        lawyer_recommendation=LawyerRecommendation(
            category="General Law", confidence=0.5, reason="test"
        ),
        detected_language="english",
        detected_intent="General Legal Information",
        latency_ms=120.0,
        llm_provider="gemini",
        llm_model="gemini-2.0-flash",
        active_workflow=active_workflow,
    )


class TestMultiActClarificationViolation:
    def test_flags_a_which_act_clarification_for_a_named_citation(self) -> None:
        response = _response(
            "This section number exists in more than one Act. Which one do you mean?\n- ABOLITION ACT\n- AMENDMENT ACT"
        )
        violation = _explicit_citation_answer_violation(
            "Contract Act Section 11 ke mutabik kaun contract karne ke competent hain?", response
        )
        assert violation is not None
        assert "which Act" in violation

    def test_does_not_flag_the_same_text_for_a_bare_unnamed_section(self) -> None:
        # No Act was named at all -- a genuine multi-Act ambiguity here is
        # correct behavior, not a violation.
        response = _response(
            "This section number exists in more than one Act. Which one do you mean?\n- A\n- B"
        )
        assert _explicit_citation_answer_violation("Section 11 kya kehta hai", response) is None


class TestSignInUploadViolation:
    def test_flags_a_sign_in_request_for_a_named_citation(self) -> None:
        response = _response(
            "You will need to be signed in for that, so I can keep the record to your account only."
        )
        violation = _explicit_citation_answer_violation(
            "BNSS Section 187 mein statutory/default bail timeline ka rule kya hai?",
            response,
        )
        assert violation is not None
        assert "sign-in" in violation

    def test_flags_an_upload_request_for_a_named_citation(self) -> None:
        response = _response("Kaunsi PDF/file explain karni hai? Pehle document upload kar dijiye.")
        violation = _explicit_citation_answer_violation(
            "Penalty clause ke case mein Contract Act Section 74 ka reasonable compensation rule samjhao.",
            response,
        )
        assert violation is not None

    def test_does_not_flag_sign_in_text_for_a_question_with_no_citation_at_all(self) -> None:
        response = _response("You will need to be signed in for that.")
        assert (
            _explicit_citation_answer_violation("Can you show me my saved drafts?", response)
            is None
        )


class TestDraftingModeViolation:
    def test_flags_drafting_mode_entry_for_a_named_citation(self) -> None:
        response = _response(
            "Draft banane ke liye aapko uska legal naam jaanna zaroori nahi hai. Bas 1-2 lines mein bataiye.",
            active_workflow="draft",
        )
        violation = _explicit_citation_answer_violation(
            "TPA Section 54 ke mutabik contract for sale ownership interest create karta hai kya?",
            response,
        )
        assert violation is not None
        assert "drafting" in violation

    def test_active_workflow_field_alone_is_enough_to_flag(self) -> None:
        response = _response("Sure, let's get started on your notice.", active_workflow="draft")
        violation = _explicit_citation_answer_violation(
            "Explain Section 138 of the Negotiable Instruments Act", response
        )
        assert violation is not None


class TestAmendmentOnlyCitationViolation:
    def test_flags_citing_only_the_amendment_act_for_a_principal_act_question(self) -> None:
        response = _response(
            "Section 43 talks about...",
            sources=[
                SourceCitation(
                    act_name="Information Technology Act",
                    section="43",
                    source_document="IT_Amendment_Act_2008_MeitY_Scanned.pdf",
                )
            ],
        )
        violation = _explicit_citation_answer_violation(
            "IT Act Section 43 unauthorized access aur data damage par kya civil consequence deta hai?",
            response,
        )
        assert violation is not None
        assert "different registered Act" in violation

    def test_does_not_flag_citing_the_real_principal_act(self) -> None:
        response = _response(
            "Section 43 covers...",
            sources=[
                SourceCitation(
                    act_name="THE INFORMATION TECHNOLOGY ACT",
                    section="43",
                    source_document="IT_Act_2000_India_Code.pdf",
                )
            ],
        )
        assert (
            _explicit_citation_answer_violation(
                "IT Act Section 43 unauthorized access aur data damage par kya civil consequence deta hai?",
                response,
            )
            is None
        )

    def test_does_not_flag_an_honest_no_verified_context_decline(self) -> None:
        # No sources at all -- the correct, honest outcome for a confirmed
        # gap (Task 4) -- must never be flagged as a violation.
        response = _response(
            "Is sawaal se related koi verified document abhi Knowledge Base mein uplabdh nahi hai."
        )
        assert (
            _explicit_citation_answer_violation(
                "IT Act Section 66 computer-related offence kab banta hai?",
                response,
            )
            is None
        )

    def test_does_not_flag_an_unregistered_act_name_source(self) -> None:
        # A source whose act_name isn't registered anywhere is "not yet
        # confirmed wrong", the same policy `_reject_confirmed_wrong_act`
        # already uses -- must not be flagged.
        response = _response(
            "Section 43 covers...",
            sources=[
                SourceCitation(
                    act_name="Some Unaudited State Act",
                    section="43",
                    source_document="some_state_act.pdf",
                )
            ],
        )
        assert (
            _explicit_citation_answer_violation(
                "IT Act Section 43 unauthorized access aur data damage par kya civil consequence deta hai?",
                response,
            )
            is None
        )


class TestCleanAnswersNeverFlagged:
    def test_a_correct_grounded_answer_is_never_flagged(self) -> None:
        response = _response(
            "Section 74 of the Contract Act says...",
            sources=[
                SourceCitation(
                    act_name="THE INDIAN CONTRACT ACT",
                    section="74",
                    source_document="Indian_Contract_Act_1872_CAG_Official.pdf",
                )
            ],
        )
        assert (
            _explicit_citation_answer_violation(
                "Penalty clause ke case mein Contract Act Section 74 ka reasonable compensation rule samjhao.",
                response,
            )
            is None
        )

    def test_no_citation_in_the_question_means_the_guard_never_runs(self) -> None:
        # Even an answer text that WOULD otherwise match a violation pattern
        # is ignored when the question itself named no Act+Section/Article
        # at all -- the guard is scoped to citation queries only.
        response = _response(
            "Draft banane ke liye aapko uska legal naam jaanna zaroori nahi hai.",
            active_workflow="draft",
        )
        assert (
            _explicit_citation_answer_violation("Can you help me write a rent agreement?", response)
            is None
        )
