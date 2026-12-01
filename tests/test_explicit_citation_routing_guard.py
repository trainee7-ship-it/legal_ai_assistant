""" "16 failures" regression, Tasks 1-2 (2026-09-29): an explicit Act+Section
citation was being claimed by an unrelated conversational workflow before it
ever reached legal retrieval -- confirmed live via
`output/qa50_new_category_20260929_161949/results.json`:

- "BNSS Section 187 mein statutory/default bail timeline ka rule kya hai?"
  was claimed by the case-timeline chatops workflow purely because it
  contains the bare English word "timeline" (`app/chatops/intents.py`'s
  `CASE_TIMELINE` pattern), which requires a signed-in account -> "You will
  need to be signed in for that."
- "Penalty clause ke case mein Contract Act Section 74 ka reasonable
  compensation rule samjhao." was classified "Document Analysis" (bare
  "contract" + "samjhao") -> "Pehle document upload kar dijiye."
- "TPA Section 54 ke mutabik contract for sale ownership interest create
  karta hai kya?" was classified "Draft Generation" ("create" is a drafting
  verb, "contract for sale" scores against a drafting template) -> "Draft
  banane ke liye...".

Root cause for all three, once traced: "TPA"/"Contract Act"/"Consumer Act"
were never in `app.intent.detector._ACT_ABBREVIATION`/`ACT_FULL_NAME_TO_
ABBREVIATION` at all, so `parse_section_lookup`/`parse_section_lookup_act`
could not even recognise these as citations, and the workflow-shaped
patterns (drafting verbs, document-analysis nouns, bare "timeline") won by
default. Fixed in two places:

1. `app.intent.detector` -- registered "TPA" (bare abbreviation) and
   "contract act"/"indian contract act"/"consumer act"/"consumer protection
   act"/"transfer of property act" (full-name forms), mirrored in
   `app.rag.retriever._ACT_ABBREVIATION_TO_METADATA_NAMES`/`_NAMED_SECTION_
   CITATION_PATTERNS` so retrieval resolves the same Acts the classifier now
   recognises.
2. `app.intent.classifier.ConversationIntentClassifier.classify` -- gates
   the `DraftIntentDetector` delegation and the document-analysis verb+noun
   check behind `not has_explicit_citation`, and `app.services.chat_service.
   ChatService._dispatch_conversation_intent` skips STARTING a new chatops
   workflow (an already-in-progress one is unaffected) when an explicit
   citation is present. Deliberately not a blanket early return in the
   classifier -- a citation query with no drafting/document-analysis
   collision (e.g. "Explain Section 138") must keep its own normal, more
   specific classification unchanged.
"""

from __future__ import annotations

import os

import pytest

from app.intent.classifier import ConversationIntentClassifier
from app.intent.detector import parse_section_lookup, parse_section_lookup_act

requires_benchmark_env = pytest.mark.skipif(
    not os.getenv("LEGAL_AI_RUN_BENCHMARK"),
    reason="set LEGAL_AI_RUN_BENCHMARK=1 to run live retrieval checks (needs MongoDB + the embedding model)",
)

classifier = ConversationIntentClassifier()

_BAD_WORKFLOW_INTENTS = {"Draft Generation", "Document Analysis", "Workflow Clarification"}


class TestActRecognitionUnit:
    """No DB. Pins the parser fix directly for every Act+section this
    regression's own failing cases named."""

    @pytest.mark.parametrize(
        ("question", "expected_number", "expected_act"),
        [
            (
                "Contract Act Section 11 ke mutabik kaun contract karne ke competent hain?",
                "11",
                "CONTRACT",
            ),
            ("Indian Contract Act Section 56", "56", "CONTRACT"),
            ("Contract Act Section 73 ka matlab kya hai", "73", "CONTRACT"),
            (
                "Penalty clause ke case mein Contract Act Section 74 ka reasonable compensation rule samjhao.",
                "74",
                "CONTRACT",
            ),
            ("Consumer Act Section 34 kya kehta hai", "34", "CONSUMER"),
            ("Consumer Protection Act Section 38", "38", "CONSUMER"),
            ("TPA Section 52 ka matlab kya hai", "52", "TPA"),
            (
                "TPA Section 54 ke mutabik contract for sale ownership interest create karta hai kya?",
                "54",
                "TPA",
            ),
            ("TPA Section 107 kya kehta hai", "107", "TPA"),
            (
                "BNSS Section 187 mein statutory/default bail timeline ka rule kya hai?",
                "187",
                "BNSS",
            ),
        ],
    )
    def test_parses_the_correct_section_and_act(
        self, question: str, expected_number: str, expected_act: str
    ) -> None:
        assert parse_section_lookup(question) == expected_number
        assert parse_section_lookup_act(question) == expected_act


class TestExplicitCitationBeatsWorkflowMisrouting:
    """No DB, no LLM. Pins the classifier-level fix directly against the
    three live-confirmed failures, plus every other Act+section this
    regression's own Task 2 names."""

    @pytest.mark.parametrize(
        "question",
        [
            "BNSS Section 187 mein statutory/default bail timeline ka rule kya hai?",
            "Penalty clause ke case mein Contract Act Section 74 ka reasonable compensation rule samjhao.",
            "TPA Section 54 ke mutabik contract for sale ownership interest create karta hai kya?",
            "Contract Act Section 11 ke mutabik kaun contract karne ke competent hain?",
            "Contract Act Section 56 kya kehta hai",
            "Consumer Act Section 38 kya kehta hai",
            "Consumer Act Section 34 kya kehta hai",
            "TPA Section 52 kya kehta hai",
            "TPA Section 107 kya kehta hai",
        ],
    )
    def test_never_routes_to_a_workflow_intent(self, question: str) -> None:
        match = classifier.classify(question, {})
        assert match.intent not in _BAD_WORKFLOW_INTENTS, (
            f"{question!r} was misrouted to {match.intent!r} (reason: {match.reason!r})"
        )

    def test_bnss_187_specifically_does_not_require_sign_in(self) -> None:
        # The literal live-observed failure mode: `CASE_TIMELINE`'s bare
        # "timeline" match required an authenticated account. Confirmed via
        # the classifier alone here; the chatops-dispatch half of this fix
        # (`ChatService._dispatch_conversation_intent`) is exercised by
        # `tests/test_chatops_foundation.py`'s own suite, unaffected by this
        # change (still passing after it, per the full regression run).
        match = classifier.classify(
            "BNSS Section 187 mein statutory/default bail timeline ka rule kya hai?", {}
        )
        assert match.intent == "General Legal Information"

    def test_explicit_citation_without_any_workflow_collision_keeps_its_own_routing(self) -> None:
        # Regression guard for the fix itself: an earlier version of this
        # change returned immediately on any citation, which broke this
        # exact case (previously, correctly, "Legal Explanation").
        assert classifier.classify("Explain Section 138", {}).intent == "Legal Explanation"

    def test_genuine_document_analysis_and_drafting_requests_are_unaffected(self) -> None:
        assert classifier.classify("Review my rental agreement", {}).intent == "Document Analysis"
        assert classifier.classify("Draft a legal notice for me", {}).intent == "Draft Generation"


@requires_benchmark_env
class TestLiveRetrievalNeverOffersMultiActClarification:
    """Live DB + embedding model. An explicit, now-recognised Act must never
    produce "this section number exists in more than one Act" (the literal
    live failure for N22, "Contract Act Section 11"), and must never let a
    different Act's same-numbered chunk answer it."""

    @pytest.mark.parametrize(
        ("question", "expected_token"),
        [
            (
                "Contract Act Section 11 ke mutabik kaun contract karne ke competent hain?",
                "CONTRACT",
            ),
            ("Contract Act Section 56 kya kehta hai", "CONTRACT"),
            ("Contract Act Section 73 ka matlab kya hai", "CONTRACT"),
            (
                "Penalty clause ke case mein Contract Act Section 74 ka reasonable compensation rule samjhao.",
                "CONTRACT",
            ),
            ("Consumer Act Section 38 kya kehta hai", "CONSUMER"),
            ("Consumer Act Section 34 kya kehta hai", "CONSUMER"),
            ("TPA Section 52 kya kehta hai", "PROPERTY"),
            (
                "TPA Section 54 ke mutabik contract for sale ownership interest create karta hai kya?",
                "PROPERTY",
            ),
            ("TPA Section 107 kya kehta hai", "PROPERTY"),
        ],
    )
    def test_resolves_to_the_named_act_with_no_ambiguity(
        self, question: str, expected_token: str
    ) -> None:
        from app.database.mongodb import mongodb
        from app.rag.retriever import LegalRetriever

        async def _run() -> None:
            await mongodb.connect()
            try:
                retriever = LegalRetriever()
                _, results = await retriever.retrieve(question, top_k=8)
                assert results, f"{question!r}: no results at all"
                for chunk in results:
                    act_name = str(chunk.metadata.get("act_name", "")).upper()
                    assert expected_token in act_name, (
                        f"{question!r}: expected {expected_token!r} in act_name, got "
                        f"{chunk.metadata.get('act_name')!r} (source={chunk.metadata.get('source_document')!r})"
                    )
            finally:
                await mongodb.close()

        import asyncio

        asyncio.run(_run())
