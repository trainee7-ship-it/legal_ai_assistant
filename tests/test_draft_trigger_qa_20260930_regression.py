"""Regression coverage for the live drafting-trigger cluster from the
2026-09-30 QA session (`qa-100q-comprehensive-20260930/FINAL_REPORT.md`).

That report treats six "draft_trigger" messages as uniformly defective
because none produced a non-null `draft.stage`. Investigating each live
split them into two different outcomes:

- Five of the six ("I want to file a consumer complaint", "पुलिस शिकायत",
  "पोलीस तक्रार नोंदवायची आहे", the Tamil/Bengali consumer-complaint
  equivalents) contain no explicit drafting verb (create/make/generate/
  prepare/write/draft, or an equivalent native-script phrase).
  `app/drafting/intent.py`'s own module docstring documents, at length, that
  this is a DELIBERATE precision-over-recall choice made after past
  incidents where softer verbs ("want"/"need"/"file") hijacked informational
  questions into Draft Mode. These five correctly do NOT start a draft
  today -- the QA report's expectation, not the product, was wrong. Pinned
  here so a future session doesn't "fix" this by loosening the verb gate.

- The sixth ("cheque bounce ho gaya hai, notice draft karna hai") DOES
  contain the literal drafting verb "draft" and should have matched, but was
  silently discarded: `ConversationIntentClassifier`'s `has_explicit_citation`
  guard (`app/intent/classifier.py`) was computed against the
  synonym-expanded `normalized` text, and `QueryNormalizer.replacements`
  (`app/language/normalizer.py`) rewrites "cheque bounce" to "...section
  138" for retrieval purposes -- text the user never typed. That injected
  citation made the guard fire and skip `DraftIntentDetector.detect()`
  entirely. Fixed by checking the guard against pre-synonym-expansion text
  instead.
"""

import pytest

from app.drafting.conversation import DraftConversationEngine
from app.drafting.intent import DraftIntentDetector
from app.intent.classifier import ConversationIntentClassifier


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "draft_id"),
    [
        ("Draft a Consumer Complaint", "consumer_complaint"),
        ("Draft a Consumer Complaint in English.", "consumer_complaint"),
        ("Draft a supporting affidavit for a consumer complaint", "consumer_affidavit"),
        ("I need a cheque bounce notice", "cheque_bounce_notice"),
    ],
)
async def test_explicit_requests_start_the_correct_draft(prompt: str, draft_id: str) -> None:
    memory: dict = {}
    result = await DraftConversationEngine().handle_turn("test-session", prompt, "english", memory)
    assert result is not None
    assert result.info.stage == "collecting"
    assert memory["draft_template_id"] == draft_id


class TestVerbLessMessagesCorrectlyDoNotStartADraft:
    """No DB. Documents the intentional verb-gate design so it never
    silently regresses (in either direction) again."""

    def setup_method(self) -> None:
        self.detector = DraftIntentDetector()

    def test_i_want_to_file_a_consumer_complaint_english(self) -> None:
        assert self.detector.detect("I want to file a consumer complaint").matched is False

    def test_police_complaint_hindi_bare_noun(self) -> None:
        assert self.detector.detect("पुलिस शिकायत").matched is False

    def test_want_to_register_a_police_complaint_marathi(self) -> None:
        assert self.detector.detect("पोलीस तक्रार नोंदवायची आहे").matched is False

    def test_want_to_file_a_consumer_complaint_tamil(self) -> None:
        assert self.detector.detect("நுகர்வோர் புகார் பதிவு செய்ய வேண்டும்").matched is False

    def test_want_to_file_a_consumer_complaint_bengali(self) -> None:
        assert self.detector.detect("ভোক্তা অভিযোগ দায়ের করতে চাই").matched is False


class TestChequeBounceDraftRequestNoLongerSuppressedBySynonymExpansion:
    """No DB. Pins the actual `has_explicit_citation` fix in
    `ConversationIntentClassifier` -- and, alongside it, that the guard
    still protects the genuine citation-vs-drafting-verb collision it was
    built for."""

    def setup_method(self) -> None:
        self.classifier = ConversationIntentClassifier()

    def test_cheque_bounce_notice_draft_request_now_routes_to_draft_generation(self) -> None:
        result = self.classifier.classify("cheque bounce ho gaya hai, notice draft karna hai", {})
        assert result.intent == "Draft Generation"

    def test_bare_cheque_bounce_citation_question_still_routes_informationally(self) -> None:
        # No drafting verb here -- must keep resolving to an informational
        # citation answer, not Draft Generation, both before and after the
        # `has_explicit_citation` fix.
        result = self.classifier.classify(
            "cheque bounce ho gaya hai, iske liye Section 138 ke tahat kya hota hai?",
            {},
        )
        assert result.intent != "Draft Generation"

    def test_citation_with_incidental_drafting_verb_still_protected(self) -> None:
        # The original regression `has_explicit_citation` exists for: a
        # genuine citation named IN THE RAW TEXT (not synonym-injected)
        # alongside an incidental drafting-verb-shaped word ("create") must
        # still resolve informationally, never hijacked into Draft Mode.
        result = self.classifier.classify(
            "TPA Section 54 ke mutabik contract for sale ownership interest create karta hai kya?",
            {},
        )
        assert result.intent != "Draft Generation"
