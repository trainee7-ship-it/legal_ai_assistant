"""app/rag/coverage_gaps.py -- honest disclosure for topics confirmed absent
from the approved Knowledge Base (QA pass 2026-09-28)."""

from app.rag.coverage_gaps import (
    CANONICAL_GAP_STATEMENT,
    annotate_answer,
    coverage_gap_directive,
    matches_total_absence_topic,
)


def test_right_to_privacy_directive_names_puttaswamy_gap() -> None:
    directive = coverage_gap_directive("Article 21 mein right to privacy shamil hai kya?", "")
    assert "Puttaswamy" in directive
    assert "not" in directive.lower()


def test_right_to_privacy_answer_gets_annotated_even_from_glk() -> None:
    glk_answer = "Article 21 guarantees life and personal liberty."
    annotated = annotate_answer(glk_answer, "Article 21 mein right to privacy shamil hai kya?")
    assert "Puttaswamy" in annotated
    assert annotated.startswith(glk_answer)


def test_unrelated_question_gets_no_gap_note() -> None:
    answer = "Section 138 of the Negotiable Instruments Act punishes cheque dishonour."
    assert coverage_gap_directive("What is the punishment for cheque bounce?", "") == ""
    assert annotate_answer(answer, "What is the punishment for cheque bounce?") == answer


def test_will_witness_question_flags_indian_succession_act_gap() -> None:
    directive = coverage_gap_directive("Will valid hone ke liye kitne witnesses chahiye?", "")
    assert "Indian Succession Act" in directive
    annotated = annotate_answer(
        "Two witnesses are generally required.", "Will valid hone ke liye kitne witnesses chahiye?"
    )
    assert "Indian Succession Act" in annotated


def test_hindu_male_intestate_question_flags_sections_8_9_gap() -> None:
    directive = coverage_gap_directive(
        "Hindu male bina will ke mar jaye to property ka distribution kaise hota hai?", ""
    )
    assert "Sections 8 and 9" in directive


def test_adverse_possession_flags_case_law_gap() -> None:
    annotated = annotate_answer(
        "Adverse possession requires 12 years of continuous hostile possession.",
        "Adverse possession ki conditions kya hain?",
    )
    assert "case law" in annotated.lower()


def test_annotate_does_not_duplicate_an_existing_note() -> None:
    already_annotated = annotate_answer("Some answer.", "Right to privacy kya hai?")
    twice_annotated = annotate_answer(already_annotated, "Right to privacy kya hai?")
    assert twice_annotated == already_annotated


def test_annotate_empty_answer_stays_empty() -> None:
    assert annotate_answer("", "Right to privacy kya hai?") == ""


# ---------------------------------------------------------------------------
# Part 28 continuation (coverage-gap gate, 2026-09-28)
# ---------------------------------------------------------------------------


def test_annotated_answer_always_carries_the_canonical_gap_statement() -> None:
    """Whatever specific gap fired, the one fixed required sentence must be
    present verbatim in the final answer -- not just some topic-specific
    paraphrase of the same idea."""
    annotated = annotate_answer(
        "Two witnesses are generally required.", "Will valid hone ke liye kitne witnesses chahiye?"
    )
    assert CANONICAL_GAP_STATEMENT in annotated


def test_canonical_statement_is_not_duplicated_across_repeated_annotation() -> None:
    once = annotate_answer("Some answer.", "Right to privacy kya hai?")
    twice = annotate_answer(once, "Right to privacy kya hai?")
    assert twice.count(CANONICAL_GAP_STATEMENT) == 1


def test_approved_it_act_cyber_offence_sections_are_not_flagged_as_gaps() -> None:
    questions = (
        "What is the punishment for identity theft under Section 66C of the IT Act?",
        "What is the punishment for cheating by personation under Section 66D?",
        "What does IT Act Section 67 say about obscene electronic material?",
    )
    for question in questions:
        assert coverage_gap_directive(question, "") == ""
        assert not matches_total_absence_topic(question)


def test_it_act_section_43_alone_does_not_trigger_the_cyber_offence_gap() -> None:
    # Section 43 (damage to computer/computer system) IS confirmed present in
    # the approved KB -- only 66/66C/66D/67 are the genuine gap.
    assert coverage_gap_directive("What is Section 43 of the IT Act?", "") == ""


def test_temporary_injunction_questions_are_no_longer_flagged_as_a_gap() -> None:
    """Regression guard: `CPC_ORDER_39_GAP_RE` hard-blocked ALL retrieval for
    any "temporary injunction"/"Order XXXIX" question (it was registered in
    `TOTAL_ABSENCE_PATTERNS`, not just `_GAP_RULES`) based on the premise
    that Order XXXIX carried no reliably citable content. Re-checked
    2026-09-29: Order XXXIX Rule 1 (the operative "grounds for a temporary
    injunction" text) is genuinely present and content-verified -- see
    `scripts/kb_metadata_audit.py`'s `_repair_cpc_order_39_rule_1_mistagged`
    and the new `CONCEPT_SECTION_RULES` entry that routes to it. Both the
    directive/note and the retrieval-blocking check must stay silent for
    this topic now, or the fix above would be immediately undermined by this
    module still asserting the provision doesn't exist.
    """
    assert (
        coverage_gap_directive("What are the grounds for a temporary injunction under CPC?", "")
        == ""
    )
    assert not matches_total_absence_topic(
        "What are the grounds for a temporary injunction under CPC?"
    )
    assert not matches_total_absence_topic("Can the court grant relief under Order XXXIX?")


def test_it_act_section_66_is_no_longer_flagged_as_a_gap() -> None:
    """Regression guard (Part 29, 2026-09-29/30): `IT_ACT_CYBER_OFFENCE_GAP_RE`
    used to hard-block retrieval for ANY "IT Act ... 66" mention, including
    bare Section 66 (Hacking with computer system) -- correct at the time,
    since that chunk was simply untagged, but `scripts/kb_metadata_audit.py`'s
    `_repair_it_act_untagged_sections` has since backfilled its real,
    already-approved chunk with `section_number="66"`. Continuing to declare
    it a gap here would silently undermine that fix in every live chat
    answer, the same "wrong 'this is missing' note" failure mode this
    module's own docstring warns against."""
    assert (
        coverage_gap_directive("What does the IT Act say about hacking under Section 66?", "") == ""
    )
    assert not matches_total_absence_topic(
        "What does the IT Act say about hacking under Section 66?"
    )
    assert not matches_total_absence_topic(
        "What is the punishment for identity theft under Section 66C?"
    )
    assert not matches_total_absence_topic(
        "What is the punishment for cheating by personation under Section 66D?"
    )


def test_it_act_section_67_is_no_longer_flagged_after_approval() -> None:
    question = "What is the punishment for publishing obscene material under the IT Act Section 67?"
    assert coverage_gap_directive(question, "") == ""
    assert not matches_total_absence_topic(question)


def test_ni_act_section_143a_is_no_longer_flagged_as_a_gap() -> None:
    """Regression guard (Part 29, 2026-09-29): `NI_ACT_INTERIM_COMPENSATION_
    GAP_RE` (and its `TOTAL_ABSENCE_PATTERNS`/`_GAP_RULES` registrations) were
    REMOVED entirely -- confirmed live, Section 143A's real, complete
    operative text was already indexed and approved, merely tagged
    `section_number="shall"` (a garbled extraction artifact) instead of
    "143A". `scripts/kb_metadata_audit.py`'s `_repair_ni_act_143a_mistagged`
    retagged it. A metadata problem, not the content gap this rule used to
    assert -- the rule itself would otherwise still hard-block retrieval for
    the exact question this fix now answers."""
    assert (
        coverage_gap_directive("What is the interim compensation under NI Act Section 143A?", "")
        == ""
    )
    assert not matches_total_absence_topic(
        "What is the interim compensation under NI Act Section 143A?"
    )
    assert not matches_total_absence_topic(
        "Cheque bounce case mein interim compensation kitni milti hai Section 138 ke case mein?"
    )


def test_wage_and_gratuity_questions_are_no_longer_flagged_as_a_gap() -> None:
    """Regression guard: a gap rule for this topic was added, then removed
    within the same pass after live investigation found the real Code on
    Wages, 2019 / Code on Social Security, 2020 content sitting mistagged
    under a truncated act_name ("THE CODE") -- see `scripts/kb_metadata_
    audit.py`'s `_repair_the_code_mislabel`. This corpus is NOT missing
    wage/gratuity legislation; asserting the opposite here would itself be
    the "wrong 'this is missing' note" this module's own docstring warns
    against, so no directive/note should fire for these questions any more.
    """
    assert (
        coverage_gap_directive("My employer has not paid my minimum wages for two months.", "")
        == ""
    )
    assert coverage_gap_directive("How is gratuity calculated after 5 years of service?", "") == ""
