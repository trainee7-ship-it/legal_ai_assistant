"""QA pass 2026-10-05: "Is theft a cognizable or non-cognizable offence
under BNS?" was answered from BNS Section 303's own illustrations (examples
of what counts as theft) instead of BNSS's First Schedule classification
table, which is what actually states theft is cognizable (with a
non-cognizable exception under Rs. 5,000). Root cause and fix: see the
`CONCEPT_SECTION_RULES` entries in `app/rag/query_rewriter.py`.
"""

from app.rag.query_rewriter import CONCEPT_SECTION_RULES, SmartQueryRewriter

_QUERY = "Is theft a cognizable or non-cognizable offence under BNS?"


def test_theft_cognizable_query_matches_the_specific_rule_first() -> None:
    """The generic bare cognizable/non-cognizable rule (targeting BNSS's
    DEFINITION sections 2/173/174) must not shadow the more specific
    theft-classification rule (targeting the First Schedule row, tagged
    section 303) -- `next()` at the retriever call site takes whichever
    matches first, so ordering in the table is itself part of the fix.
    """
    matched = next(
        (
            (act_key, section_numbers)
            for pattern, act_key, section_numbers, _expansion in CONCEPT_SECTION_RULES
            if pattern.search(_QUERY)
        ),
        None,
    )
    assert matched == ("BNSS", ("303",))


def test_theft_cognizable_expansion_mentions_first_schedule_classification() -> None:
    expanded = " ".join(SmartQueryRewriter().expand_queries(_QUERY))
    assert "First Schedule" in expanded
    assert "classification of offences" in expanded.lower()


def test_generic_cognizable_question_without_an_offence_still_targets_definitions() -> None:
    """Regression guard: a question that does NOT name a specific offence
    must still route to the generic BNSS definition sections (2/173/174),
    unchanged."""
    generic_query = "What is the difference between cognizable and non-cognizable offences?"
    matched = next(
        (
            (act_key, section_numbers)
            for pattern, act_key, section_numbers, _expansion in CONCEPT_SECTION_RULES
            if pattern.search(generic_query)
        ),
        None,
    )
    assert matched == ("BNSS", ("2", "173", "174"))
