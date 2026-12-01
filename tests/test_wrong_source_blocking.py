"""Wrong-source blocking pass (2026-09-28): a query whose
`CONCEPT_SECTION_RULES` match deterministically names which Act family it
needs must never surface a chunk CONFIRMED to belong to a different, known
Act, however high that chunk's similarity score -- the concrete live bugs
this closes: a CPC question citing an unrelated Maharashtra-portal-header
artifact instead of the real Code of Civil Procedure, and (by construction,
see `_ACT_ABBREVIATION_TO_METADATA_NAMES["MOTOR VEHICLES"]`) a document/
property Registration question that must never cite the Motor Vehicles Act's
own "registration" provisions.

Companion to `scripts/kb_metadata_audit.py`'s new CPC/POSH repair functions
(run live against the real corpus, not unit tested -- see that script's own
module docstring for why operational scripts here are verified live rather
than mocked) and to `app/rag/query_rewriter.py`'s new `CONCEPT_SECTION_RULES`
entries.
"""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.rag.retriever import LegalRetriever, _reject_confirmed_wrong_act
from app.schemas.common import RetrievedChunk


def _chunk(chunk_id: str, **metadata: Any) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="Operative provision text long enough to count as real content.",
        score=0.9,
        metadata=metadata,
    )


class _FakeEmbeddings:
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] for _ in texts]


# ---------------------------------------------------------------------------
# _reject_confirmed_wrong_act (pure function)
# ---------------------------------------------------------------------------


def test_reject_confirmed_wrong_act_drops_a_known_different_act() -> None:
    cpc_chunk = _chunk("cpc-1", act_name="The Code of Civil Procedure, 1908")
    registration_chunk = _chunk("reg-1", act_name="THE REGISTRATION ACT")
    result = _reject_confirmed_wrong_act([cpc_chunk, registration_chunk], expected_act_key="CPC")
    assert [c.chunk_id for c in result] == ["cpc-1"]


def test_reject_confirmed_wrong_act_drops_motor_vehicles_act_for_a_registration_query() -> None:
    """The literal example reported: a Registration Act question must never
    cite the Motor Vehicles Act's own (also real, also approved) content."""
    registration_chunk = _chunk("reg-1", act_name="THE REGISTRATION ACT")
    motor_vehicles_chunk = _chunk("mv-1", act_name="THE MOTOR VEHICLES ACT")
    result = _reject_confirmed_wrong_act(
        [registration_chunk, motor_vehicles_chunk], expected_act_key="REGISTRATION"
    )
    assert [c.chunk_id for c in result] == ["reg-1"]


def test_reject_confirmed_wrong_act_keeps_an_unknown_unaudited_act_name() -> None:
    """Never drops a chunk merely because it ISN'T the expected Act -- only
    when it is CONFIRMED to be a different, already-registered one. An
    act_name this corpus hasn't audited into the registry at all is left
    alone rather than guessed-wrong."""
    expected = _chunk("cpc-1", act_name="The Code of Civil Procedure, 1908")
    unaudited = _chunk("unknown-1", act_name="Some Unaudited State Act Nobody Has Registered")
    result = _reject_confirmed_wrong_act([expected, unaudited], expected_act_key="CPC")
    assert {c.chunk_id for c in result} == {"cpc-1", "unknown-1"}


def test_reject_confirmed_wrong_act_keeps_chunks_with_no_act_name_at_all() -> None:
    expected = _chunk("cpc-1", act_name="The Code of Civil Procedure, 1908")
    untagged = _chunk("untagged-1")
    result = _reject_confirmed_wrong_act([expected, untagged], expected_act_key="CPC")
    assert {c.chunk_id for c in result} == {"cpc-1", "untagged-1"}


def test_reject_confirmed_wrong_act_is_a_noop_when_everything_matches() -> None:
    chunks = [
        _chunk("cpc-1", act_name="The Code of Civil Procedure, 1908"),
        _chunk("cpc-2", act_name="The Code of Civil Procedure, 1908"),
    ]
    assert _reject_confirmed_wrong_act(chunks, expected_act_key="CPC") == chunks


# ---------------------------------------------------------------------------
# End-to-end through LegalRetriever.retrieve()
# ---------------------------------------------------------------------------


def test_government_notice_concept_excludes_a_confirmed_wrong_act_from_hybrid_fallback() -> None:
    """CPC Section 80 has no dedicated exact-lookup match configured in this
    test's fake store (simulating a content/tagging gap where the exact
    path finds nothing and falls through to hybrid search) -- the hybrid
    leg returns a mix of a real, correctly-tagged CPC chunk and a
    confirmed-different Registration Act chunk; only the CPC one must
    survive.
    """
    cpc_chunk = _chunk("cpc-80", section_number="80", act_name="The Code of Civil Procedure, 1908")
    wrong_chunk = _chunk("reg-1", act_name="THE REGISTRATION ACT")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[cpc_chunk, wrong_chunk])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    # The exact, Act-scoped lookup for CPC Section 80 finds nothing here
    # (simulating a content/tagging gap for this specific test) so
    # `retrieve()` falls through to the hybrid leg mocked above.
    vector_store.find_by_section_number = AsyncMock(return_value=[])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve("Do I need to give notice before suing the government?", top_k=6)
    )

    result_ids = {chunk.chunk_id for chunk in results}
    assert "cpc-80" in result_ids
    assert "reg-1" not in result_ids


def test_registration_concept_excludes_motor_vehicles_act_from_hybrid_fallback() -> None:
    registration_chunk = _chunk("reg-17", section_number="17", act_name="THE REGISTRATION ACT")
    motor_vehicles_chunk = _chunk("mv-1", act_name="THE MOTOR VEHICLES ACT")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[registration_chunk, motor_vehicles_chunk])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    vector_store.find_by_section_number = AsyncMock(return_value=[])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve("Is registration of this sale deed compulsory?", top_k=6)
    )

    result_ids = {chunk.chunk_id for chunk in results}
    assert "reg-17" in result_ids
    assert "mv-1" not in result_ids


# ---------------------------------------------------------------------------
# New CONCEPT_SECTION_RULES pattern coverage (each entry independently
# verified against the live corpus post-repair -- see query_rewriter.py's
# own comments for the section-by-section evidence).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "expected_act_key", "expected_sections"),
    [
        ("What happens during police custody in India?", "BNSS", ("57",)),
        ("Is a WhatsApp chat screenshot admissible as evidence?", "BSA", ("63",)),
        ("What is an agreement to sell?", "TPA", ("54",)),
        ("Is registration of this sale deed compulsory?", "REGISTRATION", ("17",)),
        ("Do I need to give notice before suing the government?", "CPC", ("80",)),
        ("How do I file a POSH complaint at my workplace?", "POSH", ("4", "9")),
        (
            "What is cheating by personation using a computer resource under the IT Act?",
            "IT ACT",
            ("66D",),
        ),
        ("RTI application kaise file karte hain aur kitni fees lagti hai?", "RTI", ("6", "7")),
    ],
)
def test_new_concept_rules_match_expected_act_and_sections(
    query: str,
    expected_act_key: str,
    expected_sections: tuple[str, ...],
) -> None:
    from app.rag.query_rewriter import CONCEPT_SECTION_RULES

    matched = next(
        (
            (act_key, sections)
            for pattern, act_key, sections, _expansion in CONCEPT_SECTION_RULES
            if pattern.search(query)
        ),
        None,
    )
    assert matched is not None, f"no CONCEPT_SECTION_RULES pattern matched: {query!r}"
    act_key, sections = matched
    assert act_key == expected_act_key
    assert set(expected_sections).issubset(set(sections))


def test_registration_standalone_rule_does_not_fire_on_unrelated_registration() -> None:
    """The standalone Registration rule requires "document"/"deed"/
    "property"/"instrument" alongside "registration" specifically so it
    never fires on GST/company/voter/vehicle registration questions that
    merely share the bare word."""
    from app.rag.query_rewriter import CONCEPT_SECTION_RULES

    unrelated_queries = [
        "How do I complete GST registration for my business?",
        "What is the process for company registration?",
        "How do I check my voter registration status?",
    ]
    # Sections == ("17",) exactly picks out the NEW standalone rule, not the
    # pre-existing registered-vs-unregistered COMPARISON rule (which also
    # targets section 17, among ("17", "18", "49")).
    registration_rule = next(
        (pattern, act_key)
        for pattern, act_key, sections, _e in CONCEPT_SECTION_RULES
        if act_key == "REGISTRATION" and sections == ("17",)
    )
    pattern, _act_key = registration_rule
    for query in unrelated_queries:
        assert not pattern.search(query), f"registration rule should not match: {query!r}"
