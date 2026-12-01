import pytest

from app.rag.query_rewriter import CONCEPT_SECTION_RULES
from app.rag.retriever import (
    _ACT_ABBREVIATION_TO_CANONICAL_NAME,
    _ACT_ABBREVIATION_TO_METADATA_NAMES,
)


def _first_rule(query: str) -> tuple[str, tuple[str, ...]] | None:
    for pattern, act_key, sections, _expansion in CONCEPT_SECTION_RULES:
        if pattern.search(query):
            return act_key, sections
    return None


@pytest.mark.parametrize(
    ("query", "act_key"),
    [
        ("What are the grounds for divorce under Hindu Marriage Act?", "HINDU MARRIAGE"),
        ("Hindu couple mutual consent divorce kaise milta hai", "HINDU MARRIAGE"),
        ("My husband beats me and demands dowry. What legal protection do I have?", "DV ACT"),
        ("Mere pati marpeet karte hain, kya karun?", "DV ACT"),
        ("domestic violence complaint kaise karein", "DV ACT"),
        ("dahej mangne par kya saza hai", "DOWRY"),
        ("Online UPI fraud me 50000 gaye, cyber crime complaint kaise karun?", "IT ACT"),
        ("Someone hacked my Instagram and is demanding money", "IT ACT"),
        ("accident ke baad compensation ka claim kaise karein", "MOTOR VEHICLES"),
    ],
)
def test_plain_language_question_routes_to_the_expected_act(query: str, act_key: str) -> None:
    matched = _first_rule(query)
    assert matched is not None and matched[0] == act_key


@pytest.mark.parametrize(
    "query",
    [
        "Can a Muslim woman seek divorce? What is khula?",
        "grounds for divorce in a Christian marriage",
        "I bought a defective phone online, seller refuses refund",
        "my neighbour borrowed money and did not return",
    ],
)
def test_unrelated_or_other_personal_law_questions_are_not_hijacked(query: str) -> None:
    matched = _first_rule(query)
    assert matched is None or matched[0] not in {"HINDU MARRIAGE", "DV ACT", "DOWRY", "IT ACT"}


def test_every_concept_rule_target_is_registered_in_the_retriever() -> None:
    for _pattern, act_key, _sections, _expansion in CONCEPT_SECTION_RULES:
        assert act_key in _ACT_ABBREVIATION_TO_METADATA_NAMES, act_key
        assert act_key in _ACT_ABBREVIATION_TO_CANONICAL_NAME, act_key


def test_stub_chunks_are_dropped_from_hybrid_candidates() -> None:
    from app.rag.retriever import without_stub_chunks
    from app.schemas.common import RetrievedChunk

    def chunk(text: str) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=text[:8] or "x", document_id="d", text=text, score=0.5, metadata={}
        )

    kept = without_stub_chunks(
        [
            chunk("Section 9.\nAmendment"),
            chunk("Section 16"),
            chunk("13. Divorce - (1) Any marriage may be dissolved."),
        ]
    )
    assert [c.text[:3] for c in kept] == ["13."]


@pytest.mark.parametrize(
    "query",
    [
        "Section 54 Indian Evidence Act",
        "Explain section 3 of the Evidence Act",
        "Evidence Act section 27",
    ],
)
def test_evidence_act_citations_resolve_to_a_registered_act(query: str) -> None:
    from app.intent.detector import parse_section_lookup, parse_section_lookup_act

    act_key = parse_section_lookup_act(query)
    assert act_key == "EVIDENCE"
    assert parse_section_lookup(query) is not None
    assert act_key in _ACT_ABBREVIATION_TO_METADATA_NAMES
    assert act_key in _ACT_ABBREVIATION_TO_CANONICAL_NAME
