"""BNSS short-title / commencement / application questions resolve to Section 1, and the
commencement notification is attached to commencement questions."""

import asyncio

import pytest

from app.rag.query_rewriter import CONCEPT_SECTION_RULES
from app.rag.retriever import _COMMENCEMENT_CUE_RE, LegalRetriever
from app.rag.section_tag_audit import trim_gazette_front_matter
from app.schemas.common import RetrievedChunk


def _bnss_section_1_rule(query: str) -> bool:
    return any(
        pattern.search(query) and act == "BNSS" and sections == ("1",)
        for pattern, act, sections, _expansion in CONCEPT_SECTION_RULES
    )


@pytest.mark.parametrize(
    "query",
    [
        "When did BNSS come into force?",
        "When did Bharatiya Nagarik Suraksha Sanhita come into force?",
        "BNSS commencement date",
        "BNSS effective date",
        "When was BNSS implemented?",
        "What is the commencement date of BNSS?",
        "What is the short title of BNSS?",
        "short title of the Bharatiya Nagarik Suraksha Sanhita",
        "What is the application of BNSS?",
        "extent of the BNSS",
        "BNSS Section 1 commencement",
    ],
)
def test_bnss_section_1_topics_route_to_section_1(query: str) -> None:
    assert _bnss_section_1_rule(query)


@pytest.mark.parametrize(
    "query",
    [
        "application for bail under BNSS",
        "BNSS section 35 arrest without warrant",
        "How does BNSS define a summons case?",
        "BNS commencement date",
        "What is the commencement of the Companies Act?",
        "IPC to BNS mapping",
    ],
)
def test_other_questions_do_not_route_to_bnss_section_1(query: str) -> None:
    assert not _bnss_section_1_rule(query)


def test_only_commencement_questions_attach_the_notification() -> None:
    assert _COMMENCEMENT_CUE_RE.search("When did BNSS come into force?")
    assert _COMMENCEMENT_CUE_RE.search("BNSS commencement date")
    assert not _COMMENCEMENT_CUE_RE.search("What is the short title of BNSS?")
    assert not _COMMENCEMENT_CUE_RE.search("What is the application of BNSS?")


class _StubStore:
    def __init__(self, notifications: list[RetrievedChunk]) -> None:
        self.notifications = notifications
        self.asked: list[str] = []

    async def find_commencement_notifications(
        self, act_full_name: str, filters: dict
    ) -> list[RetrievedChunk]:
        self.asked.append(act_full_name)
        return list(self.notifications)


def _chunk(chunk_id: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text="t", score=score, metadata={})


def _retriever(store: _StubStore) -> LegalRetriever:
    retriever = LegalRetriever.__new__(LegalRetriever)
    retriever.vector_store = store  # type: ignore[assignment]
    return retriever


def test_notification_is_added_ahead_of_other_results_and_kept_within_top_k() -> None:
    store = _StubStore([_chunk("note", 0.0)])
    results = [_chunk("s1", 0.9), _chunk("a", 0.5), _chunk("b", 0.4)]
    out = asyncio.run(_retriever(store)._attach_commencement_notifications(results, "BNSS", {}, 3))
    assert [c.chunk_id for c in out] == ["note", "s1", "a"]
    assert store.asked == ["bharatiya nagarik suraksha sanhita"]
    assert out[0].score > 0


def test_nothing_changes_when_the_act_has_no_commencement_notification() -> None:
    results = [_chunk("s1", 0.9)]
    out = asyncio.run(
        _retriever(_StubStore([]))._attach_commencement_notifications(results, "BNSS", {}, 3)
    )
    assert out == results


def test_notification_already_retrieved_is_not_duplicated() -> None:
    store = _StubStore([_chunk("note", 0.0)])
    results = [_chunk("note", 0.3), _chunk("s1", 0.9)]
    out = asyncio.run(_retriever(store)._attach_commencement_notifications(results, "BNSS", {}, 4))
    assert [c.chunk_id for c in out].count("note") == 1


def test_gazette_front_matter_is_dropped_but_the_notification_is_kept_verbatim() -> None:
    text = (
        "1255 GI/2024\nxxxGIDHxxx\nEXTRAORDINARY\nPUBLISHED BY AUTHORITY\n"
        "CG-DL-E-24022024-252354\n2 THE GAZETTE OF INDIA : EXTRAORDINARY\n"
        "MINISTRY OF HOME AFFAIRS\nNOTIFICATION\nS.O. 848(E).—In exercise of the powers\n"
    )
    trimmed = trim_gazette_front_matter(text)
    assert trimmed.startswith("MINISTRY OF HOME AFFAIRS")
    assert trimmed in text and "xxxGIDHxxx" not in trimmed


def test_text_without_a_masthead_is_returned_unchanged() -> None:
    text = "MINISTRY OF HOME AFFAIRS\nNOTIFICATION\n"
    assert trim_gazette_front_matter(text) == text
    assert trim_gazette_front_matter("PUBLISHED BY AUTHORITY\nno ministry line") == (
        "PUBLISHED BY AUTHORITY\nno ministry line"
    )


@pytest.mark.parametrize(
    ("query", "prefix", "number"),
    [
        ("What does notification S.O. 848(E) say?", "S.O.", "848"),
        ("SO 848(E) BNSS", "SO", "848"),
        ("vide G.S.R. 123 (E) of 2020", "G.S.R.", "123"),
    ],
)
def test_notification_citation_is_recognised(query: str, prefix: str, number: str) -> None:
    from app.rag.retriever import _NOTIFICATION_CITATION_RE

    match = _NOTIFICATION_CITATION_RE.search(query)
    assert match is not None
    assert (match.group("prefix"), match.group("number")) == (prefix, number)


@pytest.mark.parametrize("query", ["section 848(E)", "S.O. 8480", "order 848"])
def test_non_citations_are_not_recognised(query: str) -> None:
    from app.rag.retriever import _NOTIFICATION_CITATION_RE

    assert _NOTIFICATION_CITATION_RE.search(query) is None


def test_leading_chunks_come_first_without_duplicates_and_survive_top_k() -> None:
    out = LegalRetriever._with_leading_chunks(
        [_chunk("a", 0.9), _chunk("note", 0.2), _chunk("b", 0.5)], [_chunk("note", 0.0)], 2
    )
    assert [c.chunk_id for c in out] == ["note", "a"]
    assert LegalRetriever._with_leading_chunks([_chunk("a", 0.9)], [], 2)[0].chunk_id == "a"
