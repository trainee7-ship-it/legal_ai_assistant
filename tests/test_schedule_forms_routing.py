"""BNSS First Schedule / Second Schedule forms: deterministic routing.

Unit tests are hermetic. The `live_kb` tests read the real knowledge base
(read-only) and run only when `LIVE_KB_TESTS=1`, so the default suite never
depends on a populated MongoDB.
"""

import asyncio
import os
import re
from typing import Any

import pytest

from app.rag.bnss_forms import BNSS_FORM_TITLES
from app.rag.retriever import LegalRetriever
from app.rag.schedule_forms import (
    MAX_FORM_NUMBER,
    ScheduleFormIntent,
    first_schedule_row_regex,
    form_header_regex,
    form_matches,
    match_form_titles,
    parse_schedule_form_query,
    row_matches,
)
from app.schemas.common import RetrievedChunk

# --------------------------------------------------------------- parsing ---


@pytest.mark.parametrize(
    ("query", "kind", "sections"),
    [
        (
            "Which court tries section 103 offences per the BNSS First Schedule?",
            "first_schedule_row",
            ("103",),
        ),
        ("which court tries BNS section 103", "first_schedule_row", ("103",)),
        ("Is BNS section 303(2) cognizable and bailable?", "first_schedule_row", ("303",)),
        ("Under the first schedule of BNSS, is section 64 bailable", "first_schedule_row", ("64",)),
        (
            "BNSS 1st schedule classification of offences for sections 85 and 86",
            "first_schedule_row",
            ("85", "86"),
        ),
        ("Explain the BNSS First Schedule", "first_schedule", ()),
        ("What does the Second Schedule of the BNSS contain?", "second_schedule", ()),
    ],
)
def test_schedule_queries_route_deterministically(
    query: str, kind: str, sections: tuple[str, ...]
) -> None:
    intent = parse_schedule_form_query(query)
    assert intent is not None and intent.kind == kind
    assert intent.sections == sections


@pytest.mark.parametrize(
    "query",
    [
        "What is bail under BNSS?",
        "Which court tries BNSS section 482?",  # procedure, not a classification row
        "Form 16 for income tax",
        "Explain section 103 of the BNS",  # operative section, not the schedule
        "Is murder cognizable?",  # no section cited
        "Form 12 for visa application",
        "Section 138 NI Act first schedule",  # other statute
        "",
    ],
)
def test_unrelated_queries_are_not_hijacked(query: str) -> None:
    assert parse_schedule_form_query(query) is None


@pytest.mark.parametrize("number", range(1, MAX_FORM_NUMBER + 1))
@pytest.mark.parametrize(
    "template",
    [
        "BNSS Form No. {n}",
        "bnss form {n}",
        "What is Form {n} of the Second Schedule of BNSS?",
        "B.N.S.S. form no {n}?",
    ],
)
def test_every_form_number_is_recognised(number: int, template: str) -> None:
    intent = parse_schedule_form_query(template.format(n=number))
    assert intent == ScheduleFormIntent("form", form_number=number, raw_form=str(number))


@pytest.mark.parametrize("raw", ["0", "59", "99", "100", "1000"])
def test_invalid_form_numbers_are_flagged_not_guessed(raw: str) -> None:
    intent = parse_schedule_form_query(f"BNSS form {raw}")
    assert intent is not None and intent.kind == "invalid_form"


def test_form_number_needs_bnss_context() -> None:
    assert parse_schedule_form_query("show me form 12") is None
    assert parse_schedule_form_query("BNS form 12") is None


def test_there_are_exactly_58_titled_forms() -> None:
    assert sorted(BNSS_FORM_TITLES) == list(range(1, 59))


@pytest.mark.parametrize("number", range(1, MAX_FORM_NUMBER + 1))
def test_every_form_is_findable_by_its_own_title(number: int) -> None:
    hits = match_form_titles(f"BNSS form for {BNSS_FORM_TITLES[number]}")
    assert number in hits
    # only genuinely identical titles may tie
    for other in hits:
        assert BNSS_FORM_TITLES[other].lower() == BNSS_FORM_TITLES[number].lower()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("BNSS form for warrant of arrest", (3,)),
        ("which BNSS form is the summons to witness", (34,)),
        ("BNSS form for bond to keep the peace", (13,)),
        (
            "What BNSS form is used for a warrant of imprisonment on failure to pay compensation",
            (36,),
        ),
        (
            "BNSS form for warrant to discharge a person imprisoned on failure to give security",
            (18, 48),
        ),
    ],
)
def test_representative_forms_by_purpose(query: str, expected: tuple[int, ...]) -> None:
    intent = parse_schedule_form_query(query)
    assert intent is not None and intent.kind == "form_title"
    assert intent.form_numbers == expected


def test_title_match_needs_the_word_form_and_bnss_context() -> None:
    assert parse_schedule_form_query("BNSS warrant of arrest procedure") is None
    assert parse_schedule_form_query("form for warrant of arrest") is None


# ------------------------------------------------------- row/form regexes ---

ROW_TEXT = (
    "preceding row text.\n"
    "99 Buying child for purposes Imprisonment for not less Cognizable. Non-bailable. Court of Session.\n"
    "103( 1) Murder. Death or imprisonment for Cognizable. Non-bailable. Court of Session.\n"
    "life and fine.\n"
    "104 Murder by life-convict. Death or imprisonment for Cognizable. Non-bailable. Court of Session.\n"
)


def test_row_regex_matches_table_rows_not_operative_headings() -> None:
    assert row_matches("103", ROW_TEXT)
    assert row_matches("99", ROW_TEXT)
    assert not row_matches("10", ROW_TEXT)  # no prefix matching
    assert not row_matches("3", ROW_TEXT)  # nor mid-number matching
    prose = "103. Whoever commits murder shall be punished.\nCognizable offence here.\n"
    assert not row_matches("103", prose)
    assert re.search(first_schedule_row_regex("103"), ROW_TEXT, re.MULTILINE)


def test_form_header_regex_exact_number_and_ignores_prose() -> None:
    text = "\nFORM No. 12\nWARRANT TO SEARCH SUSPECTED PLACE OF DEPOSIT\n"
    assert form_matches(12, text)
    assert not form_matches(1, text)
    assert not form_matches(2, text)
    assert form_matches(36, "ORM No. 36\nWARRANT OF IMPRISONMENT")  # chunk cut mid-word
    assert not form_matches(1, "notice in Form No. 1 of the Second Schedule shall be given")
    assert form_header_regex(5)


# ------------------------------------------------- retriever integration ---


class _StubStore:
    def __init__(self, found: list[RetrievedChunk]) -> None:
        self.found = found
        self.seen_intent: Any = None

    async def find_schedule_form_chunks(
        self, intent: Any, filters: dict[str, Any]
    ) -> list[RetrievedChunk]:
        self.seen_intent = intent
        return self.found


def _chunk(chunk_id: str, text: str = "x", score: float = 0.2) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=chunk_id, text=text, score=score, metadata={})


def _retriever(found: list[RetrievedChunk]) -> tuple[LegalRetriever, _StubStore]:
    retriever = LegalRetriever.__new__(LegalRetriever)
    store = _StubStore(found)
    retriever.vector_store = store  # type: ignore[assignment]
    return retriever, store


def test_schedule_chunks_lead_the_results_and_are_floored() -> None:
    retriever, _store = _retriever([_chunk("row", score=0.0)])
    results = asyncio.run(
        retriever._attach_schedule_form_chunks(
            [_chunk("noise1"), _chunk("noise2")],
            ScheduleFormIntent("first_schedule_row", sections=("103",)),
            {},
            5,
        )
    )
    assert results[0].chunk_id == "row"
    assert results[0].score >= 0.65
    assert {"noise1", "noise2"} <= {c.chunk_id for c in results}


def test_no_official_match_leaves_results_untouched() -> None:
    retriever, _ = _retriever([])
    original = [_chunk("a"), _chunk("b")]
    results = asyncio.run(
        retriever._attach_schedule_form_chunks(
            original, ScheduleFormIntent("form", form_number=12), {}, 5
        )
    )
    assert [c.chunk_id for c in results] == ["a", "b"]


def test_invalid_form_returns_nothing_so_strict_rag_refuses() -> None:
    retriever, store = _retriever([_chunk("should-not-be-used")])
    results = asyncio.run(
        retriever._attach_schedule_form_chunks(
            [_chunk("a")], ScheduleFormIntent("invalid_form", raw_form="99"), {}, 5
        )
    )
    assert results == [] and store.seen_intent is None


# ------------------------------------------------------- live KB (opt-in) ---

live_kb = pytest.mark.skipif(
    os.environ.get("LIVE_KB_TESTS") != "1", reason="set LIVE_KB_TESTS=1 to read the real KB"
)
GAZETTE = "BNSS_2023_Official_Gazette.pdf"
ARCHIVED_DUPLICATE_ID = "742f2344-79ef-4e8f-b8e9-f0a3a21427b6"


def _live(coro_factory: Any) -> Any:
    from app.database.mongodb import mongodb
    from app.rag.vector_store import MongoVectorStore

    async def run() -> Any:
        await mongodb.connect()
        try:
            return await coro_factory(MongoVectorStore())
        finally:
            await mongodb.close()

    return asyncio.run(run())


def _clean(text: str) -> str:
    return re.sub(r"[^a-z]", "", text.lower())


@live_kb
def test_live_all_58_forms_resolve_to_the_official_gazette_only() -> None:
    async def go(store: Any) -> dict[int, list[RetrievedChunk]]:
        return {
            n: await store.find_schedule_form_chunks(
                ScheduleFormIntent("form", form_number=n), {"review_status": "approved"}
            )
            for n in range(1, 59)
        }

    found = _live(go)
    for number, chunks in found.items():
        assert chunks, f"Form {number} not discoverable"
        for chunk in chunks:
            assert chunk.metadata["source_document"] == GAZETTE
            assert chunk.metadata["document_status"] == "active"
            assert chunk.metadata["review_status"] == "approved"
            assert chunk.metadata["verification_status"] == "verified"
            assert chunk.metadata.get("document_id") != ARCHIVED_DUPLICATE_ID
        # the chunk really carries the transcribed title (letter-spacing tolerant)
        assert any(_clean(BNSS_FORM_TITLES[number])[:25] in _clean(c.text) for c in chunks), number


@live_kb
@pytest.mark.parametrize(
    ("section", "needle"),
    [("103", "Murder"), ("303", "Theft"), ("64", "ape"), ("105", "Culpable homicide")],
)
def test_live_first_schedule_rows_for_known_sections(section: str, needle: str) -> None:
    async def go(store: Any) -> list[RetrievedChunk]:
        return await store.find_schedule_form_chunks(
            ScheduleFormIntent("first_schedule_row", sections=(section,)),
            {"review_status": "approved"},
        )

    chunks = _live(go)
    assert chunks, f"no First Schedule row for {section}"
    assert all(c.metadata["source_document"] == GAZETTE for c in chunks)
    assert any(row_matches(section, c.text) and needle in c.text for c in chunks)


@live_kb
def test_live_first_schedule_row_103_states_court_of_session() -> None:
    async def go(store: Any) -> list[RetrievedChunk]:
        return await store.find_schedule_form_chunks(
            ScheduleFormIntent("first_schedule_row", sections=("103",)),
            {"review_status": "approved"},
        )

    chunks = _live(go)
    row = next(
        m.group(0)
        for c in chunks
        if (m := re.search(r"^103\(\s*1\)[^\n]*Court of Session\.", c.text, re.MULTILINE))
    )
    assert "Murder" in row and "Non-bailable" in row


@live_kb
def test_live_archived_duplicate_never_contributes() -> None:
    async def go(store: Any) -> list[RetrievedChunk]:
        out: list[RetrievedChunk] = []
        for intent in (
            ScheduleFormIntent("first_schedule"),
            ScheduleFormIntent("second_schedule"),
            ScheduleFormIntent("first_schedule_row", sections=("103", "64", "303")),
            ScheduleFormIntent("form_title", form_numbers=(3, 13, 36)),
        ):
            out += await store.find_schedule_form_chunks(intent, {"review_status": "approved"})
        # even a caller that tries to override the lifecycle gate cannot get superseded chunks
        out += await store.find_schedule_form_chunks(
            ScheduleFormIntent("form", form_number=12),
            {"document_status": "superseded", "review_status": "approved"},
        )
        return out

    chunks = _live(go)
    assert chunks
    assert all(c.metadata["document_status"] == "active" for c in chunks)
    assert all(c.metadata.get("document_id") != ARCHIVED_DUPLICATE_ID for c in chunks)
    assert all(c.metadata["source_document"] == GAZETTE for c in chunks)


def test_degraded_answer_never_shows_unrelated_schedule_rows() -> None:
    """Under a provider outage the fallback used to quote the chunk and, once, began at the
    wrong First Schedule row (the s.103 question quoted s.90). It now only names the source,
    so no row of the chunk -- wanted or not -- is pasted back at the user."""
    from app.rag.schedule_forms import SCHEDULE_FORM_ANCHOR_KEY
    from app.services.chat_service import ChatService

    text = (
        "90( 1) Death caused by an act Imprisonment for 10 years Cognizable. Non-bailable. Court of Session.\n"
        "99 Buying child Imprisonment for 7 years Cognizable. Non-bailable. Court of Session.\n"
        "103( 1) Murder. Death or imprisonment for Cognizable. Non-bailable. Court of Session.\n"
        "life and fine.\n"
    )
    chunk = RetrievedChunk(
        chunk_id="c",
        text=text,
        score=0.9,
        metadata={
            "source_document": GAZETTE,
            "act_name": "Bharatiya Nagarik Suraksha Sanhita, 2023",
            "verification_status": "verified",
            SCHEDULE_FORM_ANCHOR_KEY: first_schedule_row_regex("103"),
        },
    )
    answer = ChatService()._extractive_kb_answer([chunk], "english")
    assert GAZETTE in answer  # the source is still named, with its verification status
    assert "(verification status: verified)" in answer
    assert "103( 1) Murder" not in answer  # not even the requested row is pasted back
    assert "Buying child" not in answer and "90( 1)" not in answer
    assert "\n> " not in answer  # no quoted block


def test_schedule_row_citation_is_labelled_and_counts_as_support_for_the_classified_section() -> (
    None
):
    """Live defect: a correct LLM answer ("offences under Section 103 ... Court of
    Session") was rejected as ungrounded because the schedule chunk carries no
    `section_number`, so the cited sections {105, 21, 76} did not include 103 and
    the answer was replaced by a raw quote. The row's own reference now counts."""
    from app.rag.citation import LegalCitationEngine, citation_from_metadata
    from app.rag.schedule_forms import (
        SCHEDULE_FORM_REF_KEY,
        SCHEDULE_FORM_ROWS_KEY,
    )

    schedule_meta = {
        "source_document": GAZETTE,
        "act_name": "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
        "chapter": "XXXIX",  # the chunker's wrong chapter for the whole First Schedule
        SCHEDULE_FORM_REF_KEY: "First Schedule, entry for section 103",
        SCHEDULE_FORM_ROWS_KEY: ["103"],
        "verification_status": "verified",
    }
    citation = citation_from_metadata(schedule_meta, source_document=GAZETTE)
    assert "First Schedule, entry for section 103" in citation.label
    assert "XXXIX" not in citation.label
    assert citation.section is None  # NOT presented as BNSS section 103

    engine = LegalCitationEngine()
    other = RetrievedChunk(
        chunk_id="o",
        text="x",
        score=0.2,
        metadata={"source_document": "Delhi_FAQ.pdf", "section_number": "105", "act_name": "FAQ"},
    )
    sched = RetrievedChunk(chunk_id="s", text="103( 1) Murder.", score=0.8, metadata=schedule_meta)
    citations = engine.citations_from_chunks([other, sched])
    answer = "Offences under Section 103 (murder) are triable by the Court of Session."
    grounded, reason = engine.validate_grounding(answer, citations, [other, sched])
    assert grounded, reason
    # ...and without the schedule row the same answer is (still) rejected.
    grounded, _ = engine.validate_grounding(answer, citations[:1], [other])
    assert not grounded


def test_quality_gate_accepts_the_classified_section_when_the_schedule_row_is_retrieved() -> None:
    from app.core.constants import LEGAL_DISCLAIMER
    from app.rag.answer_quality import Severity
    from app.rag.answer_quality import evaluate as evaluate_answer_quality
    from app.rag.citation import citation_from_metadata
    from app.rag.schedule_forms import SCHEDULE_FORM_REF_KEY, SCHEDULE_FORM_ROWS_KEY

    meta = {
        "source_document": GAZETTE,
        "act_name": "Bharatiya Nagarik Suraksha Sanhita, 2023",
        SCHEDULE_FORM_REF_KEY: "First Schedule, entry for section 103",
        SCHEDULE_FORM_ROWS_KEY: ["103"],
    }
    chunk = RetrievedChunk(
        chunk_id="s",
        text="103( 1) Murder. Death or imprisonment for Cognizable. Non-bailable. Court of Session.",
        score=0.8,
        metadata=meta,
    )
    source = citation_from_metadata(meta, source_document=GAZETTE)
    answer = (
        "Per the First Schedule of the BNSS, offences under Section 103 of the Bharatiya Nyaya "
        "Sanhita (murder) are triable by the Court of Session.\n\n" + LEGAL_DISCLAIMER
    )
    question = "Which court tries section 103 offences per the BNSS First Schedule?"
    verdict = evaluate_answer_quality(
        answer,
        question=question,
        language="english",
        sources=[source],
        ranked_chunks=[chunk],
        disclaimer=LEGAL_DISCLAIMER,
    )
    assert verdict.failed_check != "section_grounding", verdict.reason
    # an invented section is still caught
    bogus = answer.replace("103", "999")
    rejected = evaluate_answer_quality(
        bogus,
        question=question,
        language="english",
        sources=[source],
        ranked_chunks=[chunk],
        disclaimer=LEGAL_DISCLAIMER,
    )
    assert rejected.severity is Severity.REJECT and rejected.failed_check == "section_grounding"


def test_a_chunk_that_begins_mid_number_is_not_a_row_for_the_truncated_number() -> None:
    """Live defect: BNS 143(3) cut at a chunk boundary starts "3( 3) Trafficking",
    which matched a First Schedule lookup for section 3."""
    cut = "3( 3) Trafficking of more than Rigorous imprisonment for Cognizable. Non-bailable.\n"
    assert not row_matches("3", cut)
    assert row_matches("3", "prev\n" + cut)  # a genuine row of its own is still found


def test_routed_schedule_chunk_is_promoted_to_the_front_of_the_model_context() -> None:
    """Live defect: the reranker demoted the Form 3 chunk to 5th, so the model
    context and the extractive fallback both led with BNSS s.48."""
    from app.rag.schedule_forms import SCHEDULE_FORM_ANCHOR_KEY
    from app.services.chat_service import ChatService

    def chunk(cid: str, anchored: bool = False) -> RetrievedChunk:
        meta = {"source_document": GAZETTE}
        if anchored:
            meta[SCHEDULE_FORM_ANCHOR_KEY] = "x"
        return RetrievedChunk(chunk_id=cid, text="t", score=0.5, metadata=meta)

    ranked = [chunk("s48"), chunk("s35"), chunk("form3", anchored=True), chunk("s57")]
    assert [c.chunk_id for c in ChatService._promote_schedule_chunks(ranked)] == [
        "form3", "s48", "s35", "s57",
    ]  # fmt: skip
    plain = [chunk("a"), chunk("b")]
    assert ChatService._promote_schedule_chunks(plain) is plain  # untouched when nothing is routed


def test_grounding_counts_sections_referenced_by_the_retrieved_text_itself() -> None:
    """Live defect (3/3): the correct S.O. 848(E) exception answer cites "section
    106 of the BNS"; the notification chunk has no section number but its text
    says exactly that, so the answer is supported and must not be replaced by a
    raw quote."""
    from app.rag.citation import LegalCitationEngine, citation_from_metadata

    notification = RetrievedChunk(
        chunk_id="n",
        text="comes into force on 1 July 2024 except the entry relating to sub-section (2) of "
        "section 106 of the Bharatiya Nyaya Sanhita, 2023 in the First Schedule",
        score=0.7,
        metadata={"source_document": "BNSS_Commencement_Notification_SO_848E_23Feb2024.pdf",
                  "act_name": "Bharatiya Nagarik Suraksha Sanhita"},
    )  # fmt: skip
    gazette_s1 = RetrievedChunk(
        chunk_id="g", text="1. (1) This Act may be called ...", score=0.8,
        metadata={"source_document": GAZETTE, "act_name": "Bharatiya Nagarik Suraksha Sanhita", "section_number": "1"},
    )  # fmt: skip
    chunks = [gazette_s1, notification]
    citations = [
        citation_from_metadata(c.metadata, source_document=c.metadata["source_document"])
        for c in chunks
    ]
    engine = LegalCitationEngine()
    ok, reason = engine.validate_grounding(
        "It came into force on 1 July 2024 except the entry relating to section 106 of the Bharatiya Nyaya Sanhita.",
        citations,
        chunks,
    )
    assert ok, reason
    bad, _ = engine.validate_grounding(
        "Per section 999 the Sanhita is repealed.", citations, chunks
    )
    assert bad is False  # a section nothing retrieved mentions is still refused


def test_commencement_exception_directive_pins_the_precise_formulation() -> None:
    from app.rag.statute_currency import commencement_exception_directive

    context = (
        "appoints the 1st day of July, 2024 as the date on which the provisions of the Sanhita, except the entry "
        "relating to sub-section (2) of section 106 of the Bharatiya Nyaya Sanhita, 2023 in the First Schedule, "
        "shall come into force"
    )
    note = commencement_exception_directive(
        "Does the notification exclude BNS section 106(2)?", context
    )
    assert "First Schedule ENTRY" in note and "itself" in note and "Never say" in note
    # inactive without the exception text in the retrieved context, or for unrelated questions
    assert (
        commencement_exception_directive(
            "Does the notification exclude BNS section 106(2)?", "unrelated text"
        )
        == ""
    )
    assert commencement_exception_directive("What is bail?", context) == ""


def test_golden_exc_02_rejects_an_imprecise_yes_exclude_answer() -> None:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parent / "golden"))
    import golden_checks as gc

    case = next(c for c in gc.load_golden()["cases"] if c["id"] == "GS-EXC-02")
    source = {
        "source_document": "BNSS_Commencement_Notification_SO_848E_23Feb2024.pdf",
        "label": "x",
    }
    bad = {
        "answer": "Yes, the notification does specifically exclude Section 106(2) of the Bharatiya Nyaya Sanhita (BNS) from the First Schedule entry.",
        "sources": [source],
    }
    good = {
        "answer": "It does not exclude BNS section 106(2) itself; it excepts the entry relating to section 106(2) in the First Schedule of the BNSS.",
        "sources": [source],
    }
    assert gc.evaluate(case, bad)
    assert gc.evaluate(case, good) == []
