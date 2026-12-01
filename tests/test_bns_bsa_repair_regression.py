"""Part 46 BNS/BSA human-review pass: regression coverage for every repaired
behavior.

Two layers, mirroring `tests/test_legal_benchmark.py`'s own split:

- Unit layer (no DB): `app.rag.metadata.SECTION_HEADING_GRAMMATICAL_OPENER_RE`
  and `SectionAwareChunker._split_on_legal_boundaries` directly, against the
  REAL BNS text confirmed live to previously fail (Sections 20-27/29-36/
  38-42 -- no title-dash, no "(1)" opener, a bare grammatically-complete
  sentence). Always runs, pins the exact regex fix so it cannot silently
  regress.
- Integration layer (live DB): the actual repaired/rejected documents in
  the running corpus. Two kinds:
    * Plain Mongo reads (hash/review_status/page-citation checks) only need
      MongoDB on loopback, already exempted by `conftest.py`'s network guard,
      so these always run.
    * Anything calling `LegalRetriever.retrieve` also constructs a real
      `EmbeddingProvider`, which touches HuggingFace Hub -- a genuine
      non-loopback network call the guard correctly blocks by default.
      Gated behind `LEGAL_AI_RUN_BENCHMARK=1`, the exact same opt-in
      `tests/test_legal_benchmark.py`'s own live-retrieval test already
      uses (that name is also one of the guard's own recognised opt-out
      vars, so setting it both un-skips these tests AND lets the guard
      itself allow the embedding-model network check through).
"""

from __future__ import annotations

import asyncio
import os

import pytest
from pypdf import PdfReader

from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.chunker import SectionAwareChunker
from app.rag.metadata import MetadataExtractor
from app.rag.retriever import LegalRetriever

requires_benchmark_env = pytest.mark.skipif(
    not os.getenv("LEGAL_AI_RUN_BENCHMARK"),
    reason="set LEGAL_AI_RUN_BENCHMARK=1 to run live retrieval checks (needs MongoDB + the embedding model)",
)

BNS_FOCUS_SECTIONS = (
    [str(n) for n in range(20, 28)]
    + [str(n) for n in range(29, 37)]
    + [str(n) for n in range(38, 43)]
)
BSA_FOCUS_SECTIONS = ["2", "22", "39", "61", "63", "104"]
BNS_SOURCE = "The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf"
REJECTED_DELHI_SOURCE = "delhi_law_dept_centralized_cos_933cff3b96bc4c1f15c77124_english.pdf"

# The real BNS text for each focus section's opening line, extracted once and
# hand-confirmed against the source PDF during the review pass -- not
# re-read from the live corpus, so this test pins the FIX, not whatever the
# corpus happens to contain today.
_REAL_BNS_OPENERS: dict[str, str] = {
    "20": "20.Nothing is an offence which is done by a child under seven years of age.",
    "21": "21.Nothing is an offence which is done by a child above seven years of age and under twelve years of age.",
    "22": "22.Nothing is an offence which is done by a person who, at the time of doing it, by reason of unsoundness of mind.",
    "23": "23. Nothing is an offence which is done by a person who, at the time of doing it, is, by reason of intoxication, incapable.",
    "24": "24.In cases where an act done is not an offence unless done with a particular knowledge or intent.",
    "25": "25.Nothing which is not intended to cause death, or grievous hurt, and which is not known by the doer.",
    "26": "26.Nothing, which is not intended to cause death, is an offence by reason of any harm which it may cause.",
    "27": "27.Nothing which is done in good faith for the benefit of a person under twelve years of age.",
    "28": "28.A consent is not such a consent as is intended by any section of this Sanhita.",
    "29": "29.The exceptions in sections 25, 26 and 27 do not extend to acts which are offences independently of any harm.",
    "30": "30.Nothing is an offence by reason of any harm which it may cause to a person for whose benefit it is done in good faith.",
    "31": "31.No communication made in good faith is an offence by reason of any harm to the person to whom it is made.",
    "32": "32.Except murder, and offences against the State punishable with death, nothing is an offence.",
    "33": "33.Nothing is an offence by reason that it causes, or that it is intended to cause, or that it is known to be likely to cause.",
    "34": "34. Nothing is an offence which is done in the exercise of the right of private defence.",
    "35": "35.Every person has a right, subject to the restrictions contained in section 37, to defend.",
    "36": "36.When an act, which would otherwise be a certain offence, is not that offence, by reason of the youth.",
    "38": "38.The right of private defence of the body extends, under the restrictions specified in section 37.",
    "39": "39.If the offence be not of any of the descriptions specified in section 38, the right of private defence of the body.",
    "40": "40.The right of private defence of the body commences as soon as a reasonable apprehension of danger to the body arises.",
    "41": "41.The right of private defence of property extends, under the restrictions specified in section 37.",
    "42": "42. If the offence, the committing of which, or the attempting to commit which occasions the exercise of the right of private defence.",
}


class TestGrammaticalOpenerRegexUnit:
    """No DB. Pins the regex fix itself against real, hand-confirmed BNS text."""

    @pytest.mark.parametrize("section", sorted(_REAL_BNS_OPENERS, key=lambda s: (len(s), s)))
    def test_metadata_extractor_tags_every_focus_section(self, section: str) -> None:
        text = _REAL_BNS_OPENERS[section]
        result = asyncio.run(MetadataExtractor().extract(text, {}))
        assert result.get("section_number") == section, (
            f"Section {section} opener {text[:50]!r} was not recognised -- got "
            f"section_number={result.get('section_number')!r}"
        )
        assert result.get("section_number_provenance") == "heading"

    def test_chunker_splits_every_focus_section_into_its_own_boundary(self) -> None:
        # Concatenate all openers as one document-shaped blob (each on its own
        # line, as the real PDF text has them) and confirm the boundary
        # regex fires before EVERY one of them -- i.e. none merges into its
        # neighbour, which is the exact live-reproduced BNS Section 27/28
        # failure (see `app/rag/chunker.py`'s own comment).
        blob = "\n".join(_REAL_BNS_OPENERS[s] for s in sorted(_REAL_BNS_OPENERS, key=int))
        parts, has_clean_headings = SectionAwareChunker()._split_on_legal_boundaries(blob)
        assert has_clean_headings
        assert len(parts) == len(_REAL_BNS_OPENERS), (
            f"Expected {len(_REAL_BNS_OPENERS)} separate parts (one per section), got {len(parts)} -- "
            "two sections were merged into one chunk."
        )
        for part in parts:
            extracted = asyncio.run(MetadataExtractor().extract(part, {}))
            # Every part must open with EXACTLY one focus section's own text,
            # not a neighbour's -- the literal live-repro of the 27/28 bug
            # was a chunk existing at all whose FIRST line belongs to one
            # section but whose extracted section_number names another.
            first_number = part.split(".", 1)[0].strip()
            assert extracted.get("section_number") == first_number


@pytest.mark.kb_required
class TestRepairedCorpusIntegration:
    """Live DB. Exercises the actual repaired/rejected documents through the
    real retriever, the same way a live `/chat` request would.

    Deliberately ONE `asyncio.run()` call per test method, looping over
    sections INSIDE that single call, rather than `@pytest.mark.parametrize`
    -- motor binds its client to the event loop that created it, and pytest
    gives each parametrized call its own fresh loop, so a second `asyncio.
    run()` after the first has returned fails with "Event loop is closed"
    (confirmed live). `tests/test_legal_benchmark.py`'s own live-DB test has
    exactly the same one-call shape for the same reason (see its comment).
    """

    def test_bns_focus_sections_correctly_tagged_in_the_corpus(self) -> None:
        """Direct Mongo check (no embedding model needed, always runs): every
        focus section now has its OWN, correctly-identified BNS chunk in the
        corpus -- the actual repair. Deliberately bypasses `review_status`
        filtering (unlike retrieval) because the repair is data correctness,
        independent of whether a human has approved it yet."""

        async def _run() -> None:
            await mongodb.connect()
            try:
                coll = mongodb.db[EMBEDDINGS_METADATA]
                for section in BNS_FOCUS_SECTIONS:
                    doc = await coll.find_one(
                        {
                            "metadata.source_document": BNS_SOURCE,
                            "metadata.section_number": section,
                            "metadata.document_status": "active",
                        }
                    )
                    assert doc is not None, (
                        f"Section {section}: no active chunk found after the repair."
                    )
                    act_name = str(doc["metadata"].get("act_name", "")).upper()
                    assert "NYAYA" in act_name or "NY A Y A" in act_name, (
                        f"Section {section}: tagged with a non-BNS act_name: {doc['metadata'].get('act_name')!r}"
                    )
            finally:
                await mongodb.close()

        asyncio.run(_run())

    @requires_benchmark_env
    def test_bns_focus_sections_still_gated_pending_human_approval(self) -> None:
        """The repair is deliberately NOT an approval -- `review_status`
        stayed `needs_review` (see `test_bns_document_hash_preserved_and_
        still_needs_review`), so retrieval (which enforces `review_status=
        approved` for the shared corpus) must still return nothing for these
        sections today. This is expected to start returning real, correct
        matches the moment a human runs `kb_review_cli.py approve` -- this
        test intentionally does NOT need to change when that happens, since
        it only asserts that nothing not-yet-approved leaks through.
        """

        async def _run() -> None:
            await mongodb.connect()
            try:
                retriever = LegalRetriever()
                for section in BNS_FOCUS_SECTIONS:
                    _, results = await retriever.retrieve(
                        f"Explain Section {section} of BNS", top_k=8
                    )
                    for chunk in results:
                        assert chunk.metadata.get("review_status") == "approved", (
                            f"Section {section}: an un-approved BNS chunk leaked through retrieval "
                            f"(review_status={chunk.metadata.get('review_status')!r})"
                        )
            finally:
                await mongodb.close()

        asyncio.run(_run())

        asyncio.run(_run())

    @requires_benchmark_env
    def test_bsa_focus_sections_never_resolve_from_an_unapproved_source(self) -> None:
        """None of these sections currently has an APPROVED source (the one
        document that covers them, `1_The_Bharatiya_Sakshya_Document_2025-
        10-06.pdf`, is still under review per Task 3 -- "do not approve it
        yet"). The correct, honest behavior today is an empty result, not a
        wrong-Act leak and not a premature citation of unreviewed content.
        This test is EXPECTED to also pass unmodified once a human approves
        the covering source and it starts returning a real match.
        """

        async def _run() -> None:
            await mongodb.connect()
            try:
                retriever = LegalRetriever()
                for section in BSA_FOCUS_SECTIONS:
                    _, results = await retriever.retrieve(f"Explain BSA Section {section}", top_k=8)
                    for chunk in results:
                        assert chunk.metadata.get("review_status") in (None, "approved"), (
                            f"BSA Section {section}: an un-approved/rejected chunk reached retrieval "
                            f"(review_status={chunk.metadata.get('review_status')!r}, source="
                            f"{chunk.metadata.get('source_document')!r})"
                        )
                        if chunk.metadata.get("review_status") == "approved":
                            assert "SAKSHYA" in str(chunk.metadata.get("act_name", "")).upper()
            finally:
                await mongodb.close()

        asyncio.run(_run())

    @requires_benchmark_env
    def test_rejected_delhi_document_never_appears_in_retrieval(self) -> None:
        async def _run() -> None:
            await mongodb.connect()
            try:
                retriever = LegalRetriever()
                for question in (
                    "Explain section 26 of Bharatiya Nyaya Sanhita",
                    "Explain section 28 of Bharatiya Nyaya Sanhita",
                    "Explain section 30 of Bharatiya Nyaya Sanhita",
                ):
                    _, results = await retriever.retrieve(question, top_k=10)
                    sources = {str(chunk.metadata.get("source_document")) for chunk in results}
                    assert REJECTED_DELHI_SOURCE not in sources, (
                        f"Rejected document {REJECTED_DELHI_SOURCE!r} appeared in retrieval for {question!r}"
                    )
                    # Belt-and-suspenders: confirm directly against the DB too,
                    # independent of retrieval-layer filtering.
                    coll = mongodb.db[EMBEDDINGS_METADATA]
                    n_approved = await coll.count_documents(
                        {
                            "metadata.source_document": REJECTED_DELHI_SOURCE,
                            "metadata.review_status": "approved",
                        }
                    )
                    assert n_approved == 0
            finally:
                await mongodb.close()

        asyncio.run(_run())

    def test_bns_page_citations_match_the_real_pdf_page(self) -> None:
        """Every focus-section chunk's claimed `page_number` must contain
        that chunk's own text on the real PDF page -- the exact defect this
        repair fixed (previously off by several pages for at least one
        confirmed case)."""
        path = (
            r"C:\Law Chatbot\Law Chatbot\legal_ai_assistant\storage\knowledge_base"
            r"\The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf"
        )
        reader = PdfReader(path)

        async def _fetch() -> list[dict]:
            await mongodb.connect()
            try:
                coll = mongodb.db[EMBEDDINGS_METADATA]
                return [
                    doc
                    async for doc in coll.find(
                        {
                            "metadata.source_document": BNS_SOURCE,
                            "metadata.section_number": {"$in": BNS_FOCUS_SECTIONS},
                            "metadata.document_status": "active",
                        }
                    )
                ]
            finally:
                await mongodb.close()

        docs = asyncio.run(_fetch())
        assert docs, "No active focus-section chunks found -- was the repair applied?"
        checked = 0
        for doc in docs:
            page_number = doc["metadata"].get("page_number")
            if not page_number:
                continue
            pdf_page_text = reader.pages[page_number - 1].extract_text() or ""
            assert doc["text"][:40] in pdf_page_text, (
                f"Section {doc['metadata'].get('section_number')}: claimed page_number={page_number} "
                f"does not contain this chunk's own opening text."
            )
            checked += 1
        assert (
            checked >= len(BNS_FOCUS_SECTIONS) - 2
        )  # tolerate at most 2 chunks with no page evidence at all

    def test_bns_document_hash_preserved_and_review_status_is_a_human_decision(self) -> None:
        """`document_hash` must never change from the repair alone -- that
        invariant holds regardless of what happens to `review_status`
        afterwards. `review_status` itself is deliberately NOT pinned to
        `needs_review` here: `scripts/kb_repair_bns_document.py` must never
        set it to `approved` on its own (that would be self-approval), but a
        HUMAN reviewing the repair's evidence and running `kb_review_cli.py
        approve` afterwards is the intended, correct next step -- this test
        only asserts the hash the human approved is the SAME hash the repair
        produced, not that approval never happened."""

        async def _run() -> None:
            await mongodb.connect()
            try:
                coll = mongodb.db[EMBEDDINGS_METADATA]
                hashes = await coll.distinct(
                    "metadata.document_hash",
                    {"metadata.source_document": BNS_SOURCE, "metadata.document_status": "active"},
                )
                statuses = await coll.distinct(
                    "metadata.review_status",
                    {"metadata.source_document": BNS_SOURCE, "metadata.document_status": "active"},
                )
                assert hashes == [
                    "c9da896e7a16c481a46235789f74f545b7a9ed7f3a5c8049d0b1b9252c6731f4"
                ]
                assert statuses in (["needs_review"], ["approved"]), (
                    f"Unexpected review_status after the repair: {statuses} -- expected either "
                    "the repair's own untouched 'needs_review' or a human's later 'approved'."
                )
            finally:
                await mongodb.close()

        asyncio.run(_run())
