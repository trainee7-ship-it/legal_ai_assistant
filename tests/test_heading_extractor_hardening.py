"""Section-heading extraction hardening (2026-10-07).

Protects the original failure -- a CROSS-REFERENCE number ("... sections 103, 105,
326 ...") being taken as the chunk's section -- while recognising genuine heading
shapes that used to be missed (`1-A.`, `6[1A.`, `Section 35.`, and one-sentence
Gazette provisions like "79. A warrant of arrest may be executed ...").
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from app.rag.metadata import MetadataExtractor
from app.rag.retriever import LegalRetriever
from app.rag.section_tag_audit import (
    detect_headings,
    detect_strong_headings,
    trim_to_section,
)
from app.rag.types import DocumentChunk
from app.rag.vector_store import VectorStore
from app.schemas.common import RetrievedChunk

EX = MetadataExtractor()
DASH = "—"


class TestIngestionExtractor:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("1. (1) Short title and commencement.", "1"),
            ("35. When police may arrest without warrant." + DASH + "(1) Any police officer", "35"),
            ("187. (1) Whenever any person is arrested and detained in custody", "187"),
            ("482. (1) When any person has reason to believe that he may be arrested", "482"),
            (
                "1A. Definitions." + DASH + "In this Act, unless the context otherwise requires,",
                "1A",
            ),
            ("35A. Special power." + DASH + "(1) Where the Court", "35A"),
            (
                "1-A. Definitions." + DASH + "In this Act, unless the context otherwise requires,",
                "1A",
            ),
            ("35-A. Special power." + DASH + "(1) Where the Court", "35A"),
            ("6[1A. (1) Where any order is made under this Code against a person", "1A"),
            (
                "2[143A. Power to direct interim compensation." + DASH + "(1) Notwithstanding",
                "143A",
            ),
            ("3[5. (1) Any police officer may without an order", "5"),
            ("Section 35. When police may arrest without warrant.\nAny police officer may", "35"),
            ("SECTION 35\nWhen police may arrest without warrant.", "35"),
            ("Sec. 35. When police may arrest without warrant.", "35"),
        ],
    )
    def test_genuine_headings_are_recognised_as_headings(self, text: str, expected: str) -> None:
        assert EX._section_number(text) == (expected, "heading")

    @pytest.mark.parametrize(
        "text",
        [
            "The provisions of this Code shall apply under section 35 to every person.",
            "whoever commits an offence as mentioned in section 326 shall be punished",
            "the matter referred to in section 482 the Court may direct",
            "section 35 shall apply to every person.",
            "namely, 103, 105, 111, 326, 331 and the arrest is required",
        ],
    )
    def test_a_cross_reference_is_never_a_heading(self, text: str) -> None:
        result = EX._section_number(text)
        assert result is None or result[1] != "heading"

    @pytest.mark.parametrize(
        "text", ["3 5 . (1) Any police officer may", "S5. (1) Any police officer may"]
    )
    def test_ocr_noise_is_not_guessed_into_a_heading(self, text: str) -> None:
        assert EX._section_number(text) is None

    def test_the_original_326_failure(self) -> None:
        chunk = (
            "if committed in India, would be an offence punishable\nunder any of the following "
            "sections of the Bharatiya Nyaya Sanhita, 2023, namely,\n103, 105, 111, 112, 113, "
            "178 to 181, 305, 307, 326, 331,\n35. (1) Any police officer may without an order "
            "from a Magistrate and without a\nwarrant, arrest any person"
        )
        assert EX._section_number(chunk) == ("35", "heading")

    def test_heading_beats_a_cross_reference_in_the_same_chunk(self) -> None:
        text = "see section 326 for the punishment.\n35. (1) Any police officer may arrest"
        assert EX._section_number(text) == ("35", "heading")


class TestAuditHeadingDetection:
    def test_strong_shapes_incl_multi_heading_chunk(self) -> None:
        text = (
            "tail of 480 text.\n481. (1) Before conclusion of the trial and before disposal of the "
            "appeal, the Court may require bond.\n482. (1) When any person has reason to believe "
            "that he may be arrested on an accusation, he may apply."
        )
        assert [h.number for h in detect_strong_headings(text)] == ["481", "482"]

    def test_in_prose_numbers_are_not_headings(self) -> None:
        text = "see sections 103, 105, 326 and 331.\nas referred to in section 482 the Court may"
        assert detect_headings(text) == []


GAZETTE_CHUNK = (
    "tail of the previous provision.\n"
    "76. A warrant directed to any police officer may also be executed by any other police officer.\n"
    "77. The police officer or other person executing a warrant of arrest shall notify the substance.\n"
    "78. The police officer or other person executing a warrant of arrest shall without "
    "unnecessary delay bring the person arrested before the Court.\n"
    "79. A warrant of arrest may be executed at any place in India.\n"
    "Power to\ndirect security\nto be taken.\n"
    "80. (1) When a warrant is to be executed outside the local jurisdiction of the Court issuing it."
)


class TestSequenceConfirmedSentenceHeadings:
    def test_a_sentence_shaped_run_reaching_a_strong_heading_is_confirmed(self) -> None:
        assert [h.number for h in detect_headings(GAZETTE_CHUNK)] == ["76", "77", "78", "79", "80"]
        assert [h.number for h in detect_strong_headings(GAZETTE_CHUNK)] == ["80"]

    def test_trim_returns_exactly_the_requested_provision(self) -> None:
        trimmed = trim_to_section(GAZETTE_CHUNK, "79")
        assert trimmed.startswith("79. A warrant of arrest may be executed at any place in India.")
        assert "80. (1)" not in trimmed and "78." not in trimmed

    def test_an_isolated_numbered_sentence_is_not_a_heading(self) -> None:
        assert detect_headings("12. The committee met on Tuesday to consider the report.") == []

    def test_a_footnote_list_is_never_confirmed(self) -> None:
        text = (
            "35. (1) Any police officer may arrest.\n"
            "1. Ins. by Act 33 of 1947, s. 2.\n2. Subs. by Act 3 of 1951, s. 3.\n"
            "3. The words were omitted by Act 55 of 2002."
        )
        assert [h.number for h in detect_headings(text)] == ["35"]

    def test_a_list_far_from_any_heading_is_not_chained(self) -> None:
        text = "35. (1) Any police officer may arrest.\n9. The accused shall appear.\n10. The Court may order."
        assert [h.number for h in detect_headings(text)] == ["35"]


class _ScanStore(VectorStore):
    """Metadata equality finds nothing for the section (it sits inside a chunk tagged
    with an earlier heading); only the text-heading scan can reach it."""

    def __init__(self, scan_results: list[RetrievedChunk], metadata_results: list[RetrievedChunk]):
        self.scan_results, self.metadata_results = scan_results, metadata_results

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        raise NotImplementedError

    async def search(self, *_a: Any, **_k: Any):
        raise AssertionError("an exact citation must not fall through to hybrid search")

    async def delete_by_source(self, source_document: str) -> int:
        raise NotImplementedError

    async def find_by_section_number(self, section_number, filters):
        return [
            c.model_copy(deep=True)
            for c in self.metadata_results
            if c.metadata["section_number"] == section_number
        ]

    async def find_named_section(self, section_number, act_name, filters, known_variants=None):
        found = [c.model_copy(deep=True) for c in self.scan_results]
        for chunk in found:
            chunk.metadata.update(
                section_number=section_number, section_number_provenance="heading"
            )
        return found


class _Embeddings:
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


TWO_SECTIONS = (
    "tail of 480.\n"
    "481. (1) Before conclusion of the trial and before disposal of the appeal, the Court trying the "
    "offence may require the accused to execute bonds with sureties to appear.\n"
    "482. (1) When any person has reason to believe that he may be arrested on an accusation of "
    "having committed a non-bailable offence, he may apply to the High Court or the Court of Session "
    "for a direction that in the event of such arrest he shall be released on bail."
)


def _gazette_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="9e1c9240",
        score=0.65,
        text=TWO_SECTIONS,
        metadata={
            "act_name": "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
            "section_number": "481",  # the chunk's one scalar tag: its first heading
            "source_document": "BNSS_2023_Official_Gazette.pdf",
            "section_number_provenance": "fallback",
        },
    )


def _retrieve(store: VectorStore, query: str) -> list[RetrievedChunk]:
    retriever = LegalRetriever(embeddings=_Embeddings(), vector_store=store)
    _rewritten, results = asyncio.run(
        retriever.retrieve(query, top_k=5, filters={}, intent="SECTION_LOOKUP")
    )
    return results


class TestMultiSectionChunkRetrieval:
    """A chunk holding 481 AND 482 carries one tag (481). Each section must be
    reachable from the canonical copy alone, and must not leak into the other."""

    def test_481_is_served_from_the_tag_without_the_next_provision(self) -> None:
        results = _retrieve(_ScanStore([], [_gazette_chunk()]), "BNSS 481")
        assert [c.metadata["section_number"] for c in results] == ["481"]
        assert results[0].text.startswith("481. (1) Before conclusion of the trial")
        assert "482." not in results[0].text

    @pytest.mark.parametrize(
        "query",
        [
            "BNSS 482",
            "Explain BNSS Section 482",
            "Section 482 of BNSS",
            "BNSS section 482 explained",
        ],
    )
    def test_482_is_found_by_the_heading_scan_and_trimmed(self, query: str) -> None:
        results = _retrieve(_ScanStore([_gazette_chunk()], [_gazette_chunk()]), query)
        assert results, "canonical chunk must be reachable"
        assert results[0].metadata["section_number"] == "482"
        assert results[0].metadata["source_document"] == "BNSS_2023_Official_Gazette.pdf"
        assert results[0].text.startswith("482. (1) When any person has reason to believe")
        assert (
            "481." not in results[0].text
            and "Before conclusion of the trial" not in results[0].text
        )
