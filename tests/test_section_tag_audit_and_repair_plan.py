"""Read-only section-tag audit / dry-run repair planner (2026-10-07).

Pins the extraction rules the repair plan relies on and, just as important, that
the planning scripts can never write to the knowledge base.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.rag.section_tag_audit import (
    ChunkRecord,
    classify_chunk,
    current_extractor_view,
    detect_headings,
    link_overlap_neighbours,
    normalize_section,
    propose_repair,
    section_title_index,
)

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
READ_ONLY_SCRIPTS = (
    "kb_section_tag_audit_readonly.py",
    "kb_section_tag_repair_dry_run.py",
    "kb_duplicate_document_analysis_readonly.py",
    "kb_duplicate_retrieval_parity_readonly.py",
    "kb_bnss_duplicate_only_analysis_readonly.py",
)
# Cross-reference list that happens to contain the stored number -- the real
# BNSS case: a chunk tagged 326 whose only real heading is section 35.
CROSS_REFERENCE_CHUNK = (
    "if committed in India, would be an offence punishable\n"
    "under any of the following sections of the Bharatiya Nyaya Sanhita, 2023, namely,\n"
    "103, 105, 111, 112, 113, 178 to 181 (both inclusive), 305, 307, 326, 331,\n"
    "(b) the arrest is required;\n"
    "35. (1) Any police officer may without an order from a Magistrate and without a\n"
    "warrant, arrest any person who commits a cognizable offence in his presence."
)


def _record(text: str, stored: str | None, provenance: str | None = "fallback", cid: str = "c1"):
    return ChunkRecord(
        chunk_id=cid,
        document="doc.pdf",
        text=text,
        stored_section=stored,
        stored_provenance=provenance,
    )


class TestHeadingExtraction:
    @pytest.mark.parametrize(
        ("line", "expected"),
        [
            ("35. When police may arrest without warrant.—(1) Any police officer", "35"),
            ("35. (1) Any police officer may without an order", "35"),
            ("Section 35. When police may arrest", "35"),
            ("SECTION 35 - When police may arrest", "35"),
            ("35A. Power to direct interim compensation.—(1) Where", "35A"),
            ("35-A. Power to direct interim compensation.—(1) Where", "35A"),
            ("2[143A. Power to direct interim compensation.—(1) Where", "143A"),
        ],
    )
    def test_recognises_every_printed_heading_shape(self, line: str, expected: str) -> None:
        text = f"preceding sentence of the earlier section.\n{line}\nmore text"
        assert [h.number for h in detect_headings(text)] == [expected]

    def test_a_number_inside_running_text_is_not_a_heading(self) -> None:
        text = (
            "see sections 103, 105, 326 and 331 of the Sanhita.\nthe fine under section 35 applies"
        )
        assert detect_headings(text) == []

    def test_plain_numbered_list_items_are_not_headings(self) -> None:
        assert detect_headings("1. first item\n2. second item\n3. third item") == []

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("35-A", "35A"),
            ("35 a", "35A"),
            ("35A.", "35A"),
            ("326", "326"),
            ("abc", None),
            (None, None),
        ],
    )
    def test_normalize_section(self, raw: str | None, expected: str | None) -> None:
        assert normalize_section(raw) == expected

    def test_current_extractor_reads_the_heading_not_the_cross_reference(self) -> None:
        assert current_extractor_view(CROSS_REFERENCE_CHUNK) == ("35", "heading")


class TestClassifyChunk:
    def test_tag_that_is_a_heading_is_valid(self) -> None:
        assert classify_chunk("35. (1) Any police officer", "35")[0] == "valid"

    def test_far_off_tag_with_a_real_heading_is_critical(self) -> None:
        assert classify_chunk(CROSS_REFERENCE_CHUNK, "326") == ("critical", ["35"])

    def test_near_miss_is_suspicious_and_no_heading_is_continuation(self) -> None:
        assert classify_chunk("37. (1) text", "35")[0] == "suspicious"
        assert classify_chunk("just prose without any heading", "35")[0] == "continuation"

    def test_malformed_and_missing(self) -> None:
        assert classify_chunk("35. (1) text", "thirty five")[0] == "malformed"
        assert classify_chunk("35. (1) text", None)[0] == "missing"


class TestProposeRepair:
    def test_326_is_never_confused_with_35(self) -> None:
        proposal = propose_repair(_record(CROSS_REFERENCE_CHUNK, "326"))
        assert (proposal.category, proposal.action) == ("A", "RETAG")
        assert proposal.proposed_section == "35"
        assert proposal.detected_sections == ["35"]
        assert "cross reference" in proposal.reason or "non-heading" in proposal.reason
        assert proposal.extractor_view == "35:heading"

    def test_titles_say_what_the_wrong_and_right_sections_are(self) -> None:
        titles = {"326": "Deposition of medical witness.", "35": "When police may arrest."}
        proposal = propose_repair(_record(CROSS_REFERENCE_CHUNK, "326"), titles=titles)
        assert proposal.current_title == "Deposition of medical witness."
        assert proposal.detected_title == "When police may arrest."

    def test_stored_tag_supported_by_the_text_is_left_alone(self) -> None:
        proposal = propose_repair(_record("35. (1) Any police officer may", "35", "heading"))
        assert (proposal.category, proposal.action) == ("C", "NONE")

    def test_chunk_continuing_the_previous_section_is_correct(self) -> None:
        previous = _record("34. (1) Something.—text of thirty four", "34", "heading", "p")
        continuation = _record("rest of section 34 text\n35. (1) Next section starts here", "34")
        proposal = propose_repair(continuation, previous=previous)
        assert proposal.category == "C"
        assert proposal.pattern == "continuation_of_previous_section"

    def test_heading_contradicting_document_order_goes_to_human_review(self) -> None:
        previous = _record("90. (1) Far later section", "90", "heading", "p")
        proposal = propose_repair(_record(CROSS_REFERENCE_CHUNK, "326"), previous=previous)
        assert (proposal.category, proposal.action) == ("B", "REVIEW")
        assert proposal.pattern == "page_boundary_or_order_conflict"

    def test_several_headings_without_a_known_previous_chunk_need_review(self) -> None:
        text = "tail of 50\n51. (1) First new section\n52. (1) Second new section"
        proposal = propose_repair(_record(text, "326"))
        assert (proposal.category, proposal.action) == ("B", "REVIEW")

    def test_several_headings_with_consistent_neighbours_retag_to_the_first(self) -> None:
        text = "tail of 50\n51. (1) First new section\n52. (1) Second new section"
        previous = _record("50. (1) Earlier", "50", "heading", "p")
        following = _record("53. (1) Later", "53", "heading", "n")
        proposal = propose_repair(_record(text, "326"), previous=previous, following=following)
        assert (proposal.category, proposal.proposed_section) == ("A", "51")
        assert proposal.confidence < 0.99  # a chunk that straddles sections is not 0.99

    def test_no_heading_is_insufficient_evidence(self) -> None:
        assert propose_repair(_record("plain prose only", "326")).category == "D"


class TestNeighbourLinking:
    def test_next_chunk_is_found_through_the_carried_overlap(self) -> None:
        overlap = "the carried overlap text that the chunker repeats at the head of the next chunk"
        first = _record("opening text " * 20 + overlap, "1", cid="a")
        second = _record(overlap + " and then the second chunk continues", "1", cid="b")
        links = link_overlap_neighbours([first, second])
        assert links["a"] == (None, "b")
        assert links["b"] == ("a", None)

    def test_chunks_without_overlap_have_no_known_neighbours(self) -> None:
        links = link_overlap_neighbours(
            [_record("alpha " * 30, "1", cid="a"), _record("omega " * 30, "2", cid="b")]
        )
        assert links["a"] == (None, None)


def test_section_title_index_prefers_printed_titles_and_fills_gaps_from_contents() -> None:
    contents = "\n".join(f"{n}. Contents entry number {n}" for n in range(1, 12))
    body = "20. Printed title.—(1) Body text"
    index = section_title_index([_record(contents, None, cid="toc"), _record(body, "20", cid="b")])
    assert index["20"] == "Printed title."
    assert index["5"] == "Contents entry number 5"


class TestScriptsAreReadOnly:
    @pytest.mark.parametrize("name", READ_ONLY_SCRIPTS)
    def test_no_write_call_exists_in_the_script(self, name: str) -> None:
        source = (SCRIPTS / name).read_text(encoding="utf-8")
        forbidden = r"\.(insert_one|insert_many|update_one|update_many|replace_one|delete_one|delete_many|bulk_write|drop|create_index|find_one_and_update|find_one_and_replace|find_one_and_delete)\("
        assert re.search(forbidden, source) is None
        assert 'add_argument("--apply"' not in source  # no apply mode exists


class TestTrimToSection:
    def test_quotes_from_the_requested_heading_not_from_the_chunk_start(self) -> None:
        from app.rag.section_tag_audit import trim_to_section

        trimmed = trim_to_section(CROSS_REFERENCE_CHUNK, "35")
        assert trimmed.startswith("35. (1) Any police officer")
        assert "326" not in trimmed  # the previous provision's cross-reference list is gone

    def test_stops_at_the_next_heading(self) -> None:
        from app.rag.section_tag_audit import trim_to_section

        text = "tail of 34\n35. (1) First section body.\n36. (1) Next section body."
        assert trim_to_section(text, "35") == "35. (1) First section body.\n"

    def test_text_is_unchanged_when_nothing_to_trim(self) -> None:
        from app.rag.section_tag_audit import trim_to_section

        opening = "35. (1) Starts here and runs on."
        assert trim_to_section(opening, "35") == opening
        assert trim_to_section("no heading at all", "35") == "no heading at all"
        assert trim_to_section(CROSS_REFERENCE_CHUNK, None) == CROSS_REFERENCE_CHUNK


def test_degraded_answer_names_the_requested_section_and_never_the_previous_ones_tail() -> None:
    from app.schemas.common import RetrievedChunk
    from app.services.chat_service import ChatService

    chunk = RetrievedChunk(
        chunk_id="88af693d",
        score=1.0,
        text=CROSS_REFERENCE_CHUNK,
        metadata={
            "act_name": "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
            "section_number": "35",
            "section_number_provenance": "heading",
            "source_document": "BNSS_2023_Official_Gazette.pdf",
            "verification_status": "verified",
        },
    )
    answer = ChatService.__new__(ChatService)._extractive_kb_answer([chunk], "english")
    assert "Section 35" in answer  # the requested provision is the one named
    assert "BNSS_2023_Official_Gazette.pdf" in answer
    assert "(verification status: verified)" in answer
    assert "103, 105, 111" not in answer  # the previous provision's tail cannot appear
    assert "Any police officer may" not in answer  # and no statute text is pasted back
