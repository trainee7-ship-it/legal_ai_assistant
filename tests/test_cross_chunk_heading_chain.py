"""Cross-chunk chain detection for sentence-shaped section headings."""

from app.rag.section_tag_audit import (
    confirm_cross_chunk_headings,
    sentence_heading_candidates,
)


def test_isolated_provision_bracketed_by_recognised_headings_is_confirmed() -> None:
    assert confirm_cross_chunk_headings({147}, {145, 146, 148, 149}) == {147}


def test_gap_of_two_is_tolerated_on_each_side() -> None:
    assert confirm_cross_chunk_headings({147}, {145, 149}) == {147}


def test_consecutive_run_confirmed_only_when_both_ends_anchored() -> None:
    known = {88, 93}
    assert confirm_cross_chunk_headings({89, 90, 91, 92}, known) == {89, 90, 91, 92}
    assert confirm_cross_chunk_headings({89, 90, 91, 92}, {88}) == set()
    assert confirm_cross_chunk_headings({89, 90, 91, 92}, {93}) == set()


def test_one_sided_evidence_is_rejected() -> None:
    assert confirm_cross_chunk_headings({147}, {145, 146}) == set()
    assert confirm_cross_chunk_headings({147}, {148, 149}) == set()


def test_numbered_list_item_with_no_neighbouring_sections_is_rejected() -> None:
    # "1. The accused ..." / "2. The officer ..." inside one provision, far from any run.
    assert confirm_cross_chunk_headings({1, 2}, {35, 36, 37}) == set()


def test_number_that_is_already_a_recognised_heading_is_never_a_candidate() -> None:
    # a list item "3." inside section 4 must not displace the real section 3
    assert confirm_cross_chunk_headings({3}, {2, 3, 4}) == set()


def test_run_with_a_large_hole_is_split_and_each_part_needs_anchors() -> None:
    assert confirm_cross_chunk_headings({10, 30}, {9, 11, 40}) == {10}


def test_candidates_exclude_footnotes_cross_references_and_prose() -> None:
    text = (
        "147. A warrant of arrest may be executed at any place in India.\n"
        "Ins. by Act 22 of 2023, s. 5.\n"
        "12. Ins. by Act 22 of 2023, s. 5.\n"
        "under section 35. The Court shall act.\n"
        "as mentioned in section 79. The Court shall act.\n"
    )
    assert set(sentence_heading_candidates(text)) == {147}


def test_candidates_ignore_lowercase_continuations_and_tables() -> None:
    text = "5. the accused shall appear\n| 6. | The officer |\n  7 The officer\n"
    assert sentence_heading_candidates(text) == {}


def test_candidates_skip_lettered_sections_and_ocr_noise() -> None:
    text = "35A. A person may apply.\nXX. The accused.\n99999. The accused.\n"
    assert sentence_heading_candidates(text) == {}


def test_strong_headings_are_not_reported_as_candidates() -> None:
    text = "35. When police may arrest without warrant.--(1) Any police officer may\n"
    assert sentence_heading_candidates(text) == {}


def test_trim_reaches_an_isolated_sentence_shaped_heading() -> None:
    from app.rag.section_tag_audit import trim_to_section

    text = (
        "tail of the previous provision (e) A is accused of murder.\n"
        "238. No error in stating either the offence or the particulars shall be regarded.\n"
        "239. When an accused is charged with several offences together.\n"
    )
    trimmed = trim_to_section(text, "238")
    assert trimmed.startswith("238. No error")
    assert "239." not in trimmed
    assert "previous provision" not in trimmed


def test_trim_leaves_text_alone_without_a_matching_line() -> None:
    from app.rag.section_tag_audit import trim_to_section

    text = "some prose with no heading for this number\nIns. by Act 3 of 2023.\n"
    assert trim_to_section(text, "238") == text
    assert trim_to_section(text, "35A") == text


def test_trim_ignores_footnote_lines_that_start_with_the_number() -> None:
    from app.rag.section_tag_audit import trim_to_section

    text = "body of the prior provision.\n238. Ins. by Act 22 of 2023, s. 5.\n"
    assert trim_to_section(text, "238") == text


def test_trim_drops_front_matter_before_the_first_section() -> None:
    from app.rag.section_tag_audit import trim_to_section

    text = (
        "vlk/kkj.k EXTRAORDINARY\nPART II \u2014 Section 1\nxxxGIDHxxx\nCHAPTER I\nPRELIMINARY\n"
        "1. (1) This Act may be called the Bharatiya Nagarik Suraksha Sanhita, 2023.\n"
        "2. (1) In this Sanhita, unless the context otherwise requires,\u2014\n"
    )
    trimmed = trim_to_section(text, "1")
    assert trimmed.startswith("1. (1) This Act may be called")
    assert "GIDH" not in trimmed and "2. (1)" not in trimmed
