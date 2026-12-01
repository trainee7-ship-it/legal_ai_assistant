from app.rag.chunk_quality import assess_chunking


def test_complete_act_has_no_issues() -> None:
    quality = assess_chunking([str(n) for n in range(1, 120)] + ["13A", "21B"])
    assert quality.ok
    assert quality.max_section == 120 or quality.max_section == 119
    assert quality.missing_sections == []


def test_sections_merged_into_a_neighbour_are_reported() -> None:
    # What happened to BNSS: ~86 of 531 section headings were not recognised.
    present = [str(n) for n in range(1, 120) if n % 3]
    quality = assess_chunking(present)
    assert not quality.ok
    assert any("have no chunk of their own" in issue for issue in quality.issues)
    assert quality.missing_sections[:3] == [3, 6, 9]


def test_mostly_untagged_document_is_reported() -> None:
    quality = assess_chunking(["1", "2"] + [None] * 18)
    assert any("carry no section number" in issue for issue in quality.issues)


def test_a_stray_year_does_not_stretch_the_expected_range() -> None:
    # RERA once had a chunk tagged "2014" (a year), which made 1..2014 look 98% missing.
    quality = assess_chunking([str(n) for n in range(1, 91)] + ["2014"])
    assert quality.ok
    assert quality.max_section == 90


def test_small_documents_are_not_gap_checked() -> None:
    assert assess_chunking(["1", "5", "9"]).ok
