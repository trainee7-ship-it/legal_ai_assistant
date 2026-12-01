from app.drafting.pdf_matrix_report import (
    PdfMatrixResult,
    classify_foot_gap,
    markdown_report,
    summary,
)


def test_pdf_matrix_summary_and_markdown_are_stable():
    results = [
        PdfMatrixResult("a", "A", "Notice", "a.pdf", 1, 200, "PASS", ()),
        PdfMatrixResult(
            "b",
            "B",
            "Contract",
            "b.pdf",
            1,
            100,
            "REVIEW",
            ({"severity": "warning", "code": "short", "detail": "review"},),
        ),
    ]
    totals = summary(results)
    assert totals["pdf_count"] == 2
    assert totals["page_count"] == 2
    assert totals["status_counts"] == {"PASS": 1, "REVIEW": 1}
    report = markdown_report(results)
    assert "PDF Draft Visual Audit" in report
    assert "`b`" in report


def test_court_bundle_foot_gaps_are_not_false_failures():
    pages = [
        "COURT FILING INDEX CHRONOLOGICAL LIST OF DATES",
        "Court Facts Prayer Verification",
        "Signature Block Petitioner",
        "AFFIDAVIT IN SUPPORT OF THE PLAINT",
    ]
    assert classify_foot_gap("page 1: 48% empty", pages) == "ignore"
    assert classify_foot_gap("page 3: 84% empty", pages) == "ignore"
    assert classify_foot_gap("page 2: 23% empty", pages) == "ignore"
    assert classify_foot_gap("page 2: 28% empty", pages) == "warning"


def test_classify_foot_gap_ignores_hindi_signature_before_supporting_affidavit() -> None:
    pages = ["हस्ताक्षर स्थान: नई दिल्ली", "याचिका के समर्थन में शपथपत्र"]

    assert classify_foot_gap("page 1: 84% empty", pages) == "ignore"
