from app.drafting.field_extraction import DraftFieldExtractor
from app.drafting.templates import get_template


def test_custody_facts_do_not_stop_at_petitioner_is_inside_prose() -> None:
    template = get_template("child_custody_petition")
    assert template is not None
    facts = (
        "The petitioner is the biological mother of the minor child and has been "
        "actively involved in the child's daily care, education, health, and emotional "
        "development. The petitioner has a stable residence. The petitioner is also "
        "willing to facilitate reasonable visitation with the respondent."
    )
    form = (
        "1. Petitioner (Parent/Guardian) Name: Priya Sharma\n"
        f"2. Facts Showing the Child's Best Interests (in your own words): {facts}\n"
        "3. Respondent (Other Parent/Guardian) Name: Rahul Sharma"
    )
    result = DraftFieldExtractor()._extract_by_label_prefix(form, template, "english")
    assert result["facts"] == facts
    assert result["applicant_name"] == "Priya Sharma"
    assert result["respondent_name"] == "Rahul Sharma"


def test_pdf_preserves_numbered_text_and_uses_distinct_bold_headings(tmp_path) -> None:
    import pymupdf

    from app.drafting.export import PdfDraftExporter

    sections = {
        "Facts of the Case": "1. The petitioner provides daily care.\n\n2. The child attends school.",
        "Prayer": "a) Determine the custody arrangement.\n\nb) Determine visitation.",
    }
    path = tmp_path / "readable.pdf"
    PdfDraftExporter().export("Child Custody Petition", sections, path)
    document = pymupdf.open(path)
    text = " ".join(" ".join(page.get_text() for page in document).split())
    assert "1. The petitioner provides daily care." in text
    assert "2. The child attends school." in text
    spans = [
        span
        for page in document
        for block in page.get_text("dict")["blocks"]
        if "lines" in block
        for line in block["lines"]
        for span in line["spans"]
    ]
    heading = next(span for span in spans if span["text"] == "Facts of the Case")
    assert heading["flags"] & 16, "section headings must actually render bold in PDF"
