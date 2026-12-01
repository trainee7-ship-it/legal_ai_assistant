import pytest

from app.drafting.export import (
    ExportOptions,
    PdfDraftExporter,
    letter_body_items,
    profile_for_template,
)
from app.drafting.heading_translations import translated_heading
from app.drafting.templates import get_template, list_templates
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES


def test_forum_controls_layout_instead_of_one_complaint_layout():
    assert profile_for_template(get_template("police_complaint")) == "letter"
    assert profile_for_template(get_template("consumer_complaint")) == "court"
    assert profile_for_template(get_template("rti_application")) == "letter"
    assert profile_for_template(get_template("rent_agreement")) == "agreement"
    for template in list_templates():
        assert profile_for_template(template) in {"letter", "court", "agreement", "instrument"}


@pytest.mark.parametrize("language", sorted(SUPPORTED_WORKFLOW_LANGUAGES))
def test_administrative_flow_retains_content_and_separates_salutation(language):
    sections = {
        "To": "Office",
        "Subject": "Request",
        "Applicant Details": "Applicant identity",
        "Request": "Sir/Madam,\n\nPlease provide the listed records.",
        "Facts of the Case": "First event.\n\n2. Second event.",
        "Signature": "Applicant",
        "Enclosures": "Receipt",
    }
    items = letter_body_items(sections, language)
    assert items[0] == ("Salutation", "Sir/Madam,")
    assert dict(items)["Facts of the Case"] == "1. First event.\n\n2. Second event."
    assert dict(items)["Request"] == "Please provide the listed records."
    assert all(key not in {"To", "Subject", "Signature", "Enclosures"} for key, _ in items)


def test_application_pdf_reading_order_and_enclosures_after_signature(tmp_path):
    import pymupdf

    path = tmp_path / "application.pdf"
    sections = {
        "To": "Demo authority",
        "Subject": "Demo purpose",
        "Applicant Details": "Demo identity",
        "Facts of the Case": "First event.\n\nSecond event.",
        "Request": "Sir/Madam,\n\nDemo relief.",
        "Signature": "Demo signature",
        "Enclosures": "Demo receipt",
    }
    PdfDraftExporter().export(
        "Application",
        sections,
        path,
        options=ExportOptions(
            layout_profile="letter", flowing_letter=True, generated_on="10 October 2026"
        ),
    )
    with pymupdf.open(path) as document:
        text = "\n".join(page.get_text() for page in document)
    positions = [
        text.index(value)
        for value in (
            "Demo authority",
            "10 October 2026",
            "Demo purpose",
            "Sir/Madam",
            "Demo identity",
            "First event",
            "Demo relief",
            "Demo signature",
            "Demo receipt",
        )
    ]
    assert positions == sorted(positions)
    assert "2. Second event" in text
    assert "Applicant Details" not in text


def test_hindi_enclosures_use_the_shared_native_heading():
    assert translated_heading("Enclosures", "hindi") == "संलग्नक"


def test_fact_numbering_preserves_dates_references_and_structural_introductions():
    text = "Particulars:\nStation: Demo\n\nThe events are as follows:\n\n42. Existing referenced paragraph.\n\n1.09.2026 was the date of the event."
    items = dict(letter_body_items({"Facts of the Case": text}, "english"))
    assert items["Facts of the Case"].startswith("Particulars:")
    assert "42. Existing referenced paragraph." in items["Facts of the Case"]
    assert "43. 1.09.2026 was the date of the event." in items["Facts of the Case"]
