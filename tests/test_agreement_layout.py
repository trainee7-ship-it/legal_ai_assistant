import re

import pytest

from app.drafting.agreement_layout import overview, prepare_agreement, traditional_clause_text
from app.drafting.export import _LAYOUT, ExportOptions, PdfDraftExporter, layout_for
from app.drafting.templates import get_template
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES


@pytest.mark.parametrize("language", sorted(SUPPORTED_WORKFLOW_LANGUAGES))
def test_numbering_is_continuous_and_dates_are_localized_for_every_language(language):
    template = get_template("rent_agreement")
    fields = {"tenancy_start_date": "2026-11-01", "monthly_rent_amount": "15000"}
    sections = {
        "Terms and Conditions": "1. Rent 15000.\n\nTenancy Start Date: 2026-11-01.",
        "Term and Termination": "1. Commences 2026-11-01.\n\n2. Either party may terminate on notice.",
    }
    formatted = prepare_agreement(template, fields, sections, language)
    body = "\n\n".join(formatted.values())
    assert re.findall(r"(?m)^(\d+)\.", body) == ["1", "2", "3"]
    assert "2026-11-01" not in body
    assert prepare_agreement(template, fields, formatted, language) == formatted


def test_overview_uses_only_supplied_details():
    rows = overview(
        get_template("rent_agreement"),
        {"party_a_name": "Sample Person", "monthly_rent_amount": "15000"},
        "english",
    )
    assert [value for _, value in rows] == ["Sample Person", "15000"]


def test_traditional_clauses_keep_facts_without_report_captions():
    text = "1. Monthly Rent: The Tenant shall pay INR 15,000.\n\n2. Termination: Either party may give 30 days notice."
    result = traditional_clause_text(text, "english")
    assert (
        result
        == "1. That the Tenant shall pay INR 15,000.\n\n2. That either party may give 30 days notice."
    )
    assert traditional_clause_text(result, "english") == result


def test_termination_caption_outranks_incidental_rent_or_deposit_amount() -> None:
    template = get_template("rent_agreement")
    fields = {
        "monthly_rent_amount": "45000",
        "security_deposit_amount": "90000",
        "term_duration": "Eleven months",
    }
    sections = {
        "Term and Termination": (
            "Either party may terminate on thirty days notice while rent 45000 remains payable.\n\n"
            "On handover, deposit 90000 shall be reconciled."
        )
    }
    formatted = prepare_agreement(template, fields, sections, "english")["Term and Termination"]
    assert "1. Termination:" in formatted
    assert "2. Termination:" in formatted
    assert "Monthly Rent:" not in formatted
    assert "Security Deposit:" not in formatted


def test_premises_description_is_not_mislabeled_as_utilities() -> None:
    template = get_template("rent_agreement")
    address = "Flat 7B, Sample Residency, Delhi"
    formatted = prepare_agreement(
        template,
        {"rented_premises_address": address},
        {"Terms and Conditions": f"The rented premises at {address} has electricity meter 88210."},
        "english",
    )["Terms and Conditions"]
    assert "Rented Premises:" in formatted
    assert "Utilities:" not in formatted


def test_formal_reference_style_omits_summary_table_and_separates_parties(tmp_path):
    import pymupdf

    path = tmp_path / "formal.pdf"
    options = ExportOptions(
        layout_profile="agreement", overview_rows=(("Dashboard field", "Private value"),)
    )
    sections = {
        "Parties": "This agreement is between:\n\nSample A\n\nAND\n\nSample B",
        "Signatures": "Signature: __________",
    }
    PdfDraftExporter().export("Rent Agreement", sections, path, options=options)
    with pymupdf.open(path) as document:
        text = "\n".join(page.get_text() for page in document)
        assert "BETWEEN" in text
        assert "Dashboard field" not in text
        assert "Sample A" in text and "Sample B" in text


@pytest.mark.parametrize(
    "language",
    ["hindi", "marathi", "bengali", "tamil", "telugu", "kannada", "malayalam", "assamese"],
)
def test_native_script_receives_more_breathing_room(language):
    native = layout_for(ExportOptions(layout_profile="letter"), language)
    english = layout_for(ExportOptions(layout_profile="letter"), "english")
    # Native scripts get a little more paragraph spacing, but NEVER a bigger
    # font or wider margin: size and margins are the fixed High Court values.
    assert native["body"] == english["body"] == _LAYOUT["body"]
    assert native["margin_h"] == english["margin_h"] == _LAYOUT["margin_h"]
    assert native["para_gap"] > english["para_gap"]


def test_pdf_review_status_is_not_a_repeating_banner_and_pages_grow_with_content(tmp_path):
    import pymupdf

    exporter = PdfDraftExporter()
    options = ExportOptions(
        layout_profile="agreement", review_pending=True, review_label="Review pending"
    )
    short = tmp_path / "short.pdf"
    long = tmp_path / "long.pdf"
    exporter.export(
        "Agreement", {"Terms and Conditions": "1. A short supplied clause."}, short, options=options
    )
    paragraphs = [
        f"{n}. " + "The parties agree to the supplied terms for this item. " * 8
        for n in range(1, 61)
    ]
    exporter.export(
        "Agreement", {"Terms and Conditions": "\n\n".join(paragraphs)}, long, options=options
    )
    with pymupdf.open(short) as a, pymupdf.open(long) as b:
        assert len(a) == 1
        assert len(b) > 3
        # Paragraph 60 may begin on the penultimate page and finish on the last.
        assert "60." in "".join(page.get_text() for page in list(b)[-2:])
        # Review state lives in the application (ExportOptions.show_review_status
        # is off by default), so it is never printed on any page of the document.
        assert all("Review pending" not in page.get_text() for page in b)
