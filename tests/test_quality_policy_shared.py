from pathlib import Path

import pytest

from app.drafting.export import ExportOptions, PdfDraftExporter, layout_for
from app.drafting.quality_policy import (
    PUBLIC_LABELS,
    canonical_text,
    clean_generated_sections,
    contains_value,
    critical_missing,
    reference_findings,
    remove_duplicate_supplemental_fields,
    review_metadata,
)
from app.drafting.templates import get_template, list_templates
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES
from app.drafting.workflow_policy import remove_repeated_paragraphs


@pytest.mark.parametrize("language", sorted(SUPPORTED_WORKFLOW_LANGUAGES))
def test_every_catalogue_template_has_review_metadata_in_every_language(language):
    for template in list_templates():
        review = review_metadata(template, {}, {}, language, [])
        assert review["review_status"] == "pending"
        assert set(template.required_field_keys()) <= set(review["critical_missing_fields"])
        assert review["native_review_status"] == "pending"
        assert len(template.all_fields()) == len({field.key for field in template.all_fields()})


def test_native_digits_match_and_do_not_match_different_amount_or_name():
    assert canonical_text("৯০,০০০") == "90000"
    assert contains_value("رقم ٣٠٬٠٠٠", "30000")
    assert contains_value("মোবাইল ৯০০০০০০০০৩", "9000000003")
    assert not contains_value("Ramesh owes 1000", "Ram")
    assert not contains_value("Ramesh owes 1000", "100")
    assert contains_value("Date: 9 November 2026", "2026-11-09")


def test_template_hints_do_not_verify_a_statutory_claim():
    findings = reference_findings(
        {"Governing Law and Jurisdiction": "Registration Act, 1908 does not require registration."}
    )
    assert findings[0]["category"] == "unverified_legal_reference"
    assert findings[0]["severity"] == "critical"
    assert reference_findings(
        {"Legal Position": "Section 138 applies."}, "Section 173, verified source"
    )


def test_generation_removes_ungrounded_law_and_invented_signing_ownership():
    template = get_template("rent_agreement")
    sections = {
        "Parties": "Made on 10 October 2026 by A and B.",
        "Recitals": "A is the owner.",
        "Governing Law and Jurisdiction": "Registration is not mandatory.",
    }
    clean = clean_generated_sections(
        sections,
        {"rented_premises_address": "12 Sample Street"},
        "english",
        "None retrieved.",
        template,
        "10 October 2026",
    )
    assert "10 October 2026" not in clean["Parties"]
    assert "owner" not in clean["Recitals"]
    assert clean["Governing Law and Jurisdiction"] == PUBLIC_LABELS["legal_confirmation"]


def test_law_boilerplate_cannot_hide_inside_a_factual_clause():
    template = get_template("rent_agreement")
    source = "Either party may give 30 days notice."
    clean = clean_generated_sections(
        {
            "Term and Termination": source
            + "\n\nRegistration Act, 1908 makes registration unnecessary."
        },
        {"terms": source},
        "english",
        "None retrieved.",
        template,
    )
    assert clean["Term and Termination"] == source


def test_law_cleanup_retains_identity_in_the_same_sentence():
    template = get_template("rti_application")
    fields = {"applicant_name": "Sample Person", "applicant_address": "12 Sample Road"}
    clean = clean_generated_sections(
        {"Applicant Details": "Sample Person, 12 Sample Road, applies under the RTI Act, 2005."},
        fields,
        "english",
        "None retrieved.",
        template,
    )
    assert "Sample Person" in clean["Applicant Details"]
    assert "12 Sample Road" in clean["Applicant Details"]
    assert "Act" not in clean["Applicant Details"]


def test_intake_adds_relevant_questions_and_does_not_require_irrelevant_optionals():
    rent = get_template("rent_agreement")
    fields = {key: "supplied" for key in rent.required_field_keys()}
    assert {"execution_date", "payment_status", "ownership_basis"} <= set(
        critical_missing(rent, fields)
    )
    assert "payment_status" in critical_missing(
        rent, {**fields, "payment_status": "not yet confirmed"}
    )
    resignation = get_template("resignation_letter")
    assert "employer_name" in resignation.field_keys()
    rti = get_template("rti_application")
    assert critical_missing(rti, {key: "supplied" for key in rti.required_field_keys()}) == []


def test_duplicate_narrative_removed_across_sections_but_signatures_kept():
    prose = "The applicant describes the same incident and asks for the specified remedy without any additional factual allegations."
    result = remove_repeated_paragraphs(
        {
            "Facts of the Case": prose,
            "Introduction": prose + "\n\nAnother distinct introductory point.",
            "Signature": "A\n12 Shared Street",
            "Signatures": "A\n12 Shared Street",
        }
    )
    assert result["Introduction"] == "Another distinct introductory point."
    assert result["Signature"] == result["Signatures"]


def test_layout_profiles_all_use_the_fixed_high_court_size_and_margins():
    court = layout_for(ExportOptions(layout_profile="court"))
    letter = layout_for(ExportOptions(layout_profile="letter"))
    # Type size and margins are the High Court values (_LAYOUT) for every
    # profile -- never enlarged or widened to make a document fill more pages.
    assert court["body"] == letter["body"] == 14
    assert court["margin_h"] == letter["margin_h"] == 4 / 2.54
    assert court["margin_v"] == letter["margin_v"] == 2 / 2.54


def test_review_pending_status_is_not_printed_on_documents(tmp_path: Path):
    import pymupdf

    path = tmp_path / "pending.pdf"
    PdfDraftExporter().export(
        "Sample letter",
        {"Request": "Please acknowledge this request.", "Signature": "Sample person"},
        path,
        options=ExportOptions(
            layout_profile="letter",
            review_pending=True,
            review_label="Review pending",
            include_header_footer=False,
        ),
    )
    with pymupdf.open(path) as document:
        assert len(document) == 1
        # Review state belongs in the application, not on the document face
        # (ExportOptions.show_review_status is off by default).
        assert document[0].get_text().count("Review pending") == 0


def test_changed_source_value_is_critical():
    template = get_template("resignation_letter")
    fields = {"applicant_name": "Ali Khan", "applicant_mobile": "9000000004"}
    review = review_metadata(template, {"Request": "Alia Khan, 9000000005"}, fields, "english", [])
    assert {
        item["field"]
        for item in review["review_findings"]
        if item["category"] == "source_value_changed"
    } == set(fields)


def test_provider_fallback_always_requires_review():
    template = get_template("rti_application")
    fields = {key: "Sample" for key in template.required_field_keys()}
    review = review_metadata(
        template, {"Request": "Sample"}, fields, "english", [], "deterministic"
    )
    assert review["review_status"] == "pending"
    assert any(item["category"] == "generation_degraded" for item in review["review_findings"])


def test_identity_particulars_are_not_repeated_at_end_of_request():
    template = get_template("rti_application")
    fields = {"applicant_address": "12 Sample Road"}
    sections = {
        "Applicant Details": "Sample Person\n12 Sample Road",
        "Request": "Please provide the listed records.\n\nApplicant Address: 12 Sample Road.",
    }
    cleaned = remove_duplicate_supplemental_fields(sections, template, fields, "english")
    assert cleaned["Request"] == "Please provide the listed records."
