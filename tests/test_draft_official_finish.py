"""Finish-quality rules for generated drafts: language gate, dates, signature role, plain text."""

from app.drafting.engine import _strip_markdown_emphasis
from app.drafting.fallback_phrases import closing_designator
from app.drafting.language_quality import audit_language_quality, supplied_value_words
from app.drafting.localized_dates import localize_english_dates
from app.drafting.templates import get_template

_HINDI_NOTICE = (
    "महोदय, मैं 12 Park Street, Kolkata का निवासी हूँ। मैंने जून माह में आपको ऋण दिया था। उसके पुनर्भुगतान के रूप में आपने मुझे चेक दिया, "
    "जो State Bank of India पर आहरित था। बैंक ने चेक अपर्याप्त निधि (Funds insufficient) के कारण "
    "लौटा दिया। मैंने कई बार आपसे संपर्क किया परंतु भुगतान नहीं हुआ। अतः यह नोटिस भेजा जा रहा है।"
)


def test_user_supplied_bank_name_and_reason_do_not_trip_the_english_leak_gate():
    assert any(
        finding.code == "english_prose_leak"
        for finding in audit_language_quality(_HINDI_NOTICE, "hindi")
    )
    protected = supplied_value_words(
        ["State Bank of India", "Funds insufficient", "12 Park Street, Kolkata 700016"]
    )
    assert audit_language_quality(_HINDI_NOTICE, "hindi", protected) == ()


def test_long_supplied_prose_is_not_protected_so_it_cannot_be_copied_through():
    story = "I gave the cheque to him in repayment of a loan and the bank returned it unpaid later"
    assert supplied_value_words([story]) == frozenset()
    english_body = (
        "महोदय, नोटिस। I gave the cheque to him in repayment of a loan and the bank "
        "returned it unpaid later. धन्यवाद, आपका विश्वासी, आवेदक।"
    )
    assert audit_language_quality(english_body, "hindi", supplied_value_words([story]))


def test_english_month_dates_are_localized_only_when_unambiguous():
    assert localize_english_dates("चेक 05 September 2026 का था", "hindi") == "चेक 5 सितंबर 2026 का था"
    assert localize_english_dates("on 05 September 2026", "english") == "on 05 September 2026"
    assert localize_english_dates("3/4/2026 and 31 February 2026", "hindi") == (
        "3/4/2026 and 31 February 2026"
    )


def test_notice_and_complaint_signatory_is_not_called_petitioner():
    assert closing_designator("Notice", "english") == "Sender"
    assert closing_designator("Complaint", "english") == "Complainant"
    assert closing_designator("Notice", "hindi") == "प्रेषक"
    assert closing_designator("Complaint", "hindi") == "शिकायतकर्ता"


def test_application_subjects_do_not_truncate_the_body_into_a_heading():
    from app.drafting.engine import LegalDraftEngine

    engine = object.__new__(LegalDraftEngine)
    fields = {"information_sought": "Please supply copies of the road repair work order."}
    assert engine._subject_line_text(get_template("rti_application"), fields) == (
        "Application for access to records under the Right to Information Act, 2005"
    )
    assert engine._subject_line_text(get_template("resignation_letter"), fields) == (
        "Notice of resignation"
    )


def test_consumer_notice_makes_one_direct_demand_without_a_court_prayer():
    from app.drafting.content_completeness import restore_source_anchor_sentences
    from app.drafting.engine import LegalDraftEngine
    from app.drafting.field_label_translations import localized_field_label
    from app.drafting.quality_policy import remove_duplicate_supplemental_fields

    engine = object.__new__(LegalDraftEngine)
    relief = "Please replace the kettle or refund INR 2,400 within 15 days of receipt."
    fields = {"expected_relief": relief}
    prayer = engine._prayer_block(fields, "english", non_compliance=None, category="Notice")
    assert prayer == relief
    template = get_template("consumer_notice")
    restored, missing = restore_source_anchor_sentences(template, fields, {"Prayer": prayer})
    assert restored == {"Prayer": relief}
    assert not missing
    field = next(field for field in template.all_fields() if field.key == "expected_relief")
    label = localized_field_label(template.draft_id, field, "english")
    facts = "The kettle stopped heating after delivery."
    sections = {"Facts of the Case": f"{facts}\n\n{label}: {relief}", "Prayer": prayer}
    assert remove_duplicate_supplemental_fields(sections, template, fields, "english") == {
        "Facts of the Case": facts,
        "Prayer": relief,
    }


def test_rental_duration_is_a_clause_and_does_not_repeat_a_supplied_term():
    from app.drafting.engine import LegalDraftEngine

    engine = object.__new__(LegalDraftEngine)
    template = get_template("rent_agreement")
    fields = {"term_duration": "11 months", "tenancy_start_date": "2026-12-01"}
    sections = engine._deterministic_contract_sections(template, fields)
    assert "The tenancy shall continue for 11 months." in sections["Term and Termination"]
    supplied = dict(fields, terms="The tenancy will terminate after 11 months.")
    sections = engine._deterministic_contract_sections(template, supplied)
    assert sections["Term and Termination"].count("11 months") == 1


def test_markdown_decoration_is_stripped_but_numbering_is_kept():
    assert _strip_markdown_emphasis("   - **Hello** world") == "   Hello world"
    assert _strip_markdown_emphasis("1. That the facts") == "1. That the facts"
    assert _strip_markdown_emphasis("(a) the relief") == "(a) the relief"


def test_a_supplied_multi_word_value_run_together_by_the_model_is_restored():
    from app.drafting.engine import LegalDraftEngine
    from app.drafting.templates import get_template

    sections = {"Facts of the Case": "चेक StateBankofIndia पर आहरित था और tobe नहीं बदला।"}
    LegalDraftEngine._normalize_rendered_semantics(
        sections,
        get_template("cheque_bounce_notice"),
        {"bank_name": "State Bank of India", "note": "to be"},
        "hindi",
    )
    assert sections["Facts of the Case"] == "चेक State Bank of India पर आहरित था और tobe नहीं बदला।"


def test_flowing_letter_opens_with_the_sender_block_above_the_addressee():
    from app.drafting.export import ExportOptions, PdfDraftExporter, layout_for

    sections = {
        "Recipient": "Sunil Agarwal\nHowrah",
        "Subject": "Notice",
        "Sender Details": "Rakesh Mehta\n12 Park Street",
        "Introduction": "Sir,",
        "Facts of the Case": "I state the facts.",
        "Signature Block": "Place: Kolkata\nYours faithfully,\n(Rakesh Mehta)",
    }
    options = ExportOptions(flowing_letter=True)
    html = PdfDraftExporter()._build_html(
        "Notice", sections, layout_for(options), "english", options
    )
    assert html.index("12 Park Street") < html.index("Sunil Agarwal")
    assert html.count("12 Park Street") == 1


def test_addressee_already_opened_by_the_model_is_not_given_a_second_opener():
    from app.drafting.export import recipient_block

    assert recipient_block("सेवा में,\nश्री क", "hindi") == "सेवा में,\nश्री क"
    assert recipient_block("To,\nThe Manager", "english") == "To,\nThe Manager"
    assert recipient_block("श्री क\nहावड़ा", "hindi") == "प्रति,\nश्री क\nहावड़ा"


def test_bare_english_month_before_native_prose_is_localized_but_english_words_are_not():
    assert localize_english_dates("जून June माह में", "hindi") == "जून जून माह में"
    assert localize_english_dates("May I request this", "hindi") == "May I request this"
    assert localize_english_dates("मई May माह", "hindi") == "मई मई माह"


def test_every_supported_language_has_a_notice_and_complaint_signatory_label():
    for language in (
        "tamil",
        "telugu",
        "kannada",
        "bengali",
        "malayalam",
        "marathi",
        "gujarati",
        "punjabi",
        "odia",
        "urdu",
    ):
        assert closing_designator("Notice", language)
        assert closing_designator("Complaint", language)
        assert closing_designator("Notice", language) != closing_designator("Application", language)


def test_rupee_amounts_use_indian_grouping_without_touching_identifiers():
    from app.drafting.export import format_indian_amounts

    assert format_indian_amounts("Rs. 15000 per month") == "Rs.\u00a015,000 per month"
    assert format_indian_amounts("Rs. 30000 (Rupees Thirty Thousand only)") == (
        "Rs.\u00a030,000/- (Rupees Thirty Thousand only)"
    )
    assert format_indian_amounts("45000 रुपये") == "45,000 रुपये"
    assert format_indian_amounts("Rs. 2,50,000") == "Rs. 2,50,000"
    assert format_indian_amounts("Monthly Rent (Rs.): 15000") == "Monthly Rent (Rs.): 15,000"
    assert format_indian_amounts("cheque no. 004512 dated 2026") == "cheque no. 004512 dated 2026"


def test_each_list_item_is_its_own_paragraph_so_the_indent_is_uniform():
    from app.drafting.export import PdfDraftExporter, _paragraph_blocks

    assert _paragraph_blocks("1. first\n2. second") == ["1. first", "2. second"]
    assert _paragraph_blocks("Enclosed:\n1. a\n2. b") == ["Enclosed:", "1. a", "2. b"]
    assert _paragraph_blocks("Place: Jaipur\nDate: today") == ["Place: Jaipur\nDate: today"]
    html = "".join(PdfDraftExporter._paragraph_html("1. first\n2. second"))
    assert html.count("class='numbered-paragraph'") == 2


def test_a_long_subject_is_cut_at_a_word_and_keeps_its_ellipsis_after_a_citation():
    from app.drafting.advocate_register import append_citation
    from app.drafting.engine import _shorten_subject

    long_subject = (
        "Certified copies of road repair sanction orders, contractor agreements, amounts paid and "
        "completion reports for Sample Road between 1 April 2026 and 30 September 2026"
    )
    short = _shorten_subject(long_subject)
    assert len(short) <= 111 and short.endswith("\u2026") and " " not in short[-2:]
    assert append_citation(short, "english", ["Section 6(1)"], []).startswith(short)
    assert _shorten_subject("Short subject.") == "Short subject."


def test_contract_pdf_has_two_blank_witness_lines_in_english_and_hindi():
    from app.drafting.export import ExportOptions, PdfDraftExporter, layout_for

    sections = {
        "Parties": "A\n\nB",
        "Terms and Conditions": "1. That the terms apply.",
        "Signatures": "Signed on the date above.\n\nLandlord\n\nTenant",
    }
    options = ExportOptions(layout_profile="agreement")
    for language, label in (("english", "WITNESSES:"), ("hindi", "साक्षी:")):
        html = PdfDraftExporter()._build_html(
            "Agreement", sections, layout_for(options, language), language, options
        )
        assert label in html and "2. " in html
    plain = PdfDraftExporter()._build_html(
        "Notice", {"Facts of the Case": "x"}, layout_for(options), "english", options
    )
    assert "witness-block'" not in plain.split("</style>")[1]


def test_engine_export_renders_flowing_templates_as_letters_not_headed_forms(tmp_path, monkeypatch):
    import asyncio

    import pymupdf

    from app.core.config import settings
    from app.drafting.engine import LegalDraftEngine
    from app.drafting.export import ExportOptions

    sections = {
        "Recipient": "The Station House Officer,\nSample Police Station",
        "Subject": "Complaint regarding theft of a mobile phone",
        "Complainant Details": "I, Aarav Sharma, residing at 12 Sample Road, do hereby state as under:-",
        "Introduction": "Respected Sir/Madam,\nI am writing this complaint.",
        "Facts of the Case": "On 8 October 2026 I was at the bus stop.",
        "Request": "It is therefore requested that you register the complaint.",
        "Verification": "Verified that the contents are true.",
        "Signature Block": "Place: Jaipur\nDate: 28 October 2026\n\nYours faithfully,\n(Aarav Sharma)",
    }
    draft = {
        "_id": "d1",
        "draft_type": "police_complaint",
        "template_name": "Police Complaint",
        "language": "english",
        "sections": sections,
        "fields": {"applicant_name": "Aarav Sharma"},
        "lifecycle_state": "approved",
        "status": "draft",
    }

    class NoVersions:
        async def latest_for_draft(self, _draft_id):
            raise RuntimeError("MongoDB client is not connected")

    async def fake_require(self, draft_id):
        return draft

    async def fake_catalogue(self, template, language):
        return None

    monkeypatch.setattr(LegalDraftEngine, "_require_draft", fake_require)
    monkeypatch.setattr(LegalDraftEngine, "_require_localized_catalogue", fake_catalogue)
    monkeypatch.setattr(settings, "draft_output_dir", tmp_path)
    engine = LegalDraftEngine()
    engine.versions = NoVersions()
    path = asyncio.run(engine.export("d1", "pdf", ExportOptions()))
    with pymupdf.open(path) as document:
        text = "".join(page.get_text() for page in document)
    for form_label in ("Signature Block", "Recipient", "Complainant Details", "Introduction"):
        assert form_label not in text
    assert "Subject:" in text


def test_salutation_has_one_standard_form():
    from app.drafting.export import normalize_salutation

    assert normalize_salutation("महोदय / महोदया,") == "महोदय,"
    assert normalize_salutation("महोदय/महोदया") == "महोदय"
    assert normalize_salutation("Sir/Madam,") == "Sir/Madam,"


def test_a_bare_contact_block_moves_to_the_top_but_a_sworn_opening_stays_in_the_body():
    from app.drafting.export import split_sender_block

    contact, rest = split_sender_block(
        {"To": "x", "Applicant Details": "आरव शर्मा\nमोबाइल: 9000000004", "Request": "r"}
    )
    assert contact.startswith("आरव शर्मा") and "Applicant Details" not in rest
    sworn = {"Applicant Details": "मैं, आरव शर्मा, निवासी जयपुर, निम्नानुसार कथन करता हूँ:-"}
    assert split_sender_block(sworn) == ("", sworn)


def test_parties_open_with_the_agreement_line_then_between_then_both_parties():
    from app.drafting.export import ExportOptions, PdfDraftExporter, layout_for

    sections = {
        "Parties": "AARAV MEHTA, residing at Jaipur (hereinafter the LANDLORD)\n\nAND\n\n"
        "NEHA SHARMA, residing at Jaipur (hereinafter the TENANT)",
        "Terms and Conditions": "1. That the terms apply.",
        "Signatures": "Signed.\n\nLandlord\n\nTenant",
    }
    options = ExportOptions(layout_profile="agreement")
    html = PdfDraftExporter()._build_html(
        "Rent Agreement", sections, layout_for(options), "english", options
    )
    body = html.split("</style>")[1]
    assert (
        body.index("entered into")
        < body.index("BETWEEN")
        < body.index("AARAV MEHTA")
        < body.index("AND")
        < body.index("NEHA SHARMA")
    )
    assert "<strong>AARAV MEHTA</strong>" in body and "<strong>NEHA SHARMA</strong>" in body


def test_agreement_has_one_date_and_no_restated_duration_clause():
    from app.drafting.agreement_layout import _restates_a_stated_value, _single_date_line

    signatures = (
        "Place: Jaipur\nDate: ________\n\nSignature: ______\n(A)\nLandlord\nDate: ____________"
        "\n\nSignature: ______\n(B)\nTenant\nDate: ____________"
    )
    assert _single_date_line(signatures).count("Date:") == 1
    clauses = {
        "Term and Termination": "7. This agreement shall remain in force for a duration of 11 months."
    }
    assert _restates_a_stated_value("Duration of Agreement: 11 months.", "9. x", clauses)
    assert not _restates_a_stated_value("That the tenant shall pay rent.", "2. x", clauses)
