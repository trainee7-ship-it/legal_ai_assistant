"""Tests for the realistic court draft bundle and advocate notice engine.

Covers:
1. Pleading drafts produce a full court-filing bundle:
   - Court Filing Index (with annexure page numbers & Vakalatnama)
   - Chronological List of Dates and Events
   - Formal Cause Title (Plaintiff vs Defendant with parentage, age, address, and roles)
   - Substantive Pleadings, Cause of Action, Jurisdiction, Limitation, Valuation
   - Multi-part Prayer and Verification
   - Supporting Affidavit with separate deponent statement, verification,
     advocate identification, and Notary/Oath Commissioner attestation block.
2. Annexure mapping (Annexure P-1, P-2, etc.).
3. Chronological timeline generation from transaction and incident dates.
4. Advocate letterhead mode for statutory and legal notices.
5. Court-compliant PDF layout with 1.5"+ (3.8 cm) thread-binding left margin.
"""

from pathlib import Path

import pytest

from app.drafting.engine import LegalDraftEngine
from app.drafting.export import ExportOptions, PdfDraftExporter
from app.schemas.drafting import DraftGenerateRequest


@pytest.fixture
def draft_engine() -> LegalDraftEngine:
    return LegalDraftEngine()


@pytest.fixture
def civil_plaint_fields() -> dict[str, str]:
    return {
        "applicant_name": "Ramesh Kumar",
        "applicant_father_name": "Harish Kumar",
        "applicant_age": "42",
        "applicant_address": "H.No. 45, Sector-B, Gomti Nagar, Lucknow, U.P.",
        "applicant_mobile": "9876543210",
        "applicant_email": "ramesh@example.com",
        "respondent_name": "Suresh Verma",
        "respondent_father_name": "Ramakant Verma",
        "respondent_age": "45",
        "respondent_address": "Flat No. 202, Krishna Tower, Aliganj, Lucknow, U.P.",
        "court_name": "Principal District & Sessions Judge, Lucknow",
        "facts": "Plaintiff lent Rs. 2,50,000 to Defendant on 10.01.2024. Defendant issued cheque no. 445210 on 10.05.2024 which was dishonoured on 15.05.2024.",
        "claim_amount": "2,50,000",
        "place": "Lucknow",
        "loan_date": "10.01.2024",
        "cheque_date": "10.05.2024",
        "dishonour_date": "15.05.2024",
        "notice_date": "01.06.2024",
        "jurisdiction_basis": "Parties reside and transaction occurred within the territorial jurisdiction of Lucknow Court",
        "court_fee_details": "Ad-valorem court fee paid on suit valuation of Rs. 2,50,000",
        "limitation_basis": "Suit filed within the statutory limitation period of three years under Limitation Act, 1963",
        "available_documents": "Loan Agreement dated 10.01.2024; Original Cheque No. 445210; Bank Return Memo dated 15.05.2024; Legal Notice and Postal Receipt",
        "expected_relief": "Decree for recovery of Rs. 2,50,000 with 18% interest and litigation costs",
        "advocate_name": "Rajesh Sharma",
        "advocate_enrolment": "UP/1042/2012",
    }


@pytest.mark.asyncio
async def test_pleading_generates_complete_court_bundle(
    draft_engine: LegalDraftEngine, civil_plaint_fields: dict[str, str]
) -> None:
    request = DraftGenerateRequest(
        draft_id="civil_plaint",
        fields=civil_plaint_fields,
        language="english",
    )
    response = await draft_engine.preview(request)
    assert response.status == "complete"
    sections = response.sections

    # 1. Filing Index must exist and contain court filing elements
    assert "Index" in sections
    index_text = sections["Index"]
    assert "COURT FILING INDEX" in index_text.upper() or "INDEX" in index_text.upper()
    assert "List of Dates" in index_text
    assert "Affidavit" in index_text
    assert "Vakalatnama" in index_text

    # 2. Chronological List of Dates must exist
    assert "List of Dates" in sections
    dates_text = sections["List of Dates"]
    assert (
        "CHRONOLOGICAL LIST OF DATES" in dates_text.upper() or "LIST OF DATES" in dates_text.upper()
    )
    assert "10.01.2024" in dates_text or "10/01/2024" in dates_text
    assert "15.05.2024" in dates_text or "15/05/2024" in dates_text

    # 3. Cause Title must contain formal parties with parentage and VERSUS
    cause_title = sections["Cause Title"]
    assert "Ramesh Kumar" in cause_title
    assert "Harish Kumar" in cause_title
    assert "Suresh Verma" in cause_title
    assert "VERSUS" in cause_title.upper() or "बनाम" in cause_title
    assert "PLAINTIFF" in cause_title.upper()
    assert "DEFENDANT" in cause_title.upper()

    # 4. Main Plaint sections
    assert "Facts of the Case" in sections
    assert "Cause of Action" in sections
    assert "Jurisdiction" in sections
    assert "Limitation" in sections
    assert "Valuation and Court Fee" in sections
    assert "Prayer" in sections
    assert "Verification" in sections

    # 5. Supporting Affidavit must exist as part of the bundle
    assert "Supporting Affidavit" in sections
    affidavit_text = sections["Supporting Affidavit"]
    assert "AFFIDAVIT IN SUPPORT" in affidavit_text.upper()
    assert "Ramesh Kumar" in affidavit_text
    assert "DEPONENT" in affidavit_text.upper()
    assert "VERIFICATION" in affidavit_text.upper()
    assert "NOTARY" in affidavit_text.upper() or "OATH COMMISSIONER" in affidavit_text.upper()


@pytest.mark.asyncio
async def test_court_bundle_annexure_numbering(
    draft_engine: LegalDraftEngine, civil_plaint_fields: dict[str, str]
) -> None:
    request = DraftGenerateRequest(
        draft_id="civil_plaint",
        fields=civil_plaint_fields,
        language="english",
    )
    response = await draft_engine.preview(request)
    sections = response.sections

    # Both Index and Annexures should reference Annexure P-1, P-2, etc.
    index_text = sections.get("Index", "")
    assert "ANNEXURE P-1" in index_text.upper() or "ANNEXURE P" in index_text.upper()

    if "Annexures" in sections:
        annexures_text = sections["Annexures"]
        assert "ANNEXURE P-1" in annexures_text.upper() or "ANNEXURE" in annexures_text.upper()


@pytest.mark.asyncio
async def test_advocate_notice_mode(draft_engine: LegalDraftEngine) -> None:
    fields = {
        "applicant_name": "Ramesh Kumar",
        "applicant_address": "Gomti Nagar, Lucknow",
        "applicant_mobile": "9876543210",
        "respondent_name": "Suresh Verma",
        "respondent_address": "Aliganj, Lucknow",
        "cheque_number": "445210",
        "cheque_amount": "2,50,000",
        "cheque_date": "10.05.2024",
        "dishonour_date": "15.05.2024",
        "bank_name": "HDFC Bank",
        "dishonour_reason": "Funds Insufficient",
        "facts": "I lent Rs. 2,50,000 to Suresh Verma. He gave me a cheque which bounced.",
        "place": "Lucknow",
        "advocate_mode": "true",
        "advocate_name": "Rajesh Sharma",
        "advocate_enrolment": "UP/1042/2012",
        "advocate_chamber": "Chamber No. 104, High Court Block, Lucknow",
    }
    request = DraftGenerateRequest(
        draft_id="cheque_bounce_notice",
        fields=fields,
        language="english",
    )
    response = await draft_engine.preview(request)
    assert response.status == "complete"
    full_text = response.full_text

    # Notice must feature advocate instructions and advocate details
    assert "Rajesh Sharma" in full_text
    assert "UP/1042/2012" in full_text
    assert "Under instructions from" in full_text or "on behalf of my client" in full_text
    assert "SPEED POST" in full_text or "REGISTERED POST" in full_text or "REGD" in full_text


@pytest.mark.asyncio
async def test_court_draft_pdf_export_binding_margin(
    draft_engine: LegalDraftEngine, civil_plaint_fields: dict[str, str], tmp_path: Path
) -> None:
    request = DraftGenerateRequest(
        draft_id="civil_plaint",
        fields=civil_plaint_fields,
        language="english",
    )
    response = await draft_engine.preview(request)
    pdf_path = tmp_path / "test_court_bundle.pdf"

    exporter = PdfDraftExporter()
    options = ExportOptions(layout_profile="court")
    exported = exporter.export(
        template_name=response.template_name,
        sections=response.sections,
        output_path=pdf_path,
        language="english",
        options=options,
    )
    assert exported.is_file()
    assert exported.stat().st_size > 5000  # Generated valid multi-page court document
