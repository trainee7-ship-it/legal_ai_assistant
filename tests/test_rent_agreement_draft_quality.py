"""Regression tests for a reported rent-agreement session (2026-10-09).

Four separate defects stacked into one poor PDF:

* the drafting model got the chat-sized ~5s Gemini read timeout, so every
  agreement fell back to the bare skeleton;
* a loose regex guess ("12,000" from the terms text) overrode the labelled
  "Security Deposit (Rs.): 24,000";
* the pasted "Terms and Conditions" lost every paragraph after the first;
* the fallback printed "Not provided." under Term and Termination even though
  the terms spelled out the 11-month tenancy and the notice period.
"""

from app.core.config import settings
from app.drafting.engine import LegalDraftEngine
from app.drafting.field_extraction import DraftFieldExtractor
from app.drafting.templates import get_template
from app.llm.factory import LLMFactory
from app.llm.gemini import GeminiProvider
from app.schemas.drafting import DraftGenerateRequest

FORM = """1. Monthly Rent (Rs.): ₹12,000
2. Landlord Address: House No. 24, Sector 15, Vasundhara, Ghaziabad
3. Landlord Name: Rajesh Kumar Sharma
4. Tenant Address: House No. 18, Shanti Nagar, Lucknow
5. Tenant Name: Amit Verma
6. Place: Uttar Pradesh
7. Rented Premises Address: Flat No. 302, Block B, Green Residency, Ghaziabad
8. Security Deposit (Rs.): ₹24,000
9. Terms and Conditions (in your own words): The monthly rent shall be ₹12,000, payable on or before the 5th day of each month.

The tenant shall use the premises only for residential purposes.

Either party may terminate the agreement by giving one month's written notice.

The tenancy shall initially be for 11 months, subject to the terms of the agreement."""


def _extracted() -> dict[str, str]:
    template = get_template("rent_agreement")
    assert template is not None
    return DraftFieldExtractor()._extract_by_label_prefix(FORM, template, "english")


def test_labelled_security_deposit_is_not_overridden_by_a_regex_guess() -> None:
    template = get_template("rent_agreement")
    assert template is not None
    import asyncio

    extractor = DraftFieldExtractor()
    result = asyncio.run(extractor.extract(FORM, template, "english"))
    assert result["security_deposit_amount"] == "₹24,000"
    assert result["monthly_rent_amount"] == "₹12,000"


def test_terms_field_keeps_every_paragraph_not_just_the_first() -> None:
    terms = _extracted()["terms"]
    assert "residential purposes" in terms
    assert "one month's written notice" in terms
    assert "11 months" in terms


def _fallback_sections() -> dict[str, str]:
    template = get_template("rent_agreement")
    assert template is not None
    fields = dict(_extracted())
    request = DraftGenerateRequest(
        draft_id="rent_agreement", language="english", fields=fields, session_id="test"
    )
    return LegalDraftEngine()._deterministic_sections(template, request)


def test_fallback_numbers_the_terms_and_fills_term_and_termination() -> None:
    sections = _fallback_sections()
    terms = sections["Terms and Conditions"]
    assert "1. The monthly rent shall be" in terms
    assert "2. The tenant shall use the premises only for residential purposes." in terms
    termination = sections["Term and Termination"]
    assert "11 months" in termination
    assert "one month's written notice" in termination
    assert termination != "Not provided."
    # Moved out of the numbered list, not duplicated in it.
    assert "11 months" not in terms


def test_fallback_recital_describes_the_premises_without_inventing_facts() -> None:
    recital = _fallback_sections()["Recitals"]
    assert "Flat No. 302" in recital
    assert "agreed to let" in recital
    assert "owner" not in recital.lower()


def test_explicit_duration_does_not_hide_notice_or_commencement() -> None:
    template = get_template("rent_agreement")
    assert template is not None
    fields = dict(_extracted())
    fields["term_duration"] = "11 months"
    fields["tenancy_start_date"] = "01/11/2026"
    sections = LegalDraftEngine()._deterministic_contract_sections(template, fields)
    assert "01/11/2026" in sections["Term and Termination"]
    assert "one month's written notice" in sections["Term and Termination"]
    assert "one month's written notice" not in sections["Terms and Conditions"]


def test_drafting_gets_its_own_longer_timeout_than_chat() -> None:
    assert settings.draft_llm_timeout_seconds > settings.llm_timeout
    provider = LLMFactory.create("gemini", timeout_seconds=60)
    assert isinstance(provider, GeminiProvider)
    assert provider.overall_timeout_seconds == 60
    assert provider._timeout.read >= 30
    assert LLMFactory.create("gemini").overall_timeout_seconds == float(settings.llm_timeout)


def test_contract_export_prints_the_actual_title_once(tmp_path) -> None:
    from docx import Document
    from pypdf import PdfReader

    from app.drafting.export import DocxDraftExporter, PdfDraftExporter

    sections = _fallback_sections()
    sections["Title"] = "Residential Rent Agreement"
    sections["Signatures"] = LegalDraftEngine()._contract_signatures_block(_extracted(), "english")
    pdf_path = tmp_path / "agreement.pdf"
    PdfDraftExporter().export("Rent Agreement", sections, pdf_path)
    pdf_text = "\n".join(page.extract_text() or "" for page in PdfReader(pdf_path).pages)
    pdf_text = " ".join(pdf_text.split())
    assert pdf_text.upper().count("RESIDENTIAL RENT AGREEMENT") == 1
    assert "one month's written notice" in pdf_text
    assert "11 months" in pdf_text

    docx_path = tmp_path / "agreement.docx"
    DocxDraftExporter().export("Rent Agreement", sections, docx_path)
    paragraphs = [paragraph.text for paragraph in Document(docx_path).paragraphs]
    assert paragraphs.count("RESIDENTIAL RENT AGREEMENT") == 1
    assert "Title" not in paragraphs
    document = Document(docx_path)
    assert len(document.tables) == 1
    assert "Rajesh Kumar Sharma" in document.tables[0].cell(0, 0).text
    assert "Amit Verma" in document.tables[0].cell(0, 1).text


def test_compound_rent_edit_survives_pdf_export(tmp_path) -> None:
    from pypdf import PdfReader

    from app.drafting.edit_commands import EditCommandInterpreter
    from app.drafting.export import PdfDraftExporter

    template = get_template("rent_agreement")
    assert template is not None
    fields = _extracted()
    fields.update(
        monthly_rent_amount="15000",
        security_deposit_amount="45000",
        terms="Either party may terminate with 30 days written notice.",
    )
    fields.update(
        EditCommandInterpreter().explicit_updates(
            "Change the rent from ₹15,000 to ₹18,000 and the notice period from 30 to 60 days. "
            "Keep the deposit at ₹45,000.",
            template,
            fields,
        )
    )
    sections = LegalDraftEngine()._deterministic_contract_sections(template, fields)
    path = tmp_path / "edited-agreement.pdf"
    PdfDraftExporter().export("Rent Agreement", sections, path)
    text = " ".join(" ".join(page.extract_text() or "" for page in PdfReader(path).pages).split())
    assert "18,000" in text
    assert "45,000" in text
    assert "60 days" in text
    assert "15,000" not in text
    assert "30 days" not in text
