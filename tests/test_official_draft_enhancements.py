import asyncio
from pathlib import Path

import pymupdf

from app.drafting.conversation import DraftConversationEngine
from app.drafting.export import (
    _LAYOUT,
    ExportOptions,
    PdfDraftExporter,
    layout_for,
)

SAMPLE_COMPLAINT_SECTIONS = {
    "Title": "POLICE COMPLAINT (APPLICATION TO SHO)",
    "Recipient": "The Station House Officer,\nLaxmi Nagar Police Station,\nDelhi.",
    "Subject": "Application for registration of an FIR regarding the theft of mobile phone.",
    "Salutation": "Respected Sir/Madam,",
    "Introduction": "I am submitting this written complaint to bring to your immediate notice an incident of mobile theft.",
    "Facts of the Case": "1. I, Amit Sharma, reside at H.No 12 Laxmi Nagar Delhi. Mobile: 9876543210.\n2. On 28/10/2026 at 6:00 PM at Laxmi Nagar market, my Samsung Galaxy phone was stolen.",
    "Prayer": "It is respectfully requested that an FIR be registered under Section 173 BNSS and the phone be traced.",
    "Verification": "Verified that the contents of this complaint are true and correct to the best of my knowledge and belief.",
    "Signature Block": "Place: Delhi\nDate: 30/10/2026\n\nYours faithfully,\n\n(Amit Sharma)\nMobile: 9876543210",
}

SAMPLE_HINDI_SECTIONS = {
    "Title": "पुलिस शिकायत (थाना प्रभारी / SHO को आवेदन)",
    "Recipient": "सेवा में,\nथाना प्रभारी (SHO),\nथाना लक्ष्मी नगर,\nदिल्ली।",
    "Subject": "मोबाइल फोन चोरी की प्राथमिकी दर्ज करने हेतु आवेदन।",
    "Salutation": "महोदय / महोदया,",
    "Introduction": "मैं यह लिखित शिकायत अपने मोबाइल फोन की चोरी के संबंध में प्रस्तुत कर रहा हूँ।",
    "Facts of the Case": "1. मैं अमित शर्मा, निवासी लक्ष्मी नगर दिल्ली हूँ।\n2. 28/10/2026 को शाम 6 बजे लक्ष्मी नगर बाजार में मेरा फोन चोरी हो गया।",
    "Prayer": "अतः प्राथमिकी दर्ज कर फोन ट्रेस करने की कृपा करें।",
    "Verification": "सत्यापित किया जाता है कि उपरोक्त शिकायत की विषय-वस्तु सत्य एवं सही है।",
    "Signature Block": "स्थान: दिल्ली\nदिनांक: 30/10/2026\n\nभवदीय,\n\n(अमित शर्मा)\nमोबाइल: 9876543210",
}


def test_export_options_official_enhancements_defaults() -> None:
    options = ExportOptions()
    assert options.compact_letter is False
    assert options.acknowledgement_box is False
    assert options.particulars == ()
    assert options.enclosures == ()


def test_compact_letter_layout_typography() -> None:
    court_opts = ExportOptions(layout_profile="letter", compact_letter=False)
    court_layout = layout_for(court_opts, "english")
    assert court_layout["body"] == _LAYOUT["body"]
    assert court_layout["margin_h"] == _LAYOUT["margin_h"]

    compact_opts = ExportOptions(layout_profile="letter", compact_letter=True)
    compact_layout = layout_for(compact_opts, "english")
    assert compact_layout["body"] == 12
    assert compact_layout["leading_ratio"] == 1.25
    assert compact_layout["margin_h"] == 1.0
    assert compact_layout["margin_v"] == 1.0
    assert compact_layout["para_gap"] == 5


def test_acknowledgement_box_html_rendering() -> None:
    exporter = PdfDraftExporter()
    options = ExportOptions(
        layout_profile="letter",
        flowing_letter=True,
        acknowledgement_box=True,
    )
    level = layout_for(options, "english")
    html = exporter._build_html(
        "Police Complaint", SAMPLE_COMPLAINT_SECTIONS, level, "english", options
    )
    assert "office-acknowledgement-box" in html
    assert "FOR POLICE STATION / OFFICE USE ONLY" in html
    assert "GD / Daily Diary" in html
    assert "Signature of Receiving Officer" in html


def test_acknowledgement_box_localized_hindi() -> None:
    exporter = PdfDraftExporter()
    options = ExportOptions(
        layout_profile="letter",
        flowing_letter=True,
        acknowledgement_box=True,
    )
    level = layout_for(options, "hindi")
    html = exporter._build_html("पुलिस शिकायत", SAMPLE_HINDI_SECTIONS, level, "hindi", options)
    assert "office-acknowledgement-box" in html
    assert "केवल पुलिस थाना / कार्यालय उपयोग हेतु" in html
    assert "जीडी / रोजनामचा" in html
    assert "प्राप्ति की तारीख" in html


def test_particulars_table_html_rendering() -> None:
    exporter = PdfDraftExporter()
    particulars = (
        ("Device Model", "Samsung Galaxy S23"),
        ("IMEI Number", "352099123456789"),
        ("SIM Number", "9876543210 (Jio)"),
        ("Place of Incident", "Laxmi Nagar Market"),
    )
    options = ExportOptions(
        layout_profile="letter",
        flowing_letter=True,
        particulars=particulars,
    )
    level = layout_for(options, "english")
    html = exporter._build_html(
        "Police Complaint", SAMPLE_COMPLAINT_SECTIONS, level, "english", options
    )
    assert "particulars-summary-table" in html
    assert "Samsung Galaxy S23" in html
    assert "352099123456789" in html


def test_particulars_table_localized_hindi() -> None:
    exporter = PdfDraftExporter()
    particulars = (
        ("डिवाइस का मॉडल", "Samsung Galaxy S23"),
        ("आईएमईआई नंबर", "352099123456789"),
    )
    options = ExportOptions(
        layout_profile="letter",
        flowing_letter=True,
        particulars=particulars,
    )
    level = layout_for(options, "hindi")
    html = exporter._build_html("पुलिस शिकायत", SAMPLE_HINDI_SECTIONS, level, "hindi", options)
    assert "particulars-summary-table" in html
    assert "चोरी हुई संपत्ति / घटना का विवरण:" in html
    assert "Samsung Galaxy S23" in html


def test_enclosures_section_html_rendering() -> None:
    exporter = PdfDraftExporter()
    enclosures = (
        "Copy of Purchase Invoice / Bill of mobile handset",
        "Copy of Complainant's Aadhaar Card",
        "Copy of SIM Card blocking receipt",
    )
    options = ExportOptions(
        layout_profile="letter",
        flowing_letter=True,
        enclosures=enclosures,
    )
    level = layout_for(options, "english")
    html = exporter._build_html(
        "Police Complaint", SAMPLE_COMPLAINT_SECTIONS, level, "english", options
    )
    assert "enclosures-section" in html
    assert "Copy of Purchase Invoice / Bill of mobile handset" in html
    assert "Copy of Complainant's Aadhaar Card" in html


def test_enclosures_localized_hindi() -> None:
    exporter = PdfDraftExporter()
    enclosures = (
        "मोबाइल का खरीद बिल",
        "शिकायतकर्ता का आधार कार्ड",
    )
    options = ExportOptions(
        layout_profile="letter",
        flowing_letter=True,
        enclosures=enclosures,
    )
    level = layout_for(options, "hindi")
    html = exporter._build_html("पुलिस शिकायत", SAMPLE_HINDI_SECTIONS, level, "hindi", options)
    assert "enclosures-section" in html
    assert "संलग्नक / संलग्न दस्तावेजों की सूची:" in html
    assert "मोबाइल का खरीद बिल" in html


def test_pdf_export_official_enhancements_renders(tmp_path: Path) -> None:
    exporter = PdfDraftExporter()
    particulars = (
        ("Device Model", "Samsung Galaxy S23"),
        ("IMEI Number", "352099123456789"),
    )
    enclosures = (
        "Copy of Purchase Invoice / Bill of mobile handset",
        "Copy of Complainant's Aadhaar Card",
    )
    options = ExportOptions(
        layout_profile="letter",
        flowing_letter=True,
        compact_letter=True,
        acknowledgement_box=True,
        particulars=particulars,
        enclosures=enclosures,
    )

    pdf_out = tmp_path / "official_complaint_enhanced.pdf"
    exporter.export("Police Complaint", SAMPLE_COMPLAINT_SECTIONS, pdf_out, "english", options)

    assert pdf_out.exists()
    assert pdf_out.stat().st_size > 1000

    with pymupdf.open(pdf_out) as doc:
        full_text = "".join(page.get_text() for page in doc)
        assert "POLICE COMPLAINT" in full_text
        assert "Samsung Galaxy S23" in full_text
        assert "Copy of Purchase Invoice" in full_text
        assert "FOR POLICE STATION / OFFICE USE ONLY" in full_text
        assert "GD / Daily Diary" in full_text


def test_decouple_hinglish_chat_defaults_to_english_document() -> None:
    engine = DraftConversationEngine()
    memory = {}

    # Ambient chat language is 'hinglish'
    asyncio.run(
        engine._start_collecting(
            "s_hinglish", "police complaint", "hinglish", memory, "police_complaint"
        )
    )

    # Verify that draft_language for legal document defaults to formal English
    assert memory.get("draft_language") == "english"
