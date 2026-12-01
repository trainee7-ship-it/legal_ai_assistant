import tempfile
from pathlib import Path

from app.drafting.export import (
    DocxDraftExporter,
    ExportOptions,
    PdfDraftExporter,
)

SAMPLE_SECTIONS = {
    "Title": "RENT AGREEMENT",
    "Parties": "THIS RENT AGREEMENT is executed on this 29th day of October, 2026, by and between Mr. Rajesh Kumar (Lessor) and Mr. Amit Sharma (Lessee).",
    "Recitals": "WHEREAS the Lessor is absolute owner of Flat No. 402, Sunshine Heights, Dwarka, New Delhi.",
    "Terms and Conditions": "1. The rent shall be Rs. 25,000/- per month.\n2. The security deposit shall be Rs. 50,000/-.",
    "Signatures": "IN WITNESS WHEREOF the parties have signed this deed.\n\nLESSOR\n\nLESSEE",
}


def test_export_options_stamp_paper_defaults() -> None:
    options = ExportOptions()
    assert options.stamp_paper_mode is False
    assert options.stamp_paper_guide is False


def test_pdf_export_stamp_paper_mode_html() -> None:
    exporter = PdfDraftExporter()
    options = ExportOptions(
        layout_profile="agreement", stamp_paper_mode=True, stamp_paper_guide=False
    )
    level = {
        "margin_v": 0.79,
        "margin_h": 1.57,
        "body": 14,
        "title": 14,
        "heading": 14,
        "leading_ratio": 1.5,
        "para_gap": 8,
        "heading_gap": 11,
    }
    html = exporter._build_html("RENT AGREEMENT", SAMPLE_SECTIONS, level, "english", options)
    assert "<div class='stamp-paper-blank-spacer'></div>" in html
    assert "<div class='stamp-paper-guide-box'>" not in html


def test_pdf_export_stamp_paper_guide_html() -> None:
    exporter = PdfDraftExporter()
    options = ExportOptions(
        layout_profile="agreement", stamp_paper_mode=True, stamp_paper_guide=True
    )
    level = {
        "margin_v": 0.79,
        "margin_h": 1.57,
        "body": 14,
        "title": 14,
        "heading": 14,
        "leading_ratio": 1.5,
        "para_gap": 8,
        "heading_gap": 11,
    }
    html = exporter._build_html("RENT AGREEMENT", SAMPLE_SECTIONS, level, "english", options)
    assert "<div class='stamp-paper-guide-box'>" in html
    assert "PLEASE WRITE OR TYPE BELOW THIS LINE" in html


def test_pdf_and_docx_export_stamp_paper_renders() -> None:
    pdf_exporter = PdfDraftExporter()
    docx_exporter = DocxDraftExporter()
    options = ExportOptions(
        layout_profile="agreement", stamp_paper_mode=True, stamp_paper_guide=True
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        pdf_out = tmp_path / "test_stamp.pdf"
        docx_out = tmp_path / "test_stamp.docx"

        pdf_exporter.export("RENT AGREEMENT", SAMPLE_SECTIONS, pdf_out, "english", options)
        assert pdf_out.exists()
        assert pdf_out.stat().st_size > 1000

        docx_exporter.export("RENT AGREEMENT", SAMPLE_SECTIONS, docx_out, "english", options)
        assert docx_out.exists()
        assert docx_out.stat().st_size > 1000
