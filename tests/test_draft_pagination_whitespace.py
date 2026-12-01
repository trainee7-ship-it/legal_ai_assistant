"""Rendered-PDF check for the "page cut / blank space at the foot of a page" defect.

A non-final page must not end with a large empty band while text carries on at
the top of the next page, and typography must stay at the fixed High Court
values (no font growth to fill pages).
"""

import pytest

pymupdf = pytest.importorskip("pymupdf")

from app.drafting.export import _LAYOUT, ExportOptions, PdfDraftExporter

# A page may legitimately end a little early (a heading kept with its first
# lines, the short signature block kept whole). Anything past this share of the
# printable height is a visible gap.
_MAX_FOOT_GAP_SHARE = 0.22


def _paragraphs(count: int, words: int = 70) -> str:
    return "\n\n".join(
        f"{n}. " + ("That the facts stated by the applicant are set out herein. " * (words // 10))
        for n in range(1, count + 1)
    )


def _headed_sections(facts: int) -> dict[str, str]:
    return {
        "Title": "Legal Notice",
        "Recipient": "The Manager,\nExample Bank Ltd.,\nMain Road, Kolkata",
        "Subject": "Notice regarding the supplied facts",
        "Facts of the Case": _paragraphs(facts),
        "Prayer": "It is most respectfully prayed that the matter be examined.\n\n"
        "(a) the supplied relief be granted; and\n\n(b) any other relief deemed fit.",
        "Signature Block": "Place: Kolkata\nDate: 28 October 2026\n\nYours faithfully,\nApplicant Name",
    }


def _foot_gaps(pdf_path) -> list[float]:
    """Share of the printable height left empty under the text on every page but the last."""
    gaps = []
    with pymupdf.open(pdf_path) as document:
        for index, page in enumerate(document):
            if index == len(document) - 1:
                continue
            top = _LAYOUT["margin_v"] * 72
            bottom = page.rect.height - top
            body_blocks = [
                block
                for block in page.get_text("blocks")
                if block[3] <= bottom and not block[4].strip().startswith("Page ")
            ]
            lowest = max((block[3] for block in body_blocks), default=top)
            gaps.append((bottom - lowest) / (bottom - top))
    return gaps


@pytest.mark.parametrize("facts", [3, 8, 14, 30])
@pytest.mark.parametrize("flowing", [False, True])
def test_no_page_ends_with_a_large_blank_band(tmp_path, facts, flowing):
    path = tmp_path / "draft.pdf"
    PdfDraftExporter().export(
        "Legal Notice",
        _headed_sections(facts),
        path,
        options=ExportOptions(flowing_letter=flowing, layout_profile="letter"),
    )
    gaps = _foot_gaps(path)
    assert all(gap <= _MAX_FOOT_GAP_SHARE for gap in gaps), gaps


def test_short_document_is_not_split_to_force_a_second_page(tmp_path):
    path = tmp_path / "short.pdf"
    PdfDraftExporter().export("Legal Notice", _headed_sections(1), path)
    with pymupdf.open(path) as document:
        assert len(document) == 1


def test_font_size_is_the_fixed_court_size_for_every_profile(tmp_path):
    for profile in ("court", "letter", "agreement", "instrument"):
        path = tmp_path / f"{profile}.pdf"
        PdfDraftExporter().export(
            "Legal Notice", _headed_sections(4), path, options=ExportOptions(layout_profile=profile)
        )
        with pymupdf.open(path) as document:
            sizes = {
                round(span["size"])
                for block in document[0].get_text("dict")["blocks"]
                for line in block.get("lines", [])
                for span in line["spans"]
                if len(span["text"].strip()) > 20
            }
        assert sizes <= {round(_LAYOUT["body"])}, (profile, sizes)


_NATIVE_FACT = {
    "hindi": "यह कि आवेदक द्वारा बताए गए तथ्य इस प्रकार हैं और प्रतिवादी ने समय पर कार्रवाई नहीं की। ",
    "marathi": "की अर्जदाराने सांगितलेली वस्तुस्थिती खालीलप्रमाणे आहे आणि प्रतिवादीने वेळेवर कार्यवाही केली नाही. ",
    "tamil": "மனுதாரர் தெரிவித்த உண்மைகள் பின்வருமாறு உள்ளன மற்றும் எதிர்மனுதாரர் உரிய நேரத்தில் நடவடிக்கை எடுக்கவில்லை. ",
}


@pytest.mark.parametrize("language", sorted(_NATIVE_FACT))
@pytest.mark.parametrize("facts", [2, 5, 9, 13])
def test_native_script_pages_do_not_end_with_a_large_blank_band(tmp_path, language, facts):
    sections = _headed_sections(1)
    sections["Facts of the Case"] = "\n\n".join(
        f"{n}. {_NATIVE_FACT[language] * 3}" for n in range(1, facts + 1)
    )
    path = tmp_path / "native.pdf"
    PdfDraftExporter().export(
        "Notice", sections, path, language=language, options=ExportOptions(layout_profile="letter")
    )
    assert all(gap <= _MAX_FOOT_GAP_SHARE for gap in _foot_gaps(path)), _foot_gaps(path)


@pytest.mark.parametrize("language", ["english", "hindi"])
def test_no_page_numbering_or_running_header_is_printed(tmp_path, language):
    sections = _headed_sections(14)
    path = tmp_path / "plain.pdf"
    PdfDraftExporter().export(
        "Notice",
        sections,
        path,
        language=language,
        options=ExportOptions(include_header_footer=True),
    )
    with pymupdf.open(path) as document:
        assert len(document) > 1
        for page in document:
            text = page.get_text()
            assert "Page " not in text and "पृष्ठ" not in text


def test_docx_has_no_footer_page_numbering_and_matches_pdf_paragraphs(tmp_path):
    docx = pytest.importorskip("docx")
    from app.drafting.export import DocxDraftExporter

    sections = _headed_sections(6)
    path = tmp_path / "draft.docx"
    DocxDraftExporter().export("Legal Notice", sections, path)
    document = docx.Document(str(path))
    assert all(not paragraph.text.strip() for paragraph in document.sections[0].footer.paragraphs)
    assert "PAGE" not in document.sections[0].footer._element.xml
    body = "\n".join(paragraph.text for paragraph in document.paragraphs)
    for number in range(1, 7):
        assert f"{number}. That the facts" in body
