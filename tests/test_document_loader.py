"""RTF/ODT upload support: `DocumentLoader` gains a suffix-dispatch branch for
each format alongside the existing PDF/DOCX/TXT/HTML/JSON/CSV branches (see
`app/rag/loader.py`). These exercise the loader directly against real files
rather than through the full indexing pipeline (covered separately by the
existing `test_kb_ingestion_service.py`/`test_document_service_ownership.py`
suites), since text extraction itself is the new behavior.
"""

import asyncio

import pytest
from odf.opendocument import OpenDocumentText
from odf.text import P

from app.core.exceptions import BadRequestError
from app.rag.loader import DocumentLoader


def test_load_rtf_extracts_plain_text(tmp_path) -> None:
    path = tmp_path / "notice.rtf"
    path.write_text(r"{\rtf1\ansi\deff0 Hello World, this is a legal notice.}", encoding="utf-8")

    document = asyncio.run(DocumentLoader().load(path))

    assert "Hello World, this is a legal notice." in document.text
    assert document.metadata["document_type"] == "rtf"


def test_load_odt_extracts_plain_text(tmp_path) -> None:
    path = tmp_path / "notice.odt"
    odt = OpenDocumentText()
    odt.text.addElement(P(text="This is an ODT legal notice paragraph."))
    odt.save(str(path))

    document = asyncio.run(DocumentLoader().load(path))

    assert "This is an ODT legal notice paragraph." in document.text
    assert document.metadata["document_type"] == "odt"


# QA pass 2026-10-05: a `.pdf`-named file whose bytes are not a real PDF
# (confirmed live via `/upload`: plain text content with an `application/
# pdf` content type and a `.pdf` extension) reached `pypdf.PdfReader` with
# no handling at all and raised an unhandled exception all the way up to a
# generic 500 from the API -- no cleanup, no safe client-facing message.
def test_load_malformed_pdf_raises_bad_request_not_a_bare_exception(tmp_path) -> None:
    path = tmp_path / "fake.pdf"
    path.write_bytes(b"this is not a real pdf file content, just plain bytes")

    with pytest.raises(BadRequestError):
        asyncio.run(DocumentLoader().load(path))


def test_load_truncated_pdf_raises_bad_request(tmp_path) -> None:
    # A real PDF header with no body/trailer -- enough to look like a PDF
    # at a glance (e.g. extension/content-type sniffing) but not enough for
    # pypdf to actually parse.
    path = tmp_path / "truncated.pdf"
    path.write_bytes(b"%PDF-1.4\n1 0 obj<< /Type /Catalog")

    with pytest.raises(BadRequestError):
        asyncio.run(DocumentLoader().load(path))


def test_load_valid_text_pdf_still_succeeds(tmp_path) -> None:
    """Regression guard: the malformed-PDF handling above must not make a
    genuinely valid PDF fail too."""
    from pypdf import PdfWriter

    path = tmp_path / "valid.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(path, "wb") as handle:
        writer.write(handle)

    document = asyncio.run(DocumentLoader().load(path))
    assert document.metadata["document_type"] == "pdf"
