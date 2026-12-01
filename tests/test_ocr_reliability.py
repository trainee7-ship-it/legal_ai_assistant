"""OCR reliability: preprocessing, per-page quality estimates, selective vision."""

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image, ImageDraw

from app.core.config import settings
from app.core.exceptions import AppError, BadRequestError
from app.rag import loader as loader_module
from app.rag.chunker import SectionAwareChunker
from app.rag.loader import DocumentLoader
from app.rag.ocr import OcrUnavailableError
from app.rag.ocr_quality import (
    estimate_skew_angle,
    estimate_tesseract_quality,
    estimate_vision_quality,
    preprocess_for_ocr,
    worst_quality,
)
from app.rag.types import LoadedDocument, LoadedPage
from app.schemas.document_extraction import ExtractedPage, ExtractionBlock
from app.services.document_extraction import DocumentExtractionService
from app.services.handwriting_ocr import HandwritingOCR, HandwritingUnavailableError

GOOD = "This Agreement is made between the Landlord and the Tenant for the premises."


# ------------------------------------------------------------- estimates


def test_tesseract_quality_levels_follow_its_own_confidence() -> None:
    assert estimate_tesseract_quality(GOOD, 91.0).level == "high"
    assert estimate_tesseract_quality(GOOD, 55.0).level == "medium"
    low = estimate_tesseract_quality(GOOD, 20.0)
    assert low.level == "low" and "low OCR confidence" in low.reasons
    assert estimate_tesseract_quality("", 90.0).level == "unreadable"
    assert estimate_tesseract_quality("  - ", 90.0).level == "unreadable"


def test_a_confident_read_of_symbol_soup_is_not_trusted() -> None:
    soup = "§¶¤¥£¢¡¿¬¦§¶¤¥£¢¡¿¬¦ ~~^^``|| §¶¤¥£¢"
    assert estimate_tesseract_quality(soup, 88.0).level in {"low", "unreadable"}


def test_missing_confidence_is_not_invented() -> None:
    quality = estimate_tesseract_quality(GOOD, None)
    assert quality.confidence is None
    assert "no confidence score from the OCR engine" in quality.reasons


def test_vision_pages_are_never_rated_high_and_illegible_markers_lower_them() -> None:
    clean = estimate_vision_quality(GOOD)
    assert clean.level == "medium" and clean.confidence is None
    marked = estimate_vision_quality((GOOD + " ") * 10 + "[illegible]", ["unsure"])
    assert marked.level == "medium"
    heavy = estimate_vision_quality(" ".join(["[illegible]"] * 6) + " rest of the text here")
    assert heavy.level == "low"
    assert estimate_vision_quality("").level == "unreadable"


def test_worst_quality_picks_the_weakest_known_level() -> None:
    assert worst_quality(["high", "low", None, "medium"]) == "low"
    assert worst_quality([None, None]) is None


# ---------------------------------------------------------- preprocessing


def _text_lines_image(angle: float = 0.0) -> Image.Image:
    image = Image.new("L", (900, 1100), 255)
    draw = ImageDraw.Draw(image)
    for row in range(14):
        top = 90 + row * 60
        draw.rectangle([70, top, 830, top + 18], fill=20)
    return (
        image.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255) if angle else image
    )


def test_skew_is_detected_and_a_straight_page_is_left_alone() -> None:
    assert estimate_skew_angle(_text_lines_image(0.0)) == 0.0
    skewed = _text_lines_image(4.0)
    correction = estimate_skew_angle(skewed)
    assert 3.0 <= abs(correction) <= 5.0
    # Applying the correction makes the lines straighter than they were.
    straightened = skewed.rotate(correction, resample=Image.Resampling.BICUBIC, fillcolor=255)
    assert estimate_skew_angle(straightened) == 0.0


def test_preprocessing_returns_a_greyscale_image_and_never_raises() -> None:
    colour = Image.new("RGB", (400, 500), "white")
    prepared = preprocess_for_ocr(colour)
    assert prepared.mode == "L"
    tiny = Image.new("RGB", (10, 10), "white")
    assert preprocess_for_ocr(tiny) is not None

    class _Broken:
        def convert(self, *_a: object) -> None:
            raise RuntimeError("bad image")

    broken = _Broken()
    assert preprocess_for_ocr(broken) is broken


def test_preprocessing_can_be_switched_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ocr_preprocess_enabled", False)
    image = Image.new("RGB", (100, 100), "white")
    assert preprocess_for_ocr(image) is image


# ---------------------------------------------------------- selective vision


def _scan(tmp_path: Path, pages: int = 3) -> Path:
    from pypdf import PdfWriter

    path = tmp_path / "scan.pdf"
    writer = PdfWriter()
    for _ in range(pages):
        writer.add_blank_page(width=100, height=100)
    writer.write(path)
    return path


def _patch_local(
    monkeypatch: pytest.MonkeyPatch, pages: list[tuple[int, str, float | None]]
) -> None:
    async def local(path: Path, max_pages: int = 50):
        return pages

    monkeypatch.setattr(loader_module.ocr_engine, "extract_pdf_pages_individually", local)


def _patch_vision(
    monkeypatch: pytest.MonkeyPatch, outcomes: dict[int, ExtractedPage | AppError]
) -> list[list[int] | None]:
    requested: list[list[int] | None] = []

    async def extract_pages(self, path, page_numbers=None):
        requested.append(list(page_numbers) if page_numbers is not None else None)
        return {n: o for n, o in outcomes.items() if page_numbers is None or n in page_numbers}

    async def page_count(self, path):
        return 3

    monkeypatch.setattr(DocumentExtractionService, "extract_pages", extract_pages)
    monkeypatch.setattr(DocumentExtractionService, "page_count", page_count)
    return requested


def _page(number: int, text: str) -> ExtractedPage:
    return ExtractedPage(page_number=number, blocks=[ExtractionBlock(kind="paragraph", text=text)])


@pytest.fixture(autouse=True)
def _vision_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "ocr_enabled", True)
    monkeypatch.setattr(settings, "ocr_selective_vision", True)
    monkeypatch.setattr(settings, "ocr_external_vision_allowed", True)
    monkeypatch.setattr(settings, "gemini_api_key", "test-key")
    monkeypatch.setattr(settings, "ocr_max_failed_page_ratio", 0.5)


def test_only_weak_pages_are_sent_to_vision_and_provenance_is_recorded(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_local(
        monkeypatch,
        [(1, GOOD, 92.0), (2, "xj ~~ qq zz ,, ..", 18.0), (3, "", None)],
    )
    requested = _patch_vision(
        monkeypatch,
        {
            2: _page(2, "Rent is payable on the first of every month."),
            3: BadRequestError("OCR could not complete this page."),
        },
    )

    document = asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path)))

    assert requested == [[2, 3]]  # page 1 read well locally and is NOT sent out
    by_page = {page.page_number: page for page in document.pages}
    assert by_page[1].ocr_engine == "tesseract" and by_page[1].ocr_quality == "high"
    assert by_page[2].ocr_engine == "vision" and "Rent is payable" in by_page[2].text
    assert by_page[3].text == "" and by_page[3].ocr_quality == "unreadable"  # nothing invented
    metadata = document.metadata
    assert metadata["ocr_failed_pages"] == [3]
    assert metadata["ocr_low_confidence_pages"] == []
    assert metadata["ocr_engines"] == ["tesseract", "vision"]
    assert metadata["ocr_quality_is_estimate"] is True
    assert metadata["ocr_page_quality"] == {"2": "medium", "3": "unreadable"}


def test_a_failed_page_keeps_its_slot_so_page_numbers_never_shift(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_local(monkeypatch, [(1, GOOD, 90.0), (2, "", None), (3, GOOD + " end", 90.0)])
    _patch_vision(monkeypatch, {2: BadRequestError("nope")})
    document = asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path)))
    assert [page.page_number for page in document.pages] == [1, 2, 3]
    assert document.pages[2].text.endswith("end")


def test_policy_can_forbid_sending_pages_to_the_external_provider(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "ocr_external_vision_allowed", False)
    _patch_local(monkeypatch, [(1, GOOD, 92.0), (2, "q~ zz ,,", 15.0), (3, GOOD, 90.0)])
    requested = _patch_vision(monkeypatch, {})

    document = asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path)))

    assert requested == []  # nothing left the server
    assert document.metadata["ocr_low_confidence_pages"] == [2]
    assert document.metadata["ocr_degraded_reason"] == "ocr_low_confidence"


def test_policy_off_and_no_local_engine_means_ocr_is_unavailable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "ocr_external_vision_allowed", False)

    async def unavailable(path, max_pages=50):
        raise OcrUnavailableError("no tesseract")

    monkeypatch.setattr(loader_module.ocr_engine, "extract_pdf_pages_individually", unavailable)
    monkeypatch.setattr(loader_module.ocr_engine, "extract_images_individually", unavailable)
    requested = _patch_vision(monkeypatch, {})

    pdf = asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path)))
    assert pdf.metadata["ocr_degraded"] is True
    assert pdf.metadata["ocr_degraded_reason"] == "external_ocr_disabled"
    with pytest.raises(BadRequestError, match="disabled by policy"):
        asyncio.run(DocumentLoader(handwriting=True).load(tmp_path / "photo.png"))
    assert requested == []


def test_no_api_key_means_no_vision_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(settings, "gemini_api_key", "")
    _patch_local(monkeypatch, [(1, GOOD, 90.0), (2, "zz ~~", 10.0), (3, GOOD, 90.0)])
    requested = _patch_vision(monkeypatch, {})
    document = asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path)))
    assert requested == [] and document.metadata["ocr_low_confidence_pages"] == [2]


def test_the_number_of_pages_sent_to_vision_is_capped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "handwriting_ocr_max_pages", 2)
    monkeypatch.setattr(settings, "ocr_max_failed_page_ratio", 1.0)
    _patch_local(monkeypatch, [(1, "zz ~~", 10.0), (2, "zz ~~", 10.0), (3, "zz ~~", 10.0)])
    requested = _patch_vision(monkeypatch, {1: _page(1, GOOD), 2: _page(2, GOOD)})
    document = asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path)))
    assert requested == [[1, 2]]
    # The page that was not sent is kept and flagged, not dropped.
    assert document.metadata["ocr_low_confidence_pages"] == [3]


def test_a_scan_that_is_mostly_unreadable_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_local(monkeypatch, [(1, GOOD, 90.0), (2, "", None), (3, "", None)])
    _patch_vision(monkeypatch, {2: BadRequestError("x"), 3: BadRequestError("x")})
    with pytest.raises(BadRequestError, match="Too many pages could not be read"):
        asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path)))


def test_selective_vision_can_be_switched_off_for_the_old_all_vision_behaviour(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "ocr_selective_vision", False)
    called = {"local": False}

    async def local(path, max_pages=50):
        called["local"] = True
        return []

    monkeypatch.setattr(loader_module.ocr_engine, "extract_pdf_pages_individually", local)
    requested = _patch_vision(
        monkeypatch, {1: _page(1, GOOD), 2: _page(2, GOOD), 3: _page(3, GOOD)}
    )
    document = asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path)))
    assert called["local"] is False and requested == [None]
    assert len(document.pages) == 3


# ----------------------------------------------------------------- chunker


def test_chunks_on_weak_ocr_pages_carry_a_low_quality_flag() -> None:
    pages = [
        LoadedPage(
            page_number=1,
            text=GOOD,
            extraction_method="ocr",
            ocr_engine="tesseract",
            ocr_confidence=90.0,
            ocr_quality="high",
        ),
        LoadedPage(
            page_number=2,
            text="Notice period is thirty days from the date of the written notice.",
            extraction_method="ocr",
            ocr_engine="tesseract",
            ocr_confidence=20.0,
            ocr_quality="low",
        ),
    ]
    document = LoadedDocument(
        document_id="d",
        filename="scan.pdf",
        text="\n\n".join(page.text for page in pages),
        metadata={"ocr_applied": True},
        pages=pages,
    )
    chunks = asyncio.run(SectionAwareChunker(max_chars=90, overlap_chars=0).chunk(document))
    flagged = {
        chunk.metadata.get("page_number"): chunk.metadata.get("ocr_quality") for chunk in chunks
    }
    assert flagged[1] is None  # clean page: no flag
    assert flagged[2] == "low"


# ------------------------------------------------- downstream disclosure


def test_upload_warnings_name_the_pages_and_say_the_quality_is_an_estimate() -> None:
    from app.services.document_service import DocumentService

    notes = DocumentService._ocr_page_warnings(
        "scan.pdf", {"ocr_failed_pages": [4], "ocr_low_confidence_pages": [2, 3]}
    )
    assert any("no text could be read from page 4" in n for n in notes)
    assert any("pages 2-3" in n and "estimate" in n for n in notes)
    assert DocumentService._ocr_page_warnings("a.pdf", {}) == []


def test_analysis_and_answers_flag_unreliable_pages() -> None:
    from app.services.document_service import DocumentService

    limits = DocumentService._ocr_limitations(
        {"ocr_failed_pages": [5], "ocr_low_confidence_pages": [3]}
    )
    joined = " ".join(limits)
    assert "page 5" in joined and "OCR failed" in joined
    assert "page 3" in joined.lower() and "estimated" in joined and "Verify" in joined


# --------------------------------------------------- vision provider handling


def _handler(statuses: list[int], seen: list[httpx.Request]):
    body = {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [{"text": '{"blocks": [{"kind": "paragraph", "text": "ok"}]}'}]
                },
            }
        ]
    }

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        status = statuses[min(len(seen) - 1, len(statuses) - 1)]
        if status == 200:
            return httpx.Response(200, json=body)
        return httpx.Response(status, headers={"retry-after": "0"})

    return handle


def test_vision_retries_honour_retry_after_and_the_configured_attempt_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "handwriting_ocr_max_attempts", 2)
    monkeypatch.setattr(settings, "ocr_external_vision_allowed", True)
    seen: list[httpx.Request] = []
    ocr = HandwritingOCR(httpx.MockTransport(_handler([429, 429, 429], seen)))
    with pytest.raises(HandwritingUnavailableError):
        asyncio.run(ocr.extract(b"png", 1))
    assert len(seen) == 2

    seen.clear()
    ok = HandwritingOCR(httpx.MockTransport(_handler([429, 200], seen)))
    page: Any = asyncio.run(ok.extract(b"png", 7))
    assert len(seen) == 2 and page.page_number == 7


def test_vision_is_refused_before_any_network_call_when_policy_forbids_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ocr_external_vision_allowed", False)
    seen: list[httpx.Request] = []
    ocr = HandwritingOCR(httpx.MockTransport(_handler([200], seen)))
    with pytest.raises(BadRequestError, match="disabled by policy"):
        asyncio.run(ocr.extract(b"png", 1))
    assert seen == []


def test_extract_pages_returns_a_failed_page_as_an_error_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class _Ocr:
        async def extract(self, png: bytes, number: int):
            if number == 2:
                raise BadRequestError("page 2 failed")
            return _page(number, GOOD)

    service = DocumentExtractionService(ocr=_Ocr())  # type: ignore[arg-type]
    monkeypatch.setattr(DocumentExtractionService, "_pdf_page", staticmethod(lambda p, n: b"png"))
    monkeypatch.setattr(DocumentExtractionService, "_pdf_count", staticmethod(lambda p: 3))

    results = asyncio.run(service.extract_pages(tmp_path / "s.pdf", [1, 2, 3, 9]))

    assert sorted(results) == [1, 2, 3]  # page 9 is out of range and ignored
    assert isinstance(results[2], BadRequestError)
    assert isinstance(results[1], ExtractedPage) and isinstance(results[3], ExtractedPage)


def test_a_chunk_spanning_pages_records_where_each_page_starts() -> None:
    pages = [
        LoadedPage(page_number=n, text=text, extraction_method="ocr", ocr_quality="high")
        for n, text in (
            (1, "RENT AGREEMENT between the Landlord and the Tenant."),
            (2, "The security deposit is Rs. 24,000 refundable on vacating."),
            (3, "The courts at Lucknow have exclusive jurisdiction."),
        )
    ]
    document = LoadedDocument(
        document_id="d",
        filename="scan.pdf",
        text="\n\n".join(page.text for page in pages),
        metadata={"ocr_applied": True},
        pages=pages,
    )
    [chunk] = asyncio.run(SectionAwareChunker().chunk(document))
    offsets = dict(chunk.metadata["page_offsets"])
    assert chunk.metadata["page_start"] == 1 and chunk.metadata["page_end"] == 3
    assert offsets[1] == 0
    assert chunk.text[offsets[2] :].startswith("The security deposit")
    assert chunk.text[offsets[3] :].startswith("The courts at Lucknow")


def test_a_busy_vision_provider_stays_a_retryable_503_not_an_unreadable_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _patch_local(monkeypatch, [(1, "", None), (2, "", None)])
    _patch_vision(
        monkeypatch,
        {1: HandwritingUnavailableError("busy"), 2: HandwritingUnavailableError("busy")},
    )
    with pytest.raises(HandwritingUnavailableError):
        asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path, 2)))


def test_a_partial_provider_outage_keeps_the_pages_that_did_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(settings, "ocr_max_failed_page_ratio", 0.6)
    _patch_local(monkeypatch, [(1, GOOD, 90.0), (2, "", None)])
    _patch_vision(monkeypatch, {2: HandwritingUnavailableError("busy")})
    document = asyncio.run(DocumentLoader(handwriting=True).load(_scan(tmp_path, 2)))
    assert document.metadata["ocr_failed_pages"] == [2]
    assert GOOD in document.text
