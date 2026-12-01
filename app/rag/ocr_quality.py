"""OCR preprocessing and per-page quality ESTIMATES.

Quality is an estimate, never a calibrated probability, and is labelled that way
wherever it reaches a user. How it is derived:

* **Tesseract pages** use Tesseract's own mean word confidence (0-100). A page is
  ``high`` at >= 70, ``medium`` at >= `settings.ocr_min_confidence` (45 by
  default), ``low`` below that. Pages whose text is mostly symbols/replacement
  characters are pushed down a level even when Tesseract was confident, because
  a confident misread of the wrong script is the failure that matters most.
* **Vision pages** carry no confidence score at all, so none is invented. They
  are ``medium`` when the model transcribed the page cleanly, ``low`` when it
  marked a meaningful share of the text ``[illegible]``, and never ``high``.
* A page with essentially no text is ``unreadable``.

Preprocessing (orientation, deskew, denoise, contrast) uses only Pillow and
numpy, and every step is best effort: a failure returns the image as it was.
"""

import re
from dataclasses import dataclass
from typing import Any

import structlog

from app.core.config import settings

log = structlog.get_logger(__name__)

QualityLevel = str  # "high" | "medium" | "low" | "unreadable"

_MIN_TEXT_CHARS = 4
_ILLEGIBLE = re.compile(r"\[illegible\]", re.IGNORECASE)
_NOISE = re.compile(r"[^\w\s.,;:()\[\]/\-'\"%ऀ-ॿ₹]", re.UNICODE)
_LEVEL_ORDER = {"unreadable": 0, "low": 1, "medium": 2, "high": 3}


@dataclass(frozen=True)
class PageQuality:
    level: QualityLevel
    score: float
    engine: str
    confidence: float | None = None
    reasons: tuple[str, ...] = ()

    @property
    def is_weak(self) -> bool:
        return self.level in {"low", "unreadable"}


def worst_quality(levels: list[str | None]) -> str | None:
    known = [level for level in levels if level in _LEVEL_ORDER]
    return min(known, key=lambda level: _LEVEL_ORDER[level]) if known else None


def _noise_ratio(text: str) -> float:
    stripped = re.sub(r"\s+", "", text)
    if not stripped:
        return 1.0
    return len(_NOISE.findall(stripped)) / len(stripped)


def estimate_tesseract_quality(text: str, mean_confidence: float | None) -> PageQuality:
    body = (text or "").strip()
    if len(body) < _MIN_TEXT_CHARS:
        return PageQuality("unreadable", 0.0, "tesseract", mean_confidence, ("no readable text",))
    reasons: list[str] = []
    score = (mean_confidence / 100.0) if mean_confidence is not None else 0.5
    if mean_confidence is None:
        reasons.append("no confidence score from the OCR engine")
    noise = _noise_ratio(body)
    if noise > 0.25:
        score = min(score, 0.4) - 0.1
        reasons.append("high share of unrecognised symbols")
    score = max(0.0, min(1.0, score))
    floor = max(0.0, min(1.0, settings.ocr_min_confidence / 100.0))
    if score >= 0.70:
        level = "high"
    elif score >= floor:
        level = "medium"
    else:
        level = "low"
        reasons.append("low OCR confidence")
    return PageQuality(level, round(score, 2), "tesseract", mean_confidence, tuple(reasons))


def estimate_vision_quality(text: str, warnings: list[str] | None = None) -> PageQuality:
    body = (text or "").strip()
    if len(body) < _MIN_TEXT_CHARS:
        return PageQuality("unreadable", 0.0, "vision", None, ("no readable text",))
    markers = len(_ILLEGIBLE.findall(body))
    words = max(1, len(body.split()))
    ratio = markers / words
    reasons = ["vision OCR gives no confidence score; estimated from illegible markers"]
    if markers >= 5 or ratio >= 0.05:
        return PageQuality(
            "low", 0.35, "vision", None, (*reasons, f"{markers} illegible passage(s)")
        )
    if markers or warnings:
        return PageQuality("medium", 0.6, "vision", None, (*reasons, "reader flagged uncertainty"))
    return PageQuality("medium", 0.75, "vision", None, tuple(reasons))


# --------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------


def _skew_score(gray: Any, np: Any) -> float:
    """Sharpness of the horizontal text-line structure: the variance of the row
    sums of a binarised page. A straight page has crisp alternating text and
    gap rows (high variance); a skewed one blurs them together."""
    threshold = float(gray.mean()) - 10.0
    dark = (gray < threshold).astype("float32")
    return float(dark.sum(axis=1).var())


def estimate_skew_angle(image: Any, max_angle: float = 8.0) -> float:
    """Degrees to pass to `Image.rotate` to straighten `image` (0.0 when it is
    already straight or the estimate is not trustworthy)."""
    try:
        import numpy as np
        from PIL import Image

        small = image.convert("L")
        small.thumbnail((800, 800))
        if small.width < 50 or small.height < 50:
            return 0.0

        def score(angle: float) -> float:
            rotated = small.rotate(angle, resample=Image.Resampling.BILINEAR, fillcolor=255)
            return _skew_score(np.asarray(rotated, dtype="float32"), np)

        baseline = score(0.0)
        best_angle, best_score = 0.0, baseline
        angle = -max_angle
        while angle <= max_angle:
            current = score(angle)
            if current > best_score:
                best_angle, best_score = angle, current
            angle += 1.0
        for offset in (-0.75, -0.5, -0.25, 0.25, 0.5, 0.75):
            current = score(best_angle + offset)
            if current > best_score:
                best_angle, best_score = best_angle + offset, current
        # Only act on a clear improvement; otherwise a blank/graphic page would
        # be "straightened" by noise.
        if baseline <= 0 or best_score < baseline * 1.08 or abs(best_angle) < 0.4:
            return 0.0
        return float(best_angle)
    except Exception as exc:  # noqa: BLE001 - preprocessing must never break OCR
        log.info("ocr_skew_estimate_failed", error_type=type(exc).__name__)
        return 0.0


def correct_orientation(image: Any, pytesseract: Any | None) -> Any:
    """Rotates a sideways or upside-down page upright using Tesseract's
    orientation detection, when it is available and sure. Otherwise unchanged."""
    if pytesseract is None:
        return image
    try:
        osd = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        rotate = int(osd.get("rotate", 0))
        confidence = float(osd.get("orientation_conf", 0.0))
        if rotate in (90, 180, 270) and confidence >= 2.0:
            return image.rotate(-rotate, expand=True, fillcolor=255)
    except Exception as exc:  # noqa: BLE001 - OSD data may be absent; that is fine
        log.info("ocr_orientation_unavailable", error_type=type(exc).__name__)
    return image


def preprocess_for_ocr(image: Any, pytesseract: Any | None = None) -> Any:
    """Orientation, deskew, denoise and contrast, in that order. Returns a
    greyscale image; on any failure the original is returned."""
    if not settings.ocr_preprocess_enabled:
        return image
    try:
        from PIL import ImageFilter, ImageOps

        prepared = ImageOps.exif_transpose(image).convert("L")
        prepared = correct_orientation(prepared, pytesseract)
        angle = estimate_skew_angle(prepared)
        if angle:
            from PIL import Image

            prepared = prepared.rotate(
                angle, resample=Image.Resampling.BICUBIC, expand=True, fillcolor=255
            )
        prepared = prepared.filter(ImageFilter.MedianFilter(3))
        return ImageOps.autocontrast(prepared, cutoff=1)
    except Exception as exc:  # noqa: BLE001 - never lose a page to a preprocessing bug
        log.info("ocr_preprocess_failed", error_type=type(exc).__name__)
        return image
