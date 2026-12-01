"""Category-aware substantive depth standards for legal drafts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DepthStandard:
    minimum_pages: int
    typical_max_pages: int
    rationale: str


_CATEGORY_STANDARDS: dict[str, DepthStandard] = {
    "Application": DepthStandard(2, 3, "authority-facing application or representation"),
    "Notice": DepthStandard(3, 5, "facts, legal position, demand and consequences"),
    "Complaint": DepthStandard(4, 6, "chronology, allegations, evidence and requested action"),
    "Affidavit": DepthStandard(2, 4, "numbered sworn statements and verification"),
    "Contract": DepthStandard(5, 8, "commercial terms, safeguards, defaults and execution"),
    "Pleading": DepthStandard(6, 12, "cause title, material facts, grounds and reliefs"),
    "Testamentary": DepthStandard(4, 7, "operative powers or dispositions and safeguards"),
}

_NATURALLY_SHORT_APPLICATION_MARKERS = (
    "leave_application",
    "resignation_letter",
    "job_application",
    "certificate_request",
    "certificate_application",
    "noc_request",
    "noc_application",
    "kyc_update_application",
    "account_closure_application",
)

_INDIC_LANGUAGES = frozenset(
    {
        "hindi",
        "marathi",
        "sanskrit",
        "konkani",
        "nepali",
        "maithili",
        "dogri",
        "bodo",
        "bengali",
        "assamese",
        "punjabi",
        "gujarati",
        "odia",
        "tamil",
        "telugu",
        "kannada",
        "malayalam",
        "urdu",
        "sindhi",
        "kashmiri",
    }
)


def standard_for(category: str, draft_id: str = "") -> DepthStandard:
    if category == "Application" and any(
        marker in draft_id for marker in _NATURALLY_SHORT_APPLICATION_MARKERS
    ):
        return DepthStandard(2, 3, "simple letter or routine personal application")
    return _CATEGORY_STANDARDS.get(
        category, DepthStandard(2, 4, "general professional legal document")
    )


def minimum_substantive_words(category: str, draft_id: str, language: str) -> int:
    # Calibrated against the actual 12pt, court-margin PDF exporter rather
    # than a dense plain-text page. Live pilot PDFs consistently render about
    # 280-320 Latin words or 190-230 Indic words per body page once headings,
    # numbered paragraphs and clause spacing are included. The previous
    # 430/260 assumptions marked genuine 5-6 page court drafts as "too short".
    words_per_page = 220 if language in _INDIC_LANGUAGES else 300
    return standard_for(category, draft_id).minimum_pages * words_per_page


def target_substantive_words(
    category: str, draft_id: str, language: str, supplied_word_count: int
) -> int:
    return max(
        minimum_substantive_words(category, draft_id, language),
        round(supplied_word_count * 3.0),
    )


def depth_guidance(category: str, draft_id: str, language: str) -> str:
    standard = standard_for(category, draft_id)
    minimum_words = minimum_substantive_words(category, draft_id, language)
    return (
        f"Substantive depth standard: {standard.minimum_pages}-{standard.typical_max_pages} "
        f"body pages (at least about {minimum_words} words in this script) for this "
        f"{standard.rationale}. Meet it through document-specific analysis, numbered clauses, "
        "qualifications, procedure and remedies supported by the supplied facts. Cover sheets, "
        "indexes, signature pages, repeated text and generic padding do not count. If the supplied "
        "facts genuinely cannot support the minimum, remain truthful and return a shorter draft "
        "instead of inventing facts."
    )
