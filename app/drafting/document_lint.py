"""Rule-based "does this read like an advocate typed it?" checks for a draft.

Every defect that used to be found by eyeballing a screenshot is a rule here, so a
regression is caught by a test run instead of a review round. `lint_sections`
checks the text of a draft; `lint_pdf` checks the rendered file (page gaps, leaked
form labels, page numbering). Severity ``error`` fails the golden-draft tests;
``warning`` is reported but tolerated (e.g. a gendered verb pair the app has no
gender data to resolve).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_NATIVE = r"[؀-ۿऀ-෿]"
_ENGLISH_MONTHS = (
    "January|February|March|April|May|June|July|August|September|October|November|December"
)

# Internal section captions that must never be printed on a letter-style document.
FORM_LABELS = (
    "Signature Block",
    "Recipient",
    "Complainant Details",
    "Applicant Details",
    "Sender Details",
    "Facts of the Case",
    "Introduction",
)

# Foot gap above which a non-final page looks broken (share of the printable height).
MAX_FOOT_GAP_SHARE = 0.22


@dataclass(frozen=True)
class LintIssue:
    code: str
    severity: str  # "error" | "warning"
    detail: str

    def __str__(self) -> str:
        return f"{self.severity}:{self.code}: {self.detail}"


def _paragraphs(sections: dict[str, str]) -> list[str]:
    return [
        " ".join(paragraph.split())
        for text in sections.values()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]


def lint_text(text: str, language: str) -> list[LintIssue]:
    """Checks that apply equally to a draft's sections and to the text extracted from its PDF."""
    issues: list[LintIssue] = []
    native = language not in {"english", "hinglish"}
    if native:
        for match in re.finditer(rf"{_NATIVE}+ ?/ ?{_NATIVE}+", text):
            kind = "warning" if re.search(r"ता ?/ ?\S*ती|ता ?/ ?ती", match[0]) else "error"
            issues.append(LintIssue("slash_alternative", kind, match[0]))
        months = re.findall(
            rf"\b(?:{_ENGLISH_MONTHS})\b(?=\s+{_NATIVE})|\b\d{{1,2}} (?:{_ENGLISH_MONTHS}) \d{{4}}",
            text,
        )
        for month in sorted(set(months)):
            issues.append(LintIssue("english_month_in_native_text", "error", month))
    for match in re.finditer(
        r"\b(?:he/she|his/her|him/her|son/daughter|personally/on)\b", text, re.IGNORECASE
    ):
        issues.append(LintIssue("slash_alternative", "error", match[0]))
    for match in re.finditer(r"(?:Rs\.?|INR|₹)[  ]?(\d{5,})(?![\d,])", text):
        issues.append(LintIssue("ungrouped_amount", "error", match[0]))
    return issues


def lint_sections(sections: dict[str, str], language: str = "english") -> list[LintIssue]:
    issues = lint_text("\n".join(sections.values()), language)
    seen: set[str] = set()
    for paragraph in _paragraphs(sections):
        key = paragraph.casefold()
        if len(paragraph) >= 40 and key in seen:
            issues.append(LintIssue("duplicate_paragraph", "error", paragraph[:70]))
        seen.add(key)
    return issues


def foot_gaps(path: Path, top_margin_pt: float) -> list[float]:
    """Share of the printable height left empty under the text of every page but the last."""
    import pymupdf

    gaps = []
    with pymupdf.open(path) as document:  # type: ignore[no-untyped-call]
        for index, page in enumerate(document):
            if index == len(document) - 1:
                continue
            bottom = page.rect.height - top_margin_pt
            blocks = [b for b in page.get_text("blocks") if b[3] <= bottom]
            lowest = max((b[3] for b in blocks), default=top_margin_pt)
            gaps.append((bottom - lowest) / (bottom - top_margin_pt))
    return gaps


def lint_pdf(
    path: Path, language: str = "english", *, expect_letter: bool = False
) -> list[LintIssue]:
    import pymupdf

    from app.drafting.export import _LAYOUT

    with pymupdf.open(path) as document:  # type: ignore[no-untyped-call]
        pages = [page.get_text() for page in document]
    text = "\n".join(pages)
    issues = lint_text(text, language)
    for number, gap in enumerate(foot_gaps(path, _LAYOUT["margin_v"] * 72), start=1):
        if gap > MAX_FOOT_GAP_SHARE:
            issues.append(LintIssue("page_foot_gap", "error", f"page {number}: {gap:.0%} empty"))
    if expect_letter:
        for label in FORM_LABELS:
            if re.search(rf"^{re.escape(label)}$", text, re.MULTILINE):
                issues.append(LintIssue("form_label_printed", "error", label))
    if re.search(r"\bPage \d+ of \d+\b|पृष्ठ \d+ का \d+", text):
        issues.append(LintIssue("page_numbering_printed", "error", "Page N of M"))
    dates = len(re.findall(r"^(?:Date|दिनांक)\s*:", text, re.MULTILINE))
    if dates > 2:
        issues.append(LintIssue("date_repeated", "error", f"{dates} date lines"))
    return issues
