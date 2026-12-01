"""Visual QA helpers for the registry-wide PDF draft matrix."""

from __future__ import annotations

import base64
import html
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.drafting.document_lint import lint_pdf
from app.drafting.high_risk_content import missing_required_clause_labels
from app.drafting.language_quality import audit_language_quality
from app.drafting.substantive_depth import minimum_substantive_words, standard_for


@dataclass(frozen=True)
class PdfMatrixResult:
    template_id: str
    template_name: str
    category: str
    path: str
    page_count: int
    word_count: int
    status: str
    issues: tuple[dict[str, str], ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "template_id": self.template_id,
            "template_name": self.template_name,
            "category": self.category,
            "path": self.path,
            "page_count": self.page_count,
            "word_count": self.word_count,
            "status": self.status,
            "issues": list(self.issues),
        }


def inspect_pdf(
    path: Path,
    *,
    template_id: str,
    template_name: str,
    category: str,
    word_count: int,
    expect_letter: bool,
    language: str = "english",
) -> PdfMatrixResult:
    import pymupdf

    issues: list[dict[str, str]] = []
    page_texts: list[str] = []
    with pymupdf.open(path) as document:  # type: ignore[no-untyped-call]
        page_count = len(document)
        for index, page in enumerate(document, 1):
            text = " ".join(page.get_text().split())
            page_texts.append(text)
            if len(text) < 40:
                issues.append(
                    {
                        "severity": "error",
                        "code": "near_empty_page",
                        "detail": f"Page {index} has only {len(text)} extracted characters.",
                    }
                )
            blocks = page.get_text("blocks")
            for block in blocks:
                x0, y0, x1, y1 = block[:4]
                if x0 < -1 or y0 < -1 or x1 > page.rect.width + 1 or y1 > page.rect.height + 1:
                    issues.append(
                        {
                            "severity": "error",
                            "code": "text_outside_page",
                            "detail": f"Page {index} contains a text block outside the page boundary.",
                        }
                    )
                    break
    for issue in lint_pdf(path, language, expect_letter=expect_letter):
        severity = issue.severity
        if (
            issue.code == "slash_alternative"
            and language == "hindi"
            and any("\u0900" <= character <= "\u097f" for character in issue.detail)
        ):
            continue
        if issue.code == "page_foot_gap":
            disposition = classify_foot_gap(issue.detail, page_texts)
            if disposition == "ignore":
                continue
            severity = disposition
        issues.append({"severity": severity, "code": issue.code, "detail": issue.detail})
    extracted_text = " ".join(page_texts)
    for finding in audit_language_quality(
        extracted_text,
        language,
        protected_words={"qa", "road", "new", "delhi", "example", "test"},
    ):
        issues.append(
            {
                "severity": "error",
                "code": finding.code,
                "detail": finding.detail,
            }
        )
    missing_clauses = (
        missing_required_clause_labels(template_id, extracted_text)
        if language in {"english", "hinglish"}
        else ()
    )
    if missing_clauses:
        issues.append(
            {
                "severity": "warning",
                "code": "missing_required_clause_groups",
                "detail": ", ".join(missing_clauses),
            }
        )
    minimum_words = minimum_substantive_words(category, template_id, language)
    depth_standard = standard_for(category, template_id)
    if word_count < minimum_words:
        issues.append(
            {
                "severity": "error",
                "code": "substantive_depth_below_minimum",
                "detail": (
                    f"{category} has {word_count} words; minimum is {minimum_words} words "
                    f"for approximately {depth_standard.minimum_pages} substantive pages."
                ),
            }
        )
    unique = {(item["severity"], item["code"], item["detail"]): item for item in issues}
    issues = list(unique.values())
    status = (
        "FAIL"
        if any(item["severity"] == "error" for item in issues)
        else "REVIEW"
        if issues
        else "PASS"
    )
    return PdfMatrixResult(
        template_id,
        template_name,
        category,
        str(path),
        page_count,
        word_count,
        status,
        tuple(issues),
    )


def classify_foot_gap(detail: str, page_texts: list[str]) -> str:
    """Distinguish broken flow from deliberate court-bundle page boundaries."""
    import re

    match = re.search(r"page (\d+): (\d+)% empty", detail)
    if not match:
        return "error"
    page_index = int(match.group(1)) - 1
    empty_share = int(match.group(2))
    if not 0 <= page_index < len(page_texts):
        return "error"
    text = page_texts[page_index]
    next_text = page_texts[page_index + 1] if page_index + 1 < len(page_texts) else ""
    if "COURT FILING INDEX" in text:
        return "ignore"
    if "न्यायालयीन दाखिला अनुक्रमणिका" in text:
        return "ignore"
    if "Signature Block" in text and "AFFIDAVIT IN SUPPORT" in next_text:
        return "ignore"
    if "हस्ताक्षर" in text and "याचिका के समर्थन में शपथपत्र" in next_text:
        return "ignore"
    # A gap at or below one quarter of the page is ordinary pagination, not
    # evidence of a broken flow. Slightly larger gaps remain reviewable.
    if empty_share <= 25:
        return "ignore"
    return "warning" if empty_share <= 30 else "error"


def summary(results: list[PdfMatrixResult]) -> dict[str, Any]:
    return {
        "pdf_count": len(results),
        "page_count": sum(item.page_count for item in results),
        "status_counts": dict(Counter(item.status for item in results)),
        "category_counts": dict(Counter(item.category for item in results)),
        "issue_counts": dict(Counter(issue["code"] for item in results for issue in item.issues)),
    }


def markdown_report(results: list[PdfMatrixResult]) -> str:
    totals = summary(results)
    lines = [
        "# PDF Draft Visual Audit",
        "",
        f"PDFs: **{totals['pdf_count']}**  ",
        f"Pages: **{totals['page_count']}**  ",
        f"Statuses: **{totals['status_counts']}**  ",
        f"Issues: **{totals['issue_counts']}**",
        "",
        "| Template | Category | Pages | Words | Status | Findings |",
        "|---|---|---:|---:|---|---|",
    ]
    for item in sorted(
        results,
        key=lambda row: (
            row.status != "FAIL",
            row.status != "REVIEW",
            row.category,
            row.template_id,
        ),
    ):
        findings = "; ".join(issue["code"] for issue in item.issues) or "-"
        lines.append(
            f"| `{item.template_id}` | {item.category} | {item.page_count} | {item.word_count} | {item.status} | {findings} |"
        )
    return "\n".join(lines) + "\n"


def _page_images(path: Path) -> str:
    import pymupdf

    images = []
    with pymupdf.open(path) as document:  # type: ignore[no-untyped-call]
        for page in document:
            png = page.get_pixmap(dpi=52, alpha=False).tobytes("png")
            encoded = base64.b64encode(png).decode("ascii")
            images.append(f'<img loading="lazy" src="data:image/png;base64,{encoded}">')
    return "".join(images)


def html_contact_sheet(results: list[PdfMatrixResult]) -> str:
    grouped: dict[str, list[PdfMatrixResult]] = defaultdict(list)
    for item in results:
        grouped[item.category].append(item)
    sections = []
    for category in sorted(grouped):
        cards = []
        for item in sorted(grouped[category], key=lambda row: (row.status, row.template_id)):
            findings = (
                "".join(
                    f'<li class="{issue["severity"]}">{html.escape(issue["code"])}: {html.escape(issue["detail"])}</li>'
                    for issue in item.issues
                )
                or "<li>No automated findings</li>"
            )
            cards.append(
                f'<article class="{item.status.lower()}"><h3>{html.escape(item.template_name)}</h3>'
                f"<p><code>{html.escape(item.template_id)}</code> · {item.page_count} pages · {item.word_count} words · <b>{item.status}</b></p>"
                f'<ul>{findings}</ul><div class="pages">{_page_images(Path(item.path))}</div></article>'
            )
        sections.append(f"<section><h2>{html.escape(category)}</h2>{''.join(cards)}</section>")
    return (
        "<!doctype html><meta charset='utf-8'><title>PDF Draft Visual Audit</title>"
        "<style>body{font:14px system-ui;margin:20px;background:#f4f5f7;color:#1d2433}"
        "section{margin:0 0 32px}article{background:white;padding:14px;margin:12px 0;border-left:6px solid #2f855a;border-radius:6px}"
        "article.review{border-color:#d69e2e}article.fail{border-color:#c53030}.pages{display:flex;gap:8px;overflow:auto;padding:8px 0}"
        "img{height:390px;border:1px solid #a0aec0;background:white}.error{color:#b91c1c}.warning{color:#975a16}code{background:#edf2f7;padding:2px 4px}</style>"
        + "".join(sections)
    )
