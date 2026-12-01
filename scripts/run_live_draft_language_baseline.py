"""Run a bounded real-provider multilingual drafting baseline.

Seven cases intentionally cover every current structural family in Hindi,
plus the two languages whose exported samples previously had native titles
over English bodies.  This is a quality baseline, not a pass-only smoke test:
the command exits non-zero when the language auditor finds leakage.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from app.drafting.engine import LegalDraftEngine
from app.drafting.export import DocxDraftExporter, PdfDraftExporter, TxtDraftExporter
from app.drafting.language_quality import audit_language_quality
from app.drafting.matrix_qa import _extract_export_text, synthetic_fields
from app.drafting.templates import get_template
from app.drafting.title_translations import localized_title
from app.schemas.drafting import DraftPreviewRequest


CASES = (
    ("legal_notice", "hindi"),
    ("police_complaint", "hindi"),
    ("lost_document_affidavit", "hindi"),
    ("rti_application", "hindi"),
    ("rent_agreement", "hindi"),
    ("cheque_bounce_notice", "santali"),
    ("cheque_bounce_notice", "manipuri"),
)


async def run(output_dir: Path, languages: set[str] | None = None) -> list[dict[str, object]]:
    engine = LegalDraftEngine()
    exporters = {"txt": TxtDraftExporter(), "docx": DocxDraftExporter(), "pdf": PdfDraftExporter()}
    rows: list[dict[str, object]] = []
    selected_cases = [case for case in CASES if not languages or case[1] in languages]
    for template_id, language in selected_cases:
        template = get_template(template_id)
        if template is None:
            raise RuntimeError(f"Template not found: {template_id}")
        response = await engine.preview(DraftPreviewRequest(
            draft_id=template_id,
            language=language,
            fields=synthetic_fields(template, language),
        ))
        chat_findings = [item.__dict__ for item in audit_language_quality(response.full_text, language)]
        export_rows: list[dict[str, object]] = []
        for fmt, exporter in exporters.items():
            path = output_dir / "exports" / fmt / language / f"{template_id}.{fmt}"
            exported = exporter.export(localized_title(template, language), response.sections, path, language)
            text = _extract_export_text(exported, fmt)
            findings = [item.__dict__ for item in audit_language_quality(text, language)]
            export_rows.append({"format": fmt, "path": str(exported.resolve()), "findings": findings})
        rows.append({
            "template_id": template_id,
            "category": template.category,
            "language": language,
            "generation_mode": response.generation_mode,
            "generated_by_llm": response.generated_by_llm,
            "generation_error": response.generation_error,
            "word_count": response.word_count,
            "latency_ms": response.latency_ms,
            "chat_findings": chat_findings,
            "exports": export_rows,
        })
    return rows


def _markdown(rows: list[dict[str, object]], generated_at: str) -> str:
    modes = Counter(str(row["generation_mode"]) for row in rows)
    lines = [
        "# Live draft language baseline", "", f"Generated: {generated_at}",
        f"Cases: {len(rows)} | LLM: {modes['llm']} | Deterministic fallback: {modes['deterministic']}", "",
        "| Template | Language | Mode | Words | Chat | TXT | DOCX | PDF |", "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        exports = {str(item["format"]): item for item in row["exports"]}  # type: ignore[index]
        status = lambda findings: "FAIL" if findings else "PASS"
        lines.append(
            f"| {row['template_id']} | {row['language']} | {row['generation_mode']} | {row['word_count']} | "
            f"{status(row['chat_findings'])} | {status(exports['txt']['findings'])} | "
            f"{status(exports['docx']['findings'])} | {status(exports['pdf']['findings'])} |"
        )
    lines.extend(["", "## Findings", ""])
    for row in rows:
        lines.append(f"### {row['template_id']} / {row['language']}")
        lines.append("")
        if row["generation_error"]:
            lines.append(f"- Generation error: `{row['generation_error']}`")
        findings = row["chat_findings"]
        if not findings:
            lines.append("- Chat: PASS")
        else:
            for finding in findings:  # type: ignore[assignment]
                lines.append(f"- Chat `{finding['code']}`: {finding['detail']}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("output/draft-language-live-baseline"))
    parser.add_argument(
        "--languages",
        nargs="+",
        choices=sorted({language for _, language in CASES}),
        help="Optional language subset, for example: --languages hindi",
    )
    args = parser.parse_args()
    generated_at = datetime.now(UTC).isoformat()
    rows = asyncio.run(run(args.output_dir, set(args.languages) if args.languages else None))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": generated_at, "cases": rows}
    (args.output_dir / "results.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output_dir / "report.md").write_text(_markdown(rows, generated_at), encoding="utf-8")
    failures = sum(bool(row["chat_findings"]) for row in rows)
    print(json.dumps({"cases": len(rows), "language_failures": failures, "output": str(args.output_dir.resolve())}))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
