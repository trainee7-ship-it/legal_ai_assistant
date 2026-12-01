"""Generate and visually audit one English PDF for every draft template."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.windows_runtime import repair_windows_host_env

repair_windows_host_env()

from app.drafting import advocate_register
from app.drafting.engine import LegalDraftEngine
from app.drafting.export import PdfDraftExporter, export_options_for_template
from app.drafting.matrix_qa import run_matrix_sync
from app.drafting.pdf_matrix_report import (
    html_contact_sheet,
    inspect_pdf,
    markdown_report,
    summary,
)
from app.drafting.templates import list_templates
from app.drafting.title_translations import localized_title


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--language", default="english")
    parser.add_argument("--reuse-pdfs", action="store_true")
    args = parser.parse_args()
    language = args.language.strip().lower()
    suffix = "" if language == "english" else f"_{language}"
    output = ROOT / "output" / "pdf" / f"draft_visual_audit{suffix}"
    pdf_dir = output / "pdfs"
    pdf_dir.mkdir(parents=True, exist_ok=True)
    templates = list_templates()
    template_map = {item.draft_id: item for item in templates}
    cases = run_matrix_sync(LegalDraftEngine(), (language,))
    exporter = PdfDraftExporter()
    results = []
    for index, case in enumerate(cases, 1):
        template = template_map[case.template_id]
        destination = pdf_dir / f"{index:03}_{template.draft_id}.pdf"
        options = export_options_for_template(template)
        options = replace(
            options,
            template_id=template.draft_id,
            flowing_letter=template.category == "Notice"
            or template.draft_id in advocate_register.FLOWING_LETTER_DRAFTS
            or options.flowing_letter,
        )
        if not args.reuse_pdfs or not destination.exists():
            exporter.export(
                localized_title(template, language),
                case.sections,
                destination,
                language,
                options,
            )
        results.append(
            inspect_pdf(
                destination,
                template_id=template.draft_id,
                template_name=template.name,
                category=template.category,
                word_count=len(case.full_text.split()),
                expect_letter=options.flowing_letter,
                language=language,
            )
        )
        print(f"{index:03}/101 {results[-1].status:6} {template.draft_id}")
    payload = {"summary": summary(results), "results": [item.as_dict() for item in results]}
    (output / "report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output / "report.md").write_text(markdown_report(results), encoding="utf-8")
    (output / "contact_sheet.html").write_text(html_contact_sheet(results), encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    return 1 if payload["summary"]["status_counts"].get("FAIL") else 0


if __name__ == "__main__":
    raise SystemExit(main())
