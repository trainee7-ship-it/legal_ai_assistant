"""Golden drafts: recorded draft sections rendered through the real export pipeline.

Shared by `scripts/render_golden_drafts.py` (contact sheet) and
`tests/test_draft_golden_lint.py`, so the script a person looks at and the test that
guards it can never disagree. Fixtures live in tests/fixtures/draft_golden/*.json as
{template_id, template_name, language, fields, sections}.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.drafting.document_lint import LintIssue, lint_pdf, lint_sections

FIXTURE_DIR = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "draft_golden"


def load_fixtures() -> list[tuple[str, dict[str, Any]]]:
    return [
        (path.stem, json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(FIXTURE_DIR.glob("*.json"))
    ]


def prepared_sections(fixture: dict[str, Any]) -> dict[str, str]:
    """The sections exactly as `LegalDraftEngine.export` hands them to an exporter."""
    from app.drafting.agreement_layout import prepare_agreement
    from app.drafting.document_facts import prepare_document_facts
    from app.drafting.export import _localized_sections
    from app.drafting.templates import get_template

    template = get_template(fixture["template_id"])
    if template is None:
        raise ValueError(f"Unknown golden-draft template: {fixture['template_id']}")
    fields = fixture.get("fields", {})
    language = fixture["language"]
    sections = prepare_agreement(template, fields, dict(fixture["sections"]), language)
    sections = prepare_document_facts(template, sections, fields, language)
    return _localized_sections(sections, language)


def render_fixture(fixture: dict[str, Any], destination: Path) -> list[LintIssue]:
    from app.drafting.export import PdfDraftExporter, export_options_for_template
    from app.drafting.templates import get_template
    from app.drafting.title_translations import localized_title

    template = get_template(fixture["template_id"])
    if template is None:
        raise ValueError(f"Unknown golden-draft template: {fixture['template_id']}")
    language = fixture["language"]
    options = export_options_for_template(template)
    sections = prepared_sections(fixture)
    PdfDraftExporter().export(
        localized_title(template, language), sections, destination, language, options
    )
    return [
        *lint_sections(sections, language),
        *lint_pdf(destination, language, expect_letter=options.flowing_letter),
    ]
