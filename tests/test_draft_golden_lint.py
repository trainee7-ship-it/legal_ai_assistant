"""Golden drafts must render clean: no slash alternatives, leaked form labels, page
numbering, large page-foot gaps, repeated Date lines or duplicate clauses.

To guard another draft, drop its {template_id, template_name, language, fields,
sections} JSON into tests/fixtures/draft_golden/ -- nothing else to write. Run
`python scripts/render_golden_drafts.py` for a contact sheet of all of them.
"""

import pytest

pytest.importorskip("pymupdf")

from app.drafting.document_lint import lint_sections, lint_text
from app.drafting.golden import load_fixtures, render_fixture

_FIXTURES = load_fixtures()


def test_there_are_golden_fixtures():
    assert len(_FIXTURES) >= 5


@pytest.mark.parametrize("name,fixture", _FIXTURES, ids=[name for name, _ in _FIXTURES])
def test_golden_draft_renders_without_lint_errors(tmp_path, name, fixture):
    issues = render_fixture(fixture, tmp_path / f"{name}.pdf")
    errors = [str(issue) for issue in issues if issue.severity == "error"]
    assert not errors, errors


def test_the_linter_catches_each_defect_it_exists_for():
    codes = {
        issue.code
        for issue in lint_text(
            "महोदय / महोदया, चेक 5 September 2026 को Rs. 150000 का था। son/daughter", "hindi"
        )
    }
    assert {"slash_alternative", "english_month_in_native_text", "ungrouped_amount"} <= codes
    paragraph = "That the tenant shall pay the monthly rent on or before the fifth of every month."
    assert any(
        issue.code == "duplicate_paragraph"
        for issue in lint_sections({"a": paragraph, "b": paragraph}, "english")
    )
    assert not lint_text("Sir/Madam, Rs. 15,000/- only", "english")
