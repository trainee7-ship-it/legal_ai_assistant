from dataclasses import replace

from app.drafting.matrix_qa import MatrixCaseResult
from app.drafting.template_quality_audit import (
    audit_template_metadata,
    build_report,
    markdown_report,
)
from app.drafting.templates import get_template


def test_high_risk_template_without_review_gate_is_flagged():
    template = replace(
        get_template("affidavit"),
        review_requirements={
            "jurisdiction_check": False,
            "limitation_check": False,
            "court_fee_check": False,
            "advocate_review_recommended": False,
        },
    )
    codes = {finding.code for finding in audit_template_metadata(template)}
    assert "review_gate_missing" in codes


def test_report_ranks_errors_and_renders_markdown():
    template = get_template("legal_notice")
    case = MatrixCaseResult(
        template_id=template.draft_id,
        category=template.category,
        language="english",
        support_level="full",
        status="FAIL",
        issues=("missing_section:Facts of the Case",),
        sections={"Subject": "Synthetic subject"},
        full_text="Synthetic subject",
    )
    report = build_report([template], [case])
    assert report["summary"]["template_count"] == 1
    assert report["templates"][0]["status"] == "FAIL"
    rendered = markdown_report(report)
    assert "Prioritized remediation queue" in rendered
    assert "missing_section" in rendered
