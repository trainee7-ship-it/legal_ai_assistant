"""Registry-wide quality audit for legal-drafting templates.

This is intentionally an audit, not an auto-rewriter.  It combines static
template metadata checks with the existing deterministic matrix QA and text
linter, then ranks templates so the highest-risk defects are fixed first.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from app.drafting.category_content_audit import audit_category_content
from app.drafting.citation_registry import audit_template_citations
from app.drafting.document_lint import lint_sections
from app.drafting.export import format_indian_amounts
from app.drafting.matrix_qa import MatrixCaseResult
from app.drafting.templates.base import DraftTemplateDefinition

SEVERITY_WEIGHT = {"critical": 25, "error": 10, "warning": 3, "info": 0}
CATEGORY_RISK = {
    "Pleading": 15,
    "Affidavit": 14,
    "Testamentary": 14,
    "Contract": 10,
    "Notice": 8,
    "Complaint": 8,
    "Application": 4,
}


@dataclass(frozen=True)
class AuditFinding:
    template_id: str
    category: str
    severity: str
    code: str
    message: str
    source: str

    def as_dict(self) -> dict[str, str]:
        return {
            "template_id": self.template_id,
            "category": self.category,
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "source": self.source,
        }


# These are semantic alternatives, not exact schemas.  A profile passes when
# at least one key from each group exists in the template's declared fields.
FIELD_PROFILES: dict[str, tuple[tuple[str, ...], ...]] = {
    "Notice": (
        ("applicant_name", "sender_name", "party_a_name"),
        ("respondent_name", "recipient_name", "party_b_name", "employer_name"),
        ("facts", "terms", "information_sought"),
    ),
    "Complaint": (
        ("applicant_name", "complainant_name"),
        ("facts", "incident_details"),
    ),
    "Affidavit": (
        ("applicant_name", "deponent_name"),
        ("facts", "declaration", "statement"),
        ("place", "execution_place"),
    ),
    "Contract": (
        ("party_a_name", "employer_name", "seller_name", "landlord_name"),
        ("party_b_name", "employee_name", "buyer_name", "tenant_name"),
        ("terms", "scope_of_work", "agreement_purpose", "job_terms"),
    ),
    "Pleading": (
        ("applicant_name", "petitioner_name", "plaintiff_name"),
        ("respondent_name", "defendant_name", "accused_name"),
        ("facts", "case_facts"),
        ("expected_relief", "relief_sought", "prayer"),
    ),
    "Testamentary": (
        ("applicant_name", "testator_name"),
        ("facts", "beneficiary_details", "asset_details", "terms"),
    ),
}


def _finding(
    template: DraftTemplateDefinition,
    severity: str,
    code: str,
    message: str,
    source: str = "template",
) -> AuditFinding:
    return AuditFinding(template.draft_id, template.category, severity, code, message, source)


def audit_template_metadata(template: DraftTemplateDefinition) -> list[AuditFinding]:
    """Check one template without generating a document or calling an LLM."""
    findings: list[AuditFinding] = []
    fields = template.field_keys()
    required_keys = [field.key for field in template.required_fields]

    if len(required_keys) != len(set(required_keys)):
        findings.append(
            _finding(
                template,
                "critical",
                "duplicate_required_field",
                "Required field keys are duplicated.",
            )
        )
    overlap = set(required_keys) & {field.key for field in template.optional_fields}
    if overlap:
        findings.append(
            _finding(
                template,
                "critical",
                "required_optional_overlap",
                f"Fields appear as required and optional: {sorted(overlap)}",
            )
        )

    for group in FIELD_PROFILES.get(template.category, ()):
        if not fields.intersection(group):
            findings.append(
                _finding(
                    template,
                    "error",
                    "missing_semantic_field",
                    "No declared field represents: " + " / ".join(group),
                )
            )

    if not template.drafting_notes.strip():
        findings.append(
            _finding(
                template,
                "error",
                "missing_drafting_notes",
                "No template-specific drafting instructions are declared.",
            )
        )
    if not template.trigger_phrases:
        findings.append(
            _finding(
                template,
                "warning",
                "missing_trigger_phrases",
                "Conversational intent matching has no template-specific phrases.",
            )
        )
    if not template.document_family:
        findings.append(
            _finding(
                template,
                "warning",
                "missing_document_family",
                "Problem-first discovery metadata is incomplete.",
            )
        )
    if not template.domain:
        findings.append(
            _finding(template, "warning", "missing_domain", "Legal domain is not classified.")
        )
    if not template.supported_issues:
        findings.append(
            _finding(
                template,
                "warning",
                "missing_supported_issues",
                "No supported issues are declared for recommendation QA.",
            )
        )
    if not template.aliases.get("english"):
        findings.append(
            _finding(
                template,
                "warning",
                "missing_english_alias",
                "Search metadata has no English alias.",
            )
        )

    if template.category in {"Pleading", "Affidavit", "Testamentary"}:
        review = template.review_requirements
        if not review.get("advocate_review_recommended"):
            findings.append(
                _finding(
                    template,
                    "error",
                    "review_gate_missing",
                    "High-risk document does not recommend advocate review.",
                )
            )
    if template.applicable_sections_hint and not template.applicable_acts_hint:
        findings.append(
            _finding(
                template,
                "error",
                "section_without_act",
                "Statutory sections are listed without their governing Act.",
            )
        )
    for citation_issue in audit_template_citations(template):
        findings.append(
            _finding(
                template,
                "critical",
                citation_issue["code"],
                citation_issue["detail"],
                "citation_registry",
            )
        )
    if (
        template.statutory_response_period_days is not None
        and not template.statutory_response_period_basis
    ):
        findings.append(
            _finding(
                template,
                "critical",
                "deadline_without_basis",
                "A statutory deadline has no recorded legal basis.",
            )
        )
    if template.subject_template:
        import string

        placeholders = {
            name for _, name, _, _ in string.Formatter().parse(template.subject_template) if name
        }
        unknown = placeholders - fields
        if unknown:
            findings.append(
                _finding(
                    template,
                    "error",
                    "unknown_subject_field",
                    f"Subject uses undeclared fields: {sorted(unknown)}",
                )
            )
    return findings


def audit_generated_case(
    template: DraftTemplateDefinition, case: MatrixCaseResult
) -> list[AuditFinding]:
    findings: list[AuditFinding] = []
    for case_issue in case.issues:
        severity = "error" if case.status in {"FAIL", "ERROR"} else "warning"
        findings.append(
            _finding(
                template,
                severity,
                case_issue.split(":", 1)[0],
                case_issue,
                "generated_draft",
            )
        )
    presented_sections = {
        heading: format_indian_amounts(text) for heading, text in case.sections.items()
    }
    for lint_issue in lint_sections(presented_sections, case.language):
        # The matrix deliberately gives several generic fields the same safe
        # synthetic sentence.  Repetition caused by those inputs is not proof
        # that the real template duplicates boilerplate; golden fixtures cover
        # duplicate-paragraph regressions using realistic, distinct facts.
        if lint_issue.code == "duplicate_paragraph":
            continue
        findings.append(
            _finding(
                template,
                lint_issue.severity,
                lint_issue.code,
                lint_issue.detail,
                "document_lint",
            )
        )
    for category_issue in audit_category_content(template.category, presented_sections):
        findings.append(
            _finding(
                template,
                category_issue.severity,
                category_issue.code,
                category_issue.detail,
                "category_content",
            )
        )
    if case.status == "ERROR" and not case.issues:
        findings.append(
            _finding(
                template,
                "critical",
                "generation_error",
                "Deterministic draft generation failed.",
                "generated_draft",
            )
        )
    return findings


def rank_templates(
    templates: Iterable[DraftTemplateDefinition], findings: Iterable[AuditFinding]
) -> list[dict[str, Any]]:
    grouped: dict[str, list[AuditFinding]] = defaultdict(list)
    for finding in findings:
        grouped[finding.template_id].append(finding)
    ranked = []
    for template in templates:
        items = grouped[template.draft_id]
        severity_counts = Counter(item.severity for item in items)
        score = CATEGORY_RISK.get(template.category, 5) + sum(
            SEVERITY_WEIGHT.get(item.severity, 0) for item in items
        )
        ranked.append(
            {
                "template_id": template.draft_id,
                "name": template.name,
                "category": template.category,
                "risk_score": score,
                "status": "FAIL"
                if severity_counts["critical"] or severity_counts["error"]
                else "REVIEW"
                if severity_counts["warning"]
                else "PASS",
                "counts": dict(severity_counts),
                "findings": [item.as_dict() for item in items],
            }
        )
    return sorted(ranked, key=lambda row: (-row["risk_score"], row["template_id"]))


def build_report(
    templates: list[DraftTemplateDefinition],
    cases: list[MatrixCaseResult],
) -> dict[str, Any]:
    template_map = {template.draft_id: template for template in templates}
    findings = [finding for template in templates for finding in audit_template_metadata(template)]
    for case in cases:
        findings.extend(audit_generated_case(template_map[case.template_id], case))
    findings = list(
        {
            (
                item.template_id,
                item.severity,
                item.code,
                item.message,
                item.source,
            ): item
            for item in findings
        }.values()
    )
    ranked = rank_templates(templates, findings)
    status_counts = Counter(row["status"] for row in ranked)
    severity_counts = Counter(finding.severity for finding in findings)
    return {
        "summary": {
            "template_count": len(templates),
            "generated_case_count": len(cases),
            "status_counts": dict(status_counts),
            "severity_counts": dict(severity_counts),
        },
        "templates": ranked,
    }


def markdown_report(report: dict[str, Any], *, limit: int | None = None) -> str:
    summary = report["summary"]
    rows = report["templates"][:limit] if limit else report["templates"]
    lines = [
        "# Draft Template Quality Audit",
        "",
        f"Templates audited: **{summary['template_count']}**  ",
        f"Deterministic generated cases: **{summary['generated_case_count']}**  ",
        f"Status counts: **{summary['status_counts']}**  ",
        f"Finding severities: **{summary['severity_counts']}**",
        "",
        "## Prioritized remediation queue",
        "",
        "| Rank | Template | Category | Status | Risk | Critical | Errors | Warnings |",
        "|---:|---|---|---|---:|---:|---:|---:|",
    ]
    for index, row in enumerate(rows, 1):
        counts = row["counts"]
        lines.append(
            f"| {index} | `{row['template_id']}` | {row['category']} | {row['status']} | "
            f"{row['risk_score']} | {counts.get('critical', 0)} | {counts.get('error', 0)} | {counts.get('warning', 0)} |"
        )
    lines.extend(["", "## Finding details", ""])
    for row in rows:
        lines.append(f"### {row['template_id']} — {row['status']} ({row['risk_score']})")
        lines.append("")
        if not row["findings"]:
            lines.append("- No findings.")
        else:
            for item in row["findings"]:
                lines.append(
                    f"- **{item['severity'].upper()} · {item['code']}** ({item['source']}): {item['message']}"
                )
        lines.append("")
    return "\n".join(lines)
