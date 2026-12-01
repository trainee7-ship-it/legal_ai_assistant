import pytest

from app.drafting.advocate_pilot_audit import (
    _INTAKE_GROUPS,
    PILOT_TEMPLATE_IDS,
    evaluate_advocate_pilot,
    unresolved_placeholder_sections,
)
from app.drafting.document_grammar import ConditionEvaluator, document_schema_registry
from app.drafting.templates import get_template


def _complete_fields(template_id: str) -> dict[str, str]:
    template = get_template(template_id)
    assert template is not None
    fields = {key: "Detailed verified account" for key in template.required_field_keys()}
    fields.update({key: "Detailed verified account" for key in _INTAKE_GROUPS[template_id]})
    return fields


@pytest.mark.parametrize("template_id", sorted(PILOT_TEMPLATE_IDS))
def test_complete_lawyer_grade_pilot_can_pass(template_id: str) -> None:
    template = get_template(template_id)
    assert template is not None
    grammar = document_schema_registry.for_template(template)
    context = {"fields": {}, "attachments": "", "family": grammar.document_family}
    evaluator = ConditionEvaluator()
    sections = {
        heading: " ".join(["substantive"] * 500)
        for heading in (
            spec.source_heading
            for spec in grammar.active_sections(context)
            if spec.is_required(context, evaluator)
        )
    }

    result = evaluate_advocate_pilot(
        template,
        _complete_fields(template_id),
        sections,
        language="english",
        generation_mode="llm",
        verified_legal_context="Verified primary legal source",
    )

    assert result.status == "PASS"
    assert result.score >= 85


def test_bail_audit_uses_criminal_bail_structure_not_civil_plaint_structure() -> None:
    template = get_template("bail_application")
    assert template is not None
    sections = {
        heading: " ".join(["substantive"] * 500)
        for heading in (
            "Court",
            "FIR / Case Details",
            "Parties",
            "Custody and Case Facts",
            "Grounds for Bail",
            "Prayer",
            "Signature",
        )
    }

    result = evaluate_advocate_pilot(
        template,
        _complete_fields("bail_application"),
        sections,
        language="english",
        generation_mode="llm",
        verified_legal_context="Verified primary legal source",
    )

    assert result.metrics["section_coverage"] == 1.0
    assert not any("Valuation and Court Fee" in item for item in result.critical_findings)
    assert not any("Limitation" in item for item in result.critical_findings)


def test_sparse_deterministic_pilot_fails_with_actionable_findings() -> None:
    template = get_template("civil_plaint")
    assert template is not None

    result = evaluate_advocate_pilot(
        template,
        {"facts": "Payment of 45000 remains due."},
        {"Facts of the Case": "Payment remains due."},
        language="english",
        generation_mode="deterministic",
    )

    assert result.status == "FAIL"
    assert result.score < 85
    assert any("Missing advocate intake" in item for item in result.critical_findings)
    assert any("Substantive depth" in item for item in result.critical_findings)
    assert any("Source anchors omitted" in item for item in result.critical_findings)


def test_pilot_accepts_engine_heading_aliases_and_indian_amount_format() -> None:
    template = get_template("civil_plaint")
    assert template is not None
    fields = _complete_fields("civil_plaint")
    fields["facts"] = "Goods worth Rs. 450000 were accepted."
    sections = {
        "Court": "Court details",
        "Cause Title": "A versus B",
        "Facts of the Case": "Goods worth Rs. 4,50,000 were accepted. "
        + " ".join(["substantive"] * 2600),
        "Cause of Action": "Cause stated.",
        "Jurisdiction": "Jurisdiction stated.",
        "Limitation": "Limitation stated.",
        "Valuation and Court Fee": "Valuation stated.",
        "Prayer": "Relief requested.",
        "Verification": "Verified.",
        "Signature Block": "Applicant",
    }

    result = evaluate_advocate_pilot(
        template,
        fields,
        sections,
        language="english",
        generation_mode="llm",
        verified_legal_context="Verified primary legal source",
    )

    assert result.metrics["section_coverage"] == 1.0
    assert result.metrics["source_anchor_coverage"] == 1.0
    assert not any("Source anchors omitted" in item for item in result.critical_findings)


def test_execution_blanks_are_not_unresolved_prose_placeholders() -> None:
    sections = {
        "Signatures": "Party A: __________\nParty B: __________",
        "Date": "__________",
        "Supporting Affidavit": "Deponent: __________\nSignature: __________",
        "Terms and Conditions": "The fee is payable within thirty days.",
    }
    assert unresolved_placeholder_sections(sections) == ()


def test_substantive_placeholder_is_reported_with_its_section() -> None:
    sections = {
        "Signature": "__________",
        "Grounds for Bail": "Insert date and [●] before filing.",
    }
    assert unresolved_placeholder_sections(sections) == ("Grounds for Bail",)
