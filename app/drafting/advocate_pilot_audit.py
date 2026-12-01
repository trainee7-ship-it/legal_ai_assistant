"""Lawyer-style evaluation rubric for the five advocate pilot drafts."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from app.drafting import native_grammars as _native_grammars  # noqa: F401
from app.drafting.document_grammar import ConditionEvaluator, document_schema_registry
from app.drafting.quality_policy import contains_value
from app.drafting.substantive_depth import minimum_substantive_words
from app.drafting.templates.base import DraftTemplateDefinition

PILOT_TEMPLATE_IDS = frozenset(
    {"legal_notice", "civil_plaint", "bail_application", "service_agreement", "rent_agreement"}
)

_INTAKE_GROUPS: dict[str, tuple[str, ...]] = {
    "legal_notice": (
        "obligation_basis",
        "breach_details",
        "prior_demand_response",
        "loss_consequences",
        "anticipated_defence",
    ),
    "civil_plaint": (
        "cause_of_action_date",
        "jurisdiction_basis",
        "limitation_basis",
        "court_fee_details",
        "prior_demand_response",
        "anticipated_defence",
    ),
    "bail_application": (
        "offences_alleged",
        "prosecution_allegations",
        "criminal_antecedents",
        "investigation_status",
        "flight_tampering_facts",
        "prior_bail_history",
    ),
    "service_agreement": (
        "deliverables_milestones",
        "fees_payment_schedule",
        "service_levels_remedies",
        "ip_data_confidentiality",
        "liability_indemnity",
        "termination_exit",
    ),
    "rent_agreement": (
        "premises_description",
        "permitted_use_occupants",
        "rent_escalation_payment",
        "maintenance_utilities",
        "lockin_termination",
        "deposit_refund_deductions",
        "registration_stamp_costs",
    ),
}

_PLACEHOLDER_RE = re.compile(
    r"\b(?:sample value|not provided|tbd|to be decided|insert (?:date|name|amount)|lorem ipsum)\b"
    r"|\[(?:●|x{2,}|insert[^\]]*)\]|_{3,}",
    re.IGNORECASE,
)
_EXECUTION_PLACEHOLDER_HEADINGS = frozenset(
    {
        "Date",
        "Place",
        "Signature",
        "Signature Block",
        "Signatures",
        "Witnesses",
        "Witness Attestation",
        "Supporting Affidavit",
        "Verification",
        "Parties",
        "Cause Title",
    }
)


def unresolved_placeholder_sections(sections: dict[str, str]) -> tuple[str, ...]:
    """Find real drafting placeholders, excluding legitimate execution blanks.

    An unsigned agreement is expected to contain blank signature/date lines;
    those are execution fields, not unfinished AI prose. A placeholder inside
    facts, grounds, clauses or reliefs remains a genuine quality finding.
    """
    return tuple(
        heading
        for heading, text in sections.items()
        if heading not in _EXECUTION_PLACEHOLDER_HEADINGS and _PLACEHOLDER_RE.search(text or "")
    )


@dataclass(frozen=True)
class AdvocatePilotResult:
    template_id: str
    score: int
    status: str
    critical_findings: tuple[str, ...]
    findings: tuple[str, ...]
    metrics: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_advocate_pilot(
    template: DraftTemplateDefinition,
    fields: dict[str, str],
    sections: dict[str, str],
    *,
    language: str,
    generation_mode: str,
    verified_legal_context: str = "",
) -> AdvocatePilotResult:
    if template.draft_id not in PILOT_TEMPLATE_IDS:
        raise ValueError(f"Not an advocate pilot template: {template.draft_id}")
    score = 0
    findings: list[str] = []
    critical: list[str] = []

    intake_keys = _INTAKE_GROUPS[template.draft_id]
    supplied = [key for key in intake_keys if fields.get(key, "").strip()]
    intake_ratio = len(supplied) / len(intake_keys)
    score += round(30 * intake_ratio)
    if intake_ratio < 1:
        missing = sorted(set(intake_keys) - set(supplied))
        critical.append("Missing advocate intake: " + ", ".join(missing))

    # Audit the same template-specific grammar used for generation. The old
    # category skeleton incorrectly required civil-plaint sections such as
    # valuation/court fee and limitation in a regular bail application.
    grammar = document_schema_registry.for_template(template)
    grammar_context = {
        "fields": fields,
        "attachments": fields.get("available_documents", ""),
        "family": grammar.document_family,
        "forum_type": grammar.forum_type,
    }
    evaluator = ConditionEvaluator()
    expected_sections = tuple(
        spec.source_heading
        for spec in grammar.active_sections(grammar_context)
        if spec.is_required(grammar_context, evaluator)
    )
    heading_aliases = {
        "Facts": ("Facts", "Facts of the Case", "Custody and Case Facts"),
        "Signature": ("Signature", "Signature Block", "Signatures"),
    }
    present = [
        heading
        for heading in expected_sections
        if any(
            sections.get(candidate, "").strip()
            for candidate in heading_aliases.get(heading, (heading,))
        )
    ]
    structure_ratio = len(present) / len(expected_sections)
    score += round(15 * structure_ratio)
    if structure_ratio < 1:
        critical.append(
            "Missing structural sections: "
            + ", ".join(sorted(set(expected_sections) - set(present)))
        )

    full_text = "\n".join(sections.values())
    word_count = len(full_text.split())
    minimum_words = minimum_substantive_words(template.category, template.draft_id, language)
    depth_ratio = min(1.0, word_count / minimum_words) if minimum_words else 1.0
    score += round(25 * depth_ratio)
    if word_count < minimum_words:
        critical.append(f"Substantive depth {word_count}/{minimum_words} words")

    narrative_values = [
        value.strip()
        for key, value in fields.items()
        if key in {"facts", "expected_relief", "terms", "available_documents", *intake_keys}
        and value.strip()
    ]
    anchor_tokens = {
        token
        for value in narrative_values
        for token in re.findall(r"\b(?:\d{2,}|[A-Z]{2,}[A-Z0-9/-]*)\b", value)
    }
    # Match equivalent Indian/international number formatting as the shared
    # drafting checks do: 450000, 4,50,000 and native-script digits represent
    # the same supplied anchor.
    covered = {token for token in anchor_tokens if contains_value(full_text, token)}
    coverage_ratio = len(covered) / len(anchor_tokens) if anchor_tokens else 1.0
    score += round(15 * coverage_ratio)
    if coverage_ratio < 1:
        critical.append("Source anchors omitted: " + ", ".join(sorted(anchor_tokens - covered)))

    placeholder_sections = unresolved_placeholder_sections(sections)
    if not placeholder_sections:
        score += 5
    else:
        findings.append(
            "Unresolved placeholder text remains in: " + ", ".join(placeholder_sections)
        )

    if generation_mode == "llm":
        score += 5
    else:
        critical.append("Deterministic fallback used instead of full generation")
    if verified_legal_context.strip() or template.category == "Contract":
        score += 5
    else:
        findings.append("No verified legal context attached")

    score = min(100, score)
    status = "PASS" if score >= 85 and not critical else "FAIL"
    return AdvocatePilotResult(
        template.draft_id,
        score,
        status,
        tuple(critical),
        tuple(findings),
        {
            "word_count": word_count,
            "minimum_words": minimum_words,
            "intake_complete": len(supplied) == len(intake_keys),
            "section_coverage": round(structure_ratio, 3),
            "source_anchor_coverage": round(coverage_ratio, 3),
            "generation_mode": generation_mode,
            "placeholder_sections": placeholder_sections,
        },
    )
