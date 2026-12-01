"""Content-driven agreement presentation, without page or word targets."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date

from app.drafting.localized_dates import format_localized_date
from app.drafting.quality_policy import PUBLIC_LABELS, contains_value
from app.drafting.templates.base import DraftTemplateDefinition
from app.drafting.workflow_localization import workflow_text

PUBLIC_LAYOUT_LABELS = {
    "rented_premises": "Rented Premises",
    "agreement_overview": "Agreement Details",
    "landlord": "Landlord",
    "tenant": "Tenant",
    "sign_here": "Signature",
    "residential_use": "Residential Use",
    "rent_clause": "Monthly Rent",
    "deposit_clause": "Security Deposit",
    "utilities_clause": "Utilities",
    "maintenance_clause": "Maintenance",
    "subletting_clause": "Subletting",
    "duration_clause": "Duration",
    "termination_clause": "Termination",
    "agreement_terms_intro": "NOW THIS AGREEMENT RECORDS THE FOLLOWING TERMS:",
    "premises_statement": "The premises covered by this agreement are situated at {address}.",
}


def traditional_clause_text(text: str, language: str) -> str:
    """Remove presentation-only clause captions, preserving numbered prose."""
    captions = [
        workflow_text(key, language)
        for key in (
            "residential_use",
            "rent_clause",
            "deposit_clause",
            "utilities_clause",
            "maintenance_clause",
            "subletting_clause",
            "duration_clause",
            "termination_clause",
        )
    ]
    pattern = r"(?m)^(\d+[.)]\s*)(?:" + "|".join(re.escape(value) for value in captions) + r"):\s*"
    result = re.sub(pattern, r"\1", text)
    if language == "english":
        result = re.sub(
            r"(?m)^(\d+[.)]\s*)(The|This|Either)(\s)",
            lambda match: match[1] + "That " + match[2].lower() + match[3],
            result,
        )
    return result


def _single_date_line(signatures: str) -> str:
    """One Place/Date for the whole agreement, not another blank "Date:" under each signatory."""
    kept, seen_date = [], False
    for line in signatures.splitlines():
        if (
            re.match(r"^\s*[^\W\d_][^:]{0,20}:\s*_{4,}\s*$", line)
            and "ignature" not in line
            and seen_date
        ):
            continue
        if re.match(r"^\s*[^\W\d_][^:]{0,20}:\s*(?:_{4,}|\S.*)$", line) and "ignature" not in line:
            seen_date = seen_date or "Date" in line or "दिनांक" in line
        kept.append(line)
    return "\n".join(kept)


def _restates_a_stated_value(body: str, paragraph: str, clauses: Mapping[str, str]) -> bool:
    """True for an appended "Label: value." line whose value an existing clause already states."""
    match = re.match(r"^(?:[^:\n]{2,40}:\s*)?[^:\n]{2,50}:\s*([^\n:]{2,60}?)\.?$", body)
    if not match:
        return False
    value = " ".join(match[1].split()).casefold()
    others = " ".join(
        " ".join(text.split()).casefold().replace(" ".join(paragraph.split()).casefold(), "")
        for text in clauses.values()
    )
    return value in others


def localized_dates(text: str, language: str) -> str:
    def replace(match: re.Match[str]) -> str:
        try:
            return format_localized_date(date.fromisoformat(match.group(0)), language)
        except ValueError:
            return match.group(0)

    return re.sub(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)", replace, text)


def prepare_agreement(
    template: DraftTemplateDefinition,
    fields: dict[str, str],
    sections: dict[str, str],
    language: str,
) -> dict[str, str]:
    if template.category != "Contract":
        return sections
    from app.drafting.public_localization import localized_public

    result = {heading: localized_dates(text, language) for heading, text in sections.items()}
    if "Signatures" in result:
        result["Signatures"] = _single_date_line(result["Signatures"])
    clause_text: dict[str, str] = {
        heading: result[heading]
        for heading in (
            "Terms and Conditions",
            "Term and Termination",
            "Governing Law and Jurisdiction",
        )
        if heading in result
    }
    neutral = localized_public(
        "wrapper:legal_confirmation", language, PUBLIC_LABELS["legal_confirmation"]
    )
    if result.get("Governing Law and Jurisdiction") == neutral:
        result.pop("Governing Law and Jurisdiction")
    number = 0
    for heading in (
        "Terms and Conditions",
        "Term and Termination",
        "Governing Law and Jurisdiction",
    ):
        if heading not in result:
            continue
        paragraphs = []
        for paragraph in re.split(r"\n\n+|\n(?=\d+[.)]\s)", result[heading]):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            # An appended ISO commencement field repeats the supplied start
            # date already used in the duration clause.
            if (
                fields.get("tenancy_start_date")
                and ":" in paragraph
                and contains_value(paragraph, fields["tenancy_start_date"])
                and contains_value(
                    result.get("Term and Termination", ""), fields["tenancy_start_date"]
                )
                and heading != "Term and Termination"
            ):
                continue
            body = re.sub(r"^\d+[.)]\s*", "", paragraph)
            if _restates_a_stated_value(body, paragraph, clause_text):
                continue
            number += 1
            title = ""
            if template.draft_id == "rent_agreement":
                # Section semantics outrank incidental values. A termination
                # clause can mention rent/deposit without becoming a
                # "Monthly Rent" or "Security Deposit" clause.
                if heading == "Term and Termination":
                    if re.search(
                        r"terminat|notice|vacant possession|handover", body, re.IGNORECASE
                    ):
                        title = "termination_clause"
                    elif fields.get("term_duration") and contains_value(
                        body, fields["term_duration"]
                    ):
                        title = "duration_clause"
                elif fields.get("monthly_rent_amount") and contains_value(
                    body, fields["monthly_rent_amount"]
                ):
                    title = "rent_clause"
                elif fields.get("security_deposit_amount") and contains_value(
                    body, fields["security_deposit_amount"]
                ):
                    title = "deposit_clause"
                elif fields.get("rented_premises_address") and contains_value(
                    body, fields["rented_premises_address"]
                ):
                    title = "rented_premises"
                elif re.search(r"residential", body, re.IGNORECASE):
                    title = "residential_use"
                elif re.search(r"electricity|water bill", body, re.IGNORECASE):
                    title = "utilities_clause"
                elif re.search(r"repairs?|upkeep|maintenance", body, re.IGNORECASE):
                    title = "maintenance_clause"
                elif re.search(r"sublet", body, re.IGNORECASE):
                    title = "subletting_clause"
            prefix = workflow_text(title, language) + ": " if title else ""
            # Idempotent when a saved draft is re-exported.
            if prefix and body.startswith(prefix):
                body = body[len(prefix) :]
            paragraphs.append(f"{number}. {prefix}{body}")
        result[heading] = "\n\n".join(paragraphs)
    return result


def overview(
    template: DraftTemplateDefinition, fields: dict[str, str], language: str
) -> tuple[tuple[str, str], ...]:
    if template.category != "Contract":
        return ()
    from app.drafting.field_label_translations import localized_field_label

    rows = []
    for key in (
        "party_a_name",
        "party_b_name",
        "rented_premises_address",
        "monthly_rent_amount",
        "security_deposit_amount",
        "tenancy_start_date",
        "term_duration",
    ):
        field = template.get_field(key)
        value = fields.get(key, "").strip()
        if field and value:
            rows.append(
                (
                    localized_field_label(template.draft_id, field, language),
                    localized_dates(value, language),
                )
            )
    return tuple(rows)
