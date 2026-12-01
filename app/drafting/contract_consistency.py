"""Deterministic consistency and overreach guards for final contract text."""

from __future__ import annotations

import re

from app.drafting.localized_dates import format_localized_date


def clean_contract_inconsistencies(
    sections: dict[str, str], fields: dict[str, str], language: str
) -> dict[str, str]:
    """Remove contradictions introduced while expanding contract clauses.

    This pass does not author new commercial terms. It only prevents a known
    start-date/expiry contradiction and replaces self-help repossession
    language with a neutral due-process qualification.
    """
    result = dict(sections)
    premises = (fields.get("rented_premises_address") or "").strip()
    if premises and not (fields.get("ownership_basis") or "").strip():
        # Do not infer title from the role label "Landlord" or from an
        # address. Keeping the supplied premises identifier alone is safe in
        # every document language and cannot create an ownership admission.
        result["Recitals"] = premises
    if language == "hindi":
        # Numeric rupees remain authoritative if model-produced Hindi
        # amount-in-words wording contains the invalid "पॉइंट" transliteration.
        result = {
            heading: re.sub(r"\s*\([^)]*पॉइंट[^)]*\)", "", text) for heading, text in result.items()
        }
    if language != "english":
        return result

    start = (fields.get("tenancy_start_date") or "").strip()
    if start:
        try:
            from datetime import date

            display_start = format_localized_date(date.fromisoformat(start), language)
        except ValueError:
            display_start = start
        escaped = re.escape(display_start)
        for heading, text in result.items():
            # A commencement date is not an expiry date. Keep the agreed
            # duration without guessing/calendar-calculating an end date.
            text = re.sub(
                rf"(?i)\b((?:natural\s+)?expir(?:y|ation)(?:\s+date)?)(?:\s+on|\s+of)?\s+{escaped}\b",
                r"\1 of the agreed term",
                text,
            )
            text = re.sub(
                rf"(?i)(upon\s+the\s+expiration\s+of\s+the\s+[^.,;]{{0,100}}?)\s+on\s+{escaped}\b",
                r"\1",
                text,
            )
            result[heading] = text

    for heading, text in result.items():
        # The supplied right to take lawful action for serious misuse does
        # not support unilateral repossession or bypassing mandatory notice.
        text = re.sub(
            r"(?is)[^.\n]*\brepossess(?:ion)?\b[^.\n]*\bwithout\b[^.\n]*\bnotice\b[^.\n]*\.",
            " The affected party may seek such lawful relief as is available, subject to applicable law and due process.",
            text,
        )
        result[heading] = re.sub(r"[ \t]{2,}", " ", text).strip()
    return result
