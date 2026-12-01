"""Shared, local review controls for every template and document language.

No draft text is sent to an additional cloud reviewer. Catalogue hints are
not source evidence, and absence of a finding is not advocate approval.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import date
from functools import lru_cache
from typing import Any

from app.drafting.templates.base import DraftField, DraftTemplateDefinition

PUBLIC_LABELS = {
    "review_pending": "Review pending",
    "facts_changed": "Facts changed",
    "supplied_facts": "Details supplied by you",
    "legal_reference_review": "Legal references require source verification",
    "language_review": "Language review",
    "native_review_pending": "Review by a fluent speaker is pending",
    "unsupported_fact": "This statement requires confirmation against your details",
    "critical_review": "Resolve these details before signing or submitting",
    "legal_confirmation": "Any applicable legal requirements must be checked against verified sources and the supplied facts before use.",
}


def canonical_text(value: str) -> str:
    """Match equivalent numeric scripts/spacing, retaining word boundaries."""
    result = []
    for character in unicodedata.normalize("NFKC", value):
        try:
            result.append(str(unicodedata.decimal(character)))
        except (TypeError, ValueError):
            result.append(character.casefold())
    text = "".join(result)
    text = re.sub(r"(?<=\d)[,\u066c](?=\d)", "", text)
    return " ".join(text.split())


def contains_value(text: str, value: str) -> bool:
    normalized = canonical_text(value)
    if not normalized:
        return True
    haystack = canonical_text(text)
    if re.search(r"(?<!\w)" + re.escape(normalized) + r"(?!\w)", haystack):
        return True
    # Explicit dates can legitimately be displayed in a localized format.
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", normalized):
        year, month, day = normalized.split("-")
        if re.search(rf"(?<!\d)0?{int(day)}[-/.]0?{int(month)}[-/.]{year}(?!\d)", haystack):
            return True
        return any(form in haystack for form in _localized_date_forms(normalized))
    return False


@lru_cache(maxsize=512)
def _localized_date_forms(value: str) -> tuple[str, ...]:
    from app.drafting.localized_dates import format_localized_date
    from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES

    try:
        parsed = date.fromisoformat(value)
    except ValueError:
        return ()
    return tuple(
        canonical_text(format_localized_date(parsed, language))
        for language in SUPPORTED_WORKFLOW_LANGUAGES
    )


def confirmation_fields(template: DraftTemplateDefinition) -> list[DraftField]:
    """Relevant questions are data-driven, never inferred from a user's name."""
    additions = []
    keys = {field.key for field in [*template.required_fields, *template.optional_fields]}
    if template.category in {"Contract", "Testamentary", "Pleading", "Affidavit"}:
        additions.append(
            DraftField(
                "execution_date",
                "Intended signing date (YYYY-MM-DD, or not yet decided)",
                "Intended signing date (YYYY-MM-DD, or not yet decided)",
                required=False,
            )
        )
    if (
        "designation" in keys and template.domain == "employment"
    ) or template.draft_id == "resignation_letter":
        additions.append(
            DraftField(
                "employer_name",
                "Employer or organisation name",
                "Employer or organisation name",
                required=False,
            )
        )
    if any(key.endswith("_amount") for key in keys):
        additions.append(
            DraftField(
                "payment_status",
                "Payment status: what has been paid, what is still payable, or not yet confirmed",
                "Payment status: what has been paid, what is still payable, or not yet confirmed",
                field_type="textarea",
                required=False,
            )
        )
    if template.category == "Contract" and any(
        "premises" in key or "property" in key for key in keys
    ):
        additions.append(
            DraftField(
                "ownership_basis",
                "Basis of authority to let or transfer the property (or not yet confirmed)",
                "Basis of authority to let or transfer the property (or not yet confirmed)",
                required=False,
            )
        )
    return additions


def critical_missing(template: DraftTemplateDefinition, fields: dict[str, str]) -> list[str]:
    needed = template.required_field_keys() | {field.key for field in confirmation_fields(template)}
    # Explicitly undecided facts remain visible in review; they are not treated
    # as evidence supporting a completed transaction or ownership assertion.
    undecided = {
        "unknown",
        "not confirmed",
        "not yet confirmed",
        "not yet decided",
        "undecided",
        "[unconfirmed]",
    }
    return sorted(
        key
        for key in needed
        if not fields.get(key, "").strip()
        or canonical_text(fields[key]) in undecided
        or re.fullmatch(r"[_\s-]+", fields[key])
    )


_LAW_CUES = re.compile(
    r"\b(?:Act|Code|Sanhita|Adhiniyam|Section|Article|registration|registered|mandatory|jurisdiction)\b"
    r"|अधिनियम|संहिता|धारा|पंजीकरण|আইন|সংহিতা|ধাৰা|ধারা|சட்டம்|பிரிவு|చట్టం|సెక్షన్"
    r"|ಕಾಯಿದೆ|ಕಲಂ|നിയമം|અધિનિયમ|ધારા|ਧਾਰਾ|دفعہ|ଅଧିନିୟମ|ଧାରା",
    re.IGNORECASE,
)


def reference_findings(sections: dict[str, str], evidence: str = "") -> list[dict[str, str]]:
    """Flag external legal claims without evidence, including contracts.

    This never calls a list of template hints 'verified'. Semantic legal
    sections catch unsupported references even in scripts without a cue list.
    """
    findings = []
    from app.drafting.public_localization import _CACHE

    neutral = {
        PUBLIC_LABELS["legal_confirmation"],
        *(value for (_, key), value in _CACHE.items() if key == "wrapper:legal_confirmation"),
    }
    for heading, text in sections.items():
        if text in neutral:
            continue
        semantic_legal = heading in {
            "Legal Position",
            "Legal Grounds",
            "Governing Law and Jurisdiction",
        }
        normalized_text = canonical_text(text)
        provision = re.search(
            r"(?:sections?|articles?|धारा|ধাৰা|ধারা|பிரிவு|సెక్షన్|ಕಲಂ|ધારા|ਧਾਰਾ|دفعہ|ଧାରା)\s*\d",
            normalized_text,
        )
        statute_year = re.search(r"(?<!\d)(?:18\d{2}|19\d{2}|20[0-2]\d)(?!\d)", normalized_text)
        legal_claim = text.strip() and (
            semantic_legal or (_LAW_CUES.search(text) and (provision or statute_year))
        )
        numbers = re.findall(r"\d+[A-Za-z]?", canonical_text(text))
        supported = (
            bool(evidence.strip())
            and bool(numbers)
            and all(contains_value(evidence, number) for number in numbers)
        )
        if legal_claim and not supported:
            findings.append(
                {
                    "section": heading,
                    "category": "unverified_legal_reference",
                    "severity": "critical",
                    "excerpt": text[:240],
                    "detail": "legal_reference_review",
                }
            )
    return findings


def source_value_findings(
    template: DraftTemplateDefinition, sections: dict[str, str], fields: dict[str, str]
) -> list[dict[str, str]]:
    body = "\n".join(sections.values())
    result = []
    for field in template.all_fields():
        if field.key.endswith(("_name", "_address", "_amount", "_number")) or field.field_type in {
            "tel",
            "email",
        }:
            value = fields.get(field.key, "").strip()
            if value and not contains_value(body, value):
                result.append(
                    {
                        "section": "",
                        "category": "source_value_changed",
                        "severity": "critical",
                        "field": field.key,
                        "excerpt": value,
                        "detail": "facts_changed",
                    }
                )
    return result


def clean_generated_sections(
    sections: dict[str, str],
    fields: dict[str, str],
    language: str,
    legal_context: str,
    template: DraftTemplateDefinition,
    preparation_date: str = "",
) -> dict[str, str]:
    """Remove ungrounded legal boilerplate without touching supplied facts."""
    from app.drafting.public_localization import localized_public

    result = dict(sections)
    grounded = bool(legal_context.strip()) and legal_context.strip() != "None retrieved."
    # Models can put an external-law essay in a factual clause instead of a
    # semantic legal section. Remove only those sentences, retaining adjacent
    # facts/relief and any external reference the user explicitly supplied.
    if not grounded:
        supplied = canonical_text("\n".join(fields.values()))
        for heading, text in list(result.items()):
            paragraphs = []
            for paragraph in text.split("\n\n"):
                kept = []
                for sentence in re.split(r"(?<=[.!?।۔])\s+", paragraph):
                    normalized = canonical_text(sentence)
                    # Only a year the user did not supply makes this look like
                    # an invented statute reference: "arrested on 3 May 2026 ...
                    # registered vide FIR 245/2026" repeats the user's own
                    # dates and must not be stripped (fresh audit 2026-10-14).
                    unsupplied_year = any(
                        year not in supplied
                        for year in re.findall(
                            r"(?<!\d)(?:18\d{2}|19\d{2}|20[0-2]\d)(?!\d)", normalized
                        )
                    )
                    statutory_reference = bool(_LAW_CUES.search(sentence) and unsupplied_year)
                    # The Subject's citation comes from the template's own
                    # authored hints, not from a model, so an empty retrieval
                    # does not make it an invented one. It is still reported
                    # by `reference_findings` for review, never "verified".
                    template_cited = heading == "Subject" and any(
                        canonical_text(hint) in normalized
                        for hint in (
                            *template.applicable_sections_hint,
                            *template.applicable_acts_hint,
                        )
                    )
                    if statutory_reference and normalized not in supplied and not template_cited:
                        if heading == "Subject":
                            # A subject is one line naming the document. Do not
                            # rebuild it from "Label: value" fragments; the
                            # empty result falls back to the localized title.
                            continue
                        from app.drafting.field_label_translations import localized_field_label

                        for field in template.all_fields():
                            value = fields.get(field.key, "").strip()
                            if (
                                value
                                and (
                                    field.field_type != "textarea" or field.key.endswith("_address")
                                )
                                and contains_value(sentence, value)
                            ):
                                kept.append(
                                    f"{localized_field_label(template.draft_id, field, language)}: {value}."
                                )
                        continue
                    kept.append(sentence)
                retained = " ".join(kept).strip()
                if retained and not re.fullmatch(r"\d+[.)]?", retained):
                    paragraphs.append(retained)
            if paragraphs:
                result[heading] = "\n\n".join(paragraphs)
            elif heading == "Legal Position":
                result.pop(heading)
            elif heading == "Subject":
                from app.drafting.title_translations import localized_title

                result[heading] = localized_title(template, language)
            else:
                result[heading] = localized_public(
                    "wrapper:legal_confirmation", language, PUBLIC_LABELS["legal_confirmation"]
                )
    for heading in ("Legal Position", "Legal Grounds", "Governing Law and Jurisdiction"):
        if heading not in result:
            continue
        if not grounded:
            if heading == "Legal Position":
                result.pop(heading)
            else:
                result[heading] = localized_public(
                    "wrapper:legal_confirmation", language, PUBLIC_LABELS["legal_confirmation"]
                )
    if "Parties" in result and not fields.get("execution_date", "").strip() and preparation_date:
        # A party-identification block does not need an invented signing date.
        result["Parties"] = result["Parties"].replace(preparation_date, "________")
    if (
        "Recitals" in result
        and fields.get("rented_premises_address")
        and not fields.get("ownership_basis", "").strip()
    ):
        result["Recitals"] = fields["rented_premises_address"]
    # Employment/personal letters need no external-law essay even if a
    # retriever found unrelated material. The prompt also enforces this.
    return result


def remove_duplicate_supplemental_fields(
    sections: dict[str, str],
    template: DraftTemplateDefinition,
    fields: dict[str, str],
    language: str,
) -> dict[str, str]:
    """Remove appended label/value paragraphs already presented in the draft.

    Never remove narrative sentences, evidence, addresses shared by two parties
    or signing blocks. This targets the engine's own supplemental particulars.
    """
    from app.drafting.field_label_translations import localized_field_label

    result = dict(sections)
    identity = "\n".join(
        text
        for heading, text in sections.items()
        if heading
        in {
            "To",
            "Recipient",
            "Applicant Details",
            "Complainant Details",
            "Sender Details",
            "Parties",
        }
    )
    duplicates = set()
    for field in template.all_fields():
        value = fields.get(field.key, "").strip()
        existing = identity
        if field.key == "expected_relief" and template.category == "Notice":
            existing = sections.get("Prayer", "")
        if value and contains_value(existing, value):
            duplicates.add(
                canonical_text(
                    f"{localized_field_label(template.draft_id, field, language)}: {value}"
                ).rstrip(".।۔")
            )
    for heading in {"Request", "Facts of the Case", "Introduction", "Terms and Conditions"} & set(
        result
    ):
        paragraphs = [
            paragraph
            for paragraph in result[heading].split("\n\n")
            if canonical_text(paragraph).rstrip(".।۔") not in duplicates
        ]
        if paragraphs:
            result[heading] = "\n\n".join(paragraphs)
    return result


def review_metadata(
    template: DraftTemplateDefinition,
    sections: dict[str, str],
    fields: dict[str, str],
    language: str,
    findings: list[dict[str, str]],
    generation_mode: str = "llm",
) -> dict[str, Any]:
    from app.drafting.language_quality import audit_language_quality
    from app.drafting.public_localization import localized_public
    from app.drafting.workflow_localization import workflow_labels

    body = "\n".join(sections.values())
    for value in fields.values():
        if value:
            body = body.replace(value, " ")
    language_findings = list(audit_language_quality(body, language)) if sections else []
    missing = critical_missing(template, fields)
    extra = [*source_value_findings(template, sections, fields)] if sections else []
    labels = workflow_labels(language)
    from app.drafting.content_completeness import content_check

    completeness = content_check(template, fields, sections, language)
    from app.drafting.field_label_translations import localized_field_label

    if completeness["brief"]:
        extra.append(
            {
                "section": "",
                "category": "content_brief",
                "severity": "critical",
                "excerpt": "",
                "detail": "content_short",
            }
        )
    if completeness["omitted_anchors"]:
        extra.append(
            {
                "section": "",
                "category": "content_coverage",
                "severity": "critical",
                "excerpt": ", ".join(completeness["omitted_anchors"]),
                "detail": "content_coverage",
            }
        )
    if generation_mode == "deterministic":
        extra.append(
            {
                "section": "",
                "category": "generation_degraded",
                "severity": "critical",
                "excerpt": "",
                "detail": "critical_review",
            }
        )
    for item in language_findings:
        extra.append(
            {
                "section": "",
                "category": "language_quality",
                "severity": "critical",
                "excerpt": body[:240],
                "detail": "language_review",
            }
        )
    all_findings = [*findings, *extra]
    critical_categories = {
        "unsupported_figure",
        "unsupported_conclusion",
        "unverified_citation",
        "unverified_legal_reference",
        "source_value_changed",
        "confirmation_required",
        "language_quality",
        "unsupported_fact",
    }
    critical = [
        item
        for item in all_findings
        if item.get("severity") == "critical" or item.get("category") in critical_categories
    ]
    return {
        "review_status": "pending" if missing or critical else "checks_passed",
        "critical_missing_fields": missing,
        "native_review_status": "pending",
        "review_findings": [
            {
                **item,
                "detail": localized_public("source:" + item["detail"], language, item["detail"])
                if template.draft_id == "divorce_petition"
                and item.get("category") == "confirmation_required"
                and item.get("field")
                and item.get("detail")
                else labels.get(item.get("detail", ""), labels["unsupported_fact"]),
            }
            for item in all_findings
        ],
        "supplied_facts": dict(fields),
        "content_status": "short_document"
        if completeness["naturally_short"]
        else "coverage_review"
        if completeness["omitted_anchors"]
        else "brief"
        if completeness["brief"]
        else "collecting"
        if not sections
        else "complete",
        "content_missing_fields": completeness["recommended_fields"],
        "content_questions": [
            localized_field_label(template.draft_id, field, language)
            for key in completeness["recommended_fields"]
            if (field := template.get_field(key)) is not None
        ],
    }
