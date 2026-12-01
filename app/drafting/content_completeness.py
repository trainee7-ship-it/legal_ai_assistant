"""Fact-based completeness and a soft page target across document languages."""

from __future__ import annotations

import re
import unicodedata
from typing import TypedDict


class ContentCheck(TypedDict):
    naturally_short: bool
    brief: bool
    recommended_fields: list[str]
    omitted_anchors: list[str]
    revision_needed: bool
    coverage: str
    missing_clause_topics: list[str]
    clause_coverage: dict[str, tuple[str, ...]]


# A grouped amount ("45,000", "1,20,000") is ONE anchor. Splitting it at the
# comma produced meaningless "45"/"000" anchors, which then looked "missing" and
# were appended to the document as a bare reference line.
_ANCHOR_TOKEN_RE = re.compile(r"\b(?:\d{1,3}(?:,\d{2,3})+|\d{2,}|[A-Z]{2,}[A-Z0-9/-]*)\b")


from app.drafting.quality_policy import canonical_text, contains_value
from app.drafting.templates.base import DraftField, DraftTemplateDefinition

PUBLIC_CONTENT_LABELS = {
    "content_details": "Details for a complete draft",
    "content_short": "This draft is brief; add relevant details to make it more complete",
    "content_coverage": "Check that all supplied details appear in the draft",
    "content_target": "Aim for at least two substantive pages when the supplied facts support it",
    "content_optional": "You may provide these details, state that none apply, or continue with a brief draft",
}

NARRATIVE_KEYS = {
    "facts",
    "terms",
    "information_sought",
    "expected_relief",
    "background_details",
    "chronology_details",
    "prior_actions",
    "available_documents",
    "supporting_documents",
    "defect_description",
}

_PILOT_INTAKE: dict[str, tuple[tuple[str, str, str], ...]] = {
    "legal_notice": (
        (
            "obligation_basis",
            "Contract, promise or legal duty relied upon",
            "दायित्व का अनुबंध, वचन या कानूनी आधार",
        ),
        (
            "breach_details",
            "Exact breach/default and when it occurred",
            "सटीक उल्लंघन/चूक और उसकी तिथि",
        ),
        (
            "prior_demand_response",
            "Earlier demand and the opposite party's response (or none)",
            "पूर्व मांग और सामने वाले पक्ष का उत्तर (या कोई नहीं)",
        ),
        ("loss_consequences", "Actual loss or consequence suffered", "हुई वास्तविक हानि या परिणाम"),
        (
            "anticipated_defence",
            "Likely reply or defence and your factual response",
            "संभावित उत्तर/बचाव और उसका तथ्यात्मक प्रत्युत्तर",
        ),
    ),
    "civil_plaint": (
        (
            "cause_of_action_date",
            "Date(s) when the cause of action arose",
            "वाद-कारण उत्पन्न होने की तिथि/तिथियां",
        ),
        (
            "jurisdiction_basis",
            "Facts supporting territorial and pecuniary jurisdiction",
            "क्षेत्रीय और आर्थिक अधिकारिता का तथ्यात्मक आधार",
        ),
        (
            "limitation_basis",
            "Limitation calculation and relevant dates",
            "परिसीमा की गणना और संबंधित तिथियां",
        ),
        (
            "court_fee_details",
            "Suit valuation and court-fee basis/status",
            "वाद मूल्यांकन और न्यायालय शुल्क का आधार/स्थिति",
        ),
        (
            "prior_demand_response",
            "Pre-suit demand and response (or none)",
            "वाद-पूर्व मांग और उत्तर (या कोई नहीं)",
        ),
        (
            "anticipated_defence",
            "Expected defence and facts/documents answering it",
            "संभावित बचाव और उसके उत्तर के तथ्य/दस्तावेज",
        ),
    ),
    "bail_application": (
        ("offences_alleged", "Offences/sections alleged in the FIR", "एफआईआर में आरोपित अपराध/धाराएं"),
        (
            "prosecution_allegations",
            "Prosecution's specific allegations and attributed role",
            "अभियोजन के विशिष्ट आरोप और बताई गई भूमिका",
        ),
        (
            "criminal_antecedents",
            "Previous criminal cases/convictions (or none)",
            "पूर्व आपराधिक मामले/दोषसिद्धि (या कोई नहीं)",
        ),
        (
            "investigation_status",
            "Investigation, recovery and charge-sheet status",
            "जांच, बरामदगी और आरोपपत्र की स्थिति",
        ),
        (
            "flight_tampering_facts",
            "Facts addressing flight risk, witnesses and evidence",
            "फरार होने, गवाहों और साक्ष्य संबंधी तथ्य",
        ),
        (
            "prior_bail_history",
            "Earlier bail applications/orders (or none)",
            "पूर्व जमानत आवेदन/आदेश (या कोई नहीं)",
        ),
    ),
    "service_agreement": (
        (
            "deliverables_milestones",
            "Deliverables, milestones and acceptance process",
            "डिलीवेरेबल, समय-सीमा और स्वीकृति प्रक्रिया",
        ),
        (
            "fees_payment_schedule",
            "Fees, taxes, invoicing and payment schedule",
            "शुल्क, कर, बिल और भुगतान अनुसूची",
        ),
        (
            "service_levels_remedies",
            "Service levels and remedy for deficient/delayed service",
            "सेवा स्तर और कमी/देरी का उपचार",
        ),
        (
            "ip_data_confidentiality",
            "IP ownership, data use and confidentiality rules",
            "बौद्धिक संपदा, डेटा उपयोग और गोपनीयता नियम",
        ),
        (
            "liability_indemnity",
            "Liability limits, exclusions and indemnity allocation",
            "दायित्व सीमा, अपवाद और क्षतिपूर्ति का बंटवारा",
        ),
        (
            "termination_exit",
            "Termination triggers, notice, handover and exit obligations",
            "समाप्ति के आधार, सूचना, हस्तांतरण और निकास दायित्व",
        ),
    ),
    "rent_agreement": (
        (
            "premises_description",
            "Complete premises description, fixtures and meter details",
            "परिसर, फिटिंग और मीटर का पूरा विवरण",
        ),
        (
            "permitted_use_occupants",
            "Permitted use and authorised occupants",
            "अनुमत उपयोग और अधिकृत निवासी",
        ),
        (
            "rent_escalation_payment",
            "Due date, payment mode, escalation and late-payment terms",
            "देय तिथि, भुगतान माध्यम, वृद्धि और विलंब शर्तें",
        ),
        (
            "maintenance_utilities",
            "Repairs, maintenance, utilities and society charges",
            "मरम्मत, रखरखाव, उपयोगिता और सोसायटी शुल्क",
        ),
        (
            "lockin_termination",
            "Lock-in, notice, termination and overstay terms",
            "लॉक-इन, सूचना, समाप्ति और अधिक ठहराव की शर्तें",
        ),
        (
            "deposit_refund_deductions",
            "Deposit refund timeline and permitted deductions",
            "जमा वापसी की समय-सीमा और अनुमत कटौतियां",
        ),
        (
            "registration_stamp_costs",
            "Registration, stamp duty and cost allocation",
            "पंजीकरण, स्टाम्प शुल्क और खर्च का बंटवारा",
        ),
    ),
}


def naturally_short(template: DraftTemplateDefinition) -> bool:
    return template.category == "Application" and bool(
        re.search(r"resignation|leave_application|certificate|acknowledg", template.draft_id)
    )


def intake_fields(template: DraftTemplateDefinition) -> list[DraftField]:
    if naturally_short(template):
        return []
    keys = {field.key for field in [*template.required_fields, *template.optional_fields]}
    fields = []
    if template.category != "Contract":
        fields.extend(
            [
                DraftField(
                    "background_details",
                    "Background and context (only what happened; state if none apply)",
                    "Background and context (only what happened; state if none apply)",
                    field_type="textarea",
                    required=False,
                ),
                DraftField(
                    "chronology_details",
                    "Sequence of events and dates (state if dates are unknown)",
                    "Sequence of events and dates (state if dates are unknown)",
                    field_type="textarea",
                    required=False,
                ),
                DraftField(
                    "prior_actions",
                    "Earlier requests, complaints or other steps and their responses (or none)",
                    "Earlier requests, complaints or other steps and their responses (or none)",
                    field_type="textarea",
                    required=False,
                ),
            ]
        )
    if not (keys & {"available_documents", "supporting_documents"}):
        fields.append(
            DraftField(
                "available_documents",
                "Supporting documents actually available (or none)",
                "Supporting documents actually available (or none)",
                field_type="textarea",
                required=False,
            )
        )
    fields.extend(
        DraftField(key, label, hindi_label, field_type="textarea", required=False)
        for key, label, hindi_label in _PILOT_INTAKE.get(template.draft_id, ())
    )
    if template.category == "Contract":
        from app.drafting.contract_clause_coverage import clause_topics

        fields.extend(
            DraftField(
                topic.key,
                topic.label + " (state the agreed position, or say none/not decided)",
                topic.hindi_label,
                field_type="textarea",
                required=False,
            )
            for topic in clause_topics(template.draft_id)
        )
    return [field for field in fields if field.key not in keys]


def information_extent(text: str) -> float:
    """Measure script-aware text density, never treating whitespace as content."""
    latin_words = len(re.findall(r"[A-Za-z]+", text))
    native_letters = sum(character.isalpha() and ord(character) > 127 for character in text)
    return latin_words + native_letters / 2.5


def content_check(
    template: DraftTemplateDefinition,
    fields: dict[str, str],
    sections: dict[str, str],
    language: str = "english",
) -> ContentCheck:
    supplied = "\n".join(
        value
        for key, value in fields.items()
        if key in NARRATIVE_KEYS
        or (
            (draft_field := template.get_field(key)) is not None
            and draft_field.field_type == "textarea"
            and not key.endswith("_address")
        )
    )
    from app.drafting.section_generation import substantive_text

    substantive = substantive_text(sections)
    missing = [
        field.key for field in intake_fields(template) if not fields.get(field.key, "").strip()
    ]
    body = canonical_text(substantive)
    anchors = set()
    for token in re.findall(r"(?<!\w)\d[\d,\u066c]*[A-Za-z]?(?!\w)", canonical_text(supplied)):
        # Numbered lists are structural; multi-digit dates, amounts and IDs
        # are substantive source anchors. Preserve native decimal digits.
        normalized = "".join(
            str(unicodedata.decimal(c)) if c.isdecimal() else c for c in token
        ).rstrip(",\u066c")
        if sum(c.isdigit() for c in normalized) >= 3:
            anchors.add(normalized)
    omitted = sorted(anchor for anchor in anchors if not contains_value(body, anchor))
    from app.drafting.substantive_depth import minimum_substantive_words

    minimum_words = minimum_substantive_words(template.category, template.draft_id, language)
    brief = (
        bool(sections)
        and information_extent(substantive) < minimum_words
    )
    contract_coverage: dict[str, tuple[str, ...]] = {
        "supplied": (),
        "covered": (),
        "missing": (),
        "unverified": (),
    }
    if template.category == "Contract":
        from app.drafting.contract_clause_coverage import clause_coverage

        contract_coverage = clause_coverage(template.draft_id, fields, sections, language)
    return {
        "naturally_short": naturally_short(template),
        "brief": brief,
        "recommended_fields": missing,
        "omitted_anchors": omitted,
        "revision_needed": bool(sections)
        and (bool(omitted) or brief or bool(contract_coverage["missing"])),
        "coverage": "\n".join(
            f"{field.key}: {field.label}"
            for field in template.all_fields()
            if fields.get(field.key, "").strip()
        ),
        "missing_clause_topics": list(contract_coverage["missing"]),
        "clause_coverage": contract_coverage,
    }


def restore_source_anchor_sentences(
    template: DraftTemplateDefinition,
    fields: dict[str, str],
    sections: dict[str, str],
    language: str = "english",
    *,
    preserve_fallback_narrative: bool = False,
) -> tuple[dict[str, str], tuple[str, ...]]:
    """Restore supplied source sentences whose exact anchors were lost.

    A section rewrite may preserve the meaning of a payment schedule while
    dropping its amount or percentages.  Rather than appending unexplained
    bare tokens, preserve the user's complete source sentence in a relevant
    substantive section.  No new wording or fact is invented here.
    """
    result = dict(sections)
    intake = {field.key: field for field in intake_fields(template)}
    eligible = (
        NARRATIVE_KEYS
        | set(intake)
        | {
            "fees_payment_schedule",
            "rent_escalation_payment",
            "deposit_refund_deductions",
            "registration_stamp_costs",
            "term_duration",
        }
    )
    restored: list[str] = []

    def destination(key: str) -> str:
        if template.category == "Contract":
            if any(term in key for term in ("termination", "lockin", "term_duration")):
                return "Term and Termination"
            return "Terms and Conditions"
        if key == "loss_consequences" and "Consequences" in result:
            return "Consequences"
        if key == "expected_relief":
            return next(
                (
                    heading
                    for heading in ("Prayer", "Demand", "Relief Sought", "Request")
                    if heading in result
                ),
                "Prayer" if template.category == "Pleading" else "Request",
            )
        for heading in ("Facts of the Case", "Facts", "Custody and Case Facts", "Statements"):
            if heading in result:
                return heading
        # Cleanup may remove an empty deterministic facts section after an
        # incompatible English textarea was suppressed.  Recreate the normal
        # semantic destination so preserved numeric/source anchors do not end
        # up in the address or introduction merely because it is the first
        # non-empty section.
        if template.category in {"Notice", "Complaint", "Pleading"}:
            return "Facts of the Case"
        return next((heading for heading, text in result.items() if text.strip()), "")

    for key, raw_value in fields.items():
        value = (raw_value or "").strip()
        if not value or key not in eligible:
            continue
        anchors = set(_ANCHOR_TOKEN_RE.findall(value))
        preserve_sentence = preserve_fallback_narrative and key in NARRATIVE_KEYS
        if not anchors and not preserve_sentence:
            continue
        full_text = "\n".join(result.values())
        if contains_value(full_text, value):
            continue
        missing = [anchor for anchor in anchors if not contains_value(full_text, anchor)]
        if not missing and not preserve_sentence:
            continue
        heading = destination(key)
        if not heading:
            continue
        field = template.get_field(key) or intake.get(key)
        label = field.label if field is not None else key.replace("_", " ").title()
        from app.drafting.language_quality import narrative_matches_language

        if language != "english" and not narrative_matches_language(value, language):
            # Preserve a conventional currency prefix with its amount (for
            # example ``Rs. 30000``), but never copy the surrounding English
            # narrative into a native-language fallback.
            safe_anchors: list[str] = []
            for anchor in missing:
                currency = re.search(
                    rf"\b(?:Rs\.?|INR|₹)\s*{re.escape(anchor)}\b",
                    value,
                    re.IGNORECASE,
                )
                safe_anchors.append(currency.group(0) if currency else anchor)
            reference_labels = {
                "hindi": "स्रोत संदर्भ",
                "tamil": "மூலக் குறிப்பு",
                "telugu": "మూల సూచన",
                "kannada": "ಮೂಲ ಉಲ್ಲೇಖ",
                "bengali": "উৎস উল্লেখ",
                "marathi": "स्रोत संदर्भ",
                "gujarati": "સ્રોત સંદર્ભ",
                "punjabi": "ਸਰੋਤ ਹਵਾਲਾ",
                "malayalam": "ഉറവിട സൂചന",
                "odia": "ଉତ୍ସ ସନ୍ଦର୍ଭ",
                "urdu": "ماخذ حوالہ",
                "assamese": "উৎস উল্লেখ",
            }
            label = reference_labels.get(language, label)
            sentence = f"{label}: {value if preserve_sentence else ', '.join(safe_anchors)}"
        else:
            sentence = f"{label}: {value}"
        if canonical_text(sentence) not in canonical_text(result.get(heading, "")):
            existing = result.get(heading, "").rstrip()
            result[heading] = f"{existing}\n\n{sentence}".strip()
        restored.extend(missing)
    return result, tuple(dict.fromkeys(restored))


def generation_guidance(template: DraftTemplateDefinition, fields: dict[str, str]) -> str:
    coverage = content_check(template, fields, {})["coverage"]
    clause_guidance = ""
    if template.category == "Contract":
        from app.drafting.contract_clause_coverage import clause_topics

        supplied_topics = [
            topic.label
            for topic in clause_topics(template.draft_id)
            if fields.get(topic.key, "").strip()
        ]
        clause_guidance = (
            "\nCONTRACT CLAUSE MATRIX: Create a distinct numbered clause for every supplied topic: "
            + ("; ".join(supplied_topics) if supplied_topics else "none additionally supplied")
            + ". Do not invent a commercial position for an unsupplied topic; leave it for intake/review."
        )
    return (
        "\nCONTENT COMPLETENESS POLICY: Preserve each supplied event and the user's degree of certainty. "
        "Explain the supplied background, chronology, earlier steps and responses, available evidence "
        "and precise requested outcome in distinct paragraphs. In agreements, cover only supplied "
        "payment obligations, dates, responsibilities and termination terms. Never invent details, "
        "evidence, follow-ups, deadlines, hardship, legal references or obligations to increase length. "
        "Use the document's language throughout. "
        + (
            "Aim for two substantive pages using confirmed details and relevant practical sections. "
            if naturally_short(template)
            else "Follow the category-specific substantive depth standard appended below. "
            "This is a content target, not permission to pad text, repeat paragraphs or change typography. "
        )
        + "Required source coverage:\n"
        + coverage
        + clause_guidance
    )
