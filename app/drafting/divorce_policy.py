"""Conservative divorce intake and rendering, independent of model wording."""

import re

from app.drafting.heading_translations import translated_heading
from app.drafting.public_localization import localized_public

PUBLIC_TEXT = {
    "Petitioner 1": "याचिकाकर्ता 1",
    "Petitioner 2": "याचिकाकर्ता 2",
    "Petitioner": "याचिकाकर्ता",
    "AND": "और",
    "Joint Petition for Divorce by Mutual Consent": "आपसी सहमति से तलाक की संयुक्त याचिका",
    "Contested Divorce Petition": "विवादित तलाक याचिका",
    "[Competent court to be confirmed]": "[सक्षम न्यायालय का नाम पुष्टि के बाद भरें]",
    "We, both petitioners, verify that the factual statements in this petition are true to our knowledge and belief.": "हम दोनों याचिकाकर्ता सत्यापित करते हैं कि इस याचिका में दिए गए तथ्य हमारी जानकारी और विश्वास के अनुसार सत्य हैं।",
    "I verify that the factual statements in this petition are true to my knowledge and belief.": "मैं सत्यापित करता/करती हूं कि इस याचिका में दिए गए तथ्य मेरी जानकारी और विश्वास के अनुसार सत्य हैं।",
}


def public_text(text: str, language: str) -> str:
    if language == "hindi":
        return PUBLIC_TEXT.get(text, text)
    return str(localized_public("source:" + text, language, text))


def divorce_mode(fields: dict[str, str]) -> str:
    """Only explicit consent selects the joint branch; absence is unknown."""
    value = fields.get("divorce_consent", "").strip().casefold()
    if re.search(r"\b(?:contested|oppose[sd]?|not agree|does not agree)\b|सहमत नहीं", value):
        return "contested"
    if re.search(r"\b(?:mutual(?: consent)?|both (?:are )?agree|both consent)\b|दोनों सहमत", value):
        return "mutual"
    return "unknown"


def review_items(fields: dict[str, str]) -> list[tuple[str, str]]:
    checks = {
        "divorce_consent": "Confirm whether both spouses freely agree or the divorce is contested.",
        "marriage_law": "Confirm the law under which the marriage was solemnized/registered.",
        "separation_date": "Confirm the date from which the spouses have lived separately.",
        "children_details": "Confirm children and custody/visitation arrangements, or none.",
        "maintenance_settlement": "Confirm maintenance/alimony arrangements, none, or not decided.",
        "property_settlement": "Confirm property/stridhan arrangements, none, or not decided.",
        "pending_proceedings": "Confirm pending proceedings and their agreed handling, or none.",
        "settlement_agreement": "Confirm any settlement agreement, none, or not decided.",
        "jurisdiction_basis": "Confirm the facts supporting the proposed court's territorial jurisdiction.",
        "court_name": "Confirm the competent court; the matter district alone does not establish jurisdiction.",
        "court_fee_details": "Confirm applicable court fee and payment status before filing.",
        "execution_date": "Confirm the intended signing date before signing.",
    }
    undecided = {
        "unknown",
        "not decided",
        "not yet decided",
        "not confirmed",
        "not yet confirmed",
        "undecided",
    }
    return [
        (key, detail)
        for key, detail in checks.items()
        if not fields.get(key, "").strip() or fields[key].strip().casefold() in undecided
    ]


def prepare_divorce(
    sections: dict[str, str], fields: dict[str, str], language: str
) -> dict[str, str]:
    """Apply party/closing invariants and keep unsupported review notes outside the petition."""
    result = dict(sections)
    mutual = divorce_mode(fields) == "mutual"

    def label(text: str) -> str:
        return public_text(text, language)

    if divorce_mode(fields) != "unknown":
        result["Title"] = label(
            "Joint Petition for Divorce by Mutual Consent"
            if mutual
            else "Contested Divorce Petition"
        )
    if mutual:
        result["Cause Title"] = (
            f"{fields.get('applicant_name', '________')}\n{fields.get('applicant_address', '')}\n"
            + (f"{fields['applicant_mobile']}\n" if fields.get("applicant_mobile") else "")
            + label("Petitioner 1")
            + "\n\n"
            + label("AND")
            + "\n\n"
            + f"{fields.get('respondent_name', '________')}\n{fields.get('respondent_address', '')}\n"
            + label("Petitioner 2")
        )
    # Neither a selected district nor a model-invented court establishes competence.
    court = fields.get("court_name", "").strip()
    confirmed = (
        court
        and fields.get("jurisdiction_basis", "").strip()
        and not any(
            value.casefold() in {"unknown", "not decided", "not confirmed", "not yet confirmed"}
            for value in (court, fields.get("jurisdiction_basis", ""))
        )
    )
    result["Court"] = court if confirmed else label("[Competent court to be confirmed]")
    for heading, key in (
        ("Jurisdiction", "jurisdiction_basis"),
        ("Valuation and Court Fee", "court_fee_details"),
    ):
        if fields.get(key, "").strip() and fields[key].strip().casefold() not in {
            "unknown",
            "not decided",
            "not confirmed",
        }:
            result[heading] = fields[key]
        else:
            result.pop(heading, None)
    result.pop("Limitation", None)
    # Marriage itself is not automatically a pleaded cause of action.
    result.pop("Cause of Action", None)
    if mutual:
        result["Verification"] = label(
            "We, both petitioners, verify that the factual statements in this petition are true to our knowledge and belief."
        )
    else:
        result["Verification"] = label(
            "I verify that the factual statements in this petition are true to my knowledge and belief."
        )
    execution_date = fields.get("execution_date", "").strip()
    if "execution_date" in dict(review_items(fields)):
        execution_date = ""
    signing = [
        f"{translated_heading('Place', language)}: {fields.get('place', '') or '________'}",
        f"{translated_heading('Date', language)}: {execution_date or '________'}",
        "",
    ]
    signing.extend(
        [
            "________________",
            fields.get("applicant_name", "________"),
            label("Petitioner 1" if mutual else "Petitioner"),
        ]
    )
    if mutual:
        signing.extend(
            [
                "",
                "________________",
                fields.get("respondent_name", "________"),
                label("Petitioner 2"),
            ]
        )
    result["Signature Block"] = "\n".join(signing)
    # Preserve supplied settlement particulars in both LLM and fallback
    # paths. "None" is the user's answer, never an inferred waiver.
    from app.drafting.field_label_translations import localized_field_label
    from app.drafting.quality_policy import contains_value
    from app.drafting.templates import get_template

    template = get_template("divorce_petition")
    facts = result.get("Facts of the Case", "")
    for key in (
        "marriage_law",
        "separation_date",
        "last_shared_residence",
        "children_details",
        "maintenance_settlement",
        "property_settlement",
        "pending_proceedings",
        "settlement_agreement",
    ):
        value = fields.get(key, "").strip()
        field = template.get_field(key) if template else None
        if (
            value
            and field
            and value.casefold()
            not in {
                "unknown",
                "not decided",
                "not confirmed",
                "not yet decided",
                "not yet confirmed",
            }
        ):
            # Check the labeled value, since several fields may all be "none".
            line = f"{localized_field_label('divorce_petition', field, language)}: {value}"
            if not contains_value(facts, line):
                facts += "\n\n" + line
    if facts.strip():
        result["Facts of the Case"] = facts.strip()
    return result
