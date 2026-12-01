"""Separate preparation/review metadata from assertions made in a document."""

import re

from app.drafting.heading_translations import translated_heading
from app.drafting.templates.base import DraftTemplateDefinition

REVIEW_ONLY_FIELDS = frozenset(
    {
        "execution_date",
        "court_name",
        "forum_name",
        "jurisdiction_basis",
        "court_fee_details",
        "court_fee_paid",
        "fee_payment_status",
    }
)


def confirmed_value(value: str) -> str:
    value = value.strip()
    if value.casefold() in {
        "unknown",
        "not decided",
        "not yet decided",
        "undecided",
        "not confirmed",
        "not yet confirmed",
        "none",
        "तय नहीं",
        "अभी तय नहीं",
        "पुष्टि नहीं",
        "अज्ञात",
    } or re.fullmatch(r"[_\s-]*", value):
        return ""
    return value


def neutralize_unconfirmed_deposit_payment(
    sections: dict[str, str], fields: dict[str, str]
) -> dict[str, str]:
    """A deposit amount records an obligation, not a completed transaction."""
    status = confirmed_value(fields.get("deposit_payment_status", "")) or confirmed_value(
        fields.get("payment_status", "")
    )
    if status.casefold() in {
        "paid",
        "paid in full",
        "received",
        "deposit paid",
        "deposit received",
    }:
        return sections
    evidence = " ".join(
        confirmed_value(fields.get(key, ""))
        for key in ("payment_status", "deposit_payment_status", "terms")
    )
    negative = re.search(r"\b(?:not|unpaid|pending|unconfirmed)\b|नहीं", evidence, re.IGNORECASE)
    paid = re.search(
        r"\b(?:has|have|had)\s+(?:already\s+)?paid\b|\b(?:deposit|payment)\s+(?:is\s+)?paid\b"
        r"|\b(?:received|credited)\b|भुगतान.*(?:हो चुका|कर दिया)|जमा.*कर दिया",
        evidence,
        re.IGNORECASE,
    )
    if paid and not negative:
        return sections
    result = {}
    for heading, body in sections.items():
        # Preserve paragraph boundaries and currency abbreviations ("Rs.").
        pieces = body.splitlines(keepends=True)
        for index, piece in enumerate(pieces):
            if not re.search(
                r"security\s+deposit|सुरक्षा\s*(?:जमा|राशि)|जमानत", piece, re.IGNORECASE
            ):
                continue
            piece = re.sub(
                r"\b(?:has|have|had)\s+(?:already\s+)?paid\b",
                "shall pay",
                piece,
                flags=re.IGNORECASE,
            )
            piece = re.sub(
                r"\b(?:has|have|had)\s+(?:already\s+)?received\b",
                "is to receive",
                piece,
                flags=re.IGNORECASE,
            )
            piece = re.sub(
                r"\b(?:was|is|has been|had been)\s+(?:already\s+)?paid\b",
                "is payable",
                piece,
                flags=re.IGNORECASE,
            )
            piece = re.sub(
                r"भुगतान कर दिया है|जमा कर दी है|जमा कर दिया है", "का भुगतान करना होगा", piece
            )
            pieces[index] = piece
        result[heading] = "".join(pieces)
    return result


def prepare_document_facts(
    template: DraftTemplateDefinition,
    sections: dict[str, str],
    fields: dict[str, str],
    language: str,
) -> dict[str, str]:
    result = dict(sections)
    if template.draft_id == "rent_agreement":
        result = neutralize_unconfirmed_deposit_payment(result, fields)
    date = confirmed_value(fields.get("execution_date", "")) or "________"
    if template.category in {"Affidavit", "Testamentary"}:
        result["Date"] = date
    if template.category in {"Contract", "Pleading"}:
        heading = "Signatures" if template.category == "Contract" else "Signature Block"
        if heading in result:
            label = re.escape(translated_heading("Date", language))
            result[heading] = re.sub(
                rf"(?m)^{label}:.*$",
                f"{translated_heading('Date', language)}: {date}",
                result[heading],
                count=1,
            )
    # These strings are authored for the two requested document languages.
    # Other languages continue using their existing localization policy.
    if language not in {"english", "hindi", "hinglish"}:
        return result
    hindi = language == "hindi"
    if template.category == "Pleading":
        kind = (
            "application"
            if template.draft_id.endswith("application")
            else "plaint"
            if template.draft_id == "civil_plaint"
            else "appeal"
            if "appeal" in template.draft_id
            else "petition"
        )
        noun = {"application": "आवेदन", "plaint": "वादपत्र", "appeal": "अपील", "petition": "याचिका"}[
            kind
        ]
        result["Verification"] = (
            f"इस {noun} में वर्णित तथ्य मेरी जानकारी और विश्वास के अनुसार सत्य हैं।"
            if hindi
            else f"I verify that the factual statements in this {kind} are true to my knowledge and belief."
        )
        closing = result.get("Signature Block", "")
        closing = (
            closing.replace("Yours faithfully,\n", "")
            .replace("भवदीय,\n", "")
            .replace("भवदीय\n", "")
        )
        result["Signature Block"] = re.sub(r"\n{3,}", "\n\n", closing)
        for heading, keys in (
            ("Jurisdiction", ("jurisdiction_basis",)),
            ("Valuation and Court Fee", ("court_fee_details", "fee_payment_status")),
            ("Limitation", ("limitation_statement", "limitation_basis")),
        ):
            supplied = next(
                (
                    confirmed_value(fields.get(key, ""))
                    for key in keys
                    if confirmed_value(fields.get(key, ""))
                ),
                "",
            )
            if supplied:
                result[heading] = supplied
            else:
                result.pop(heading, None)
    if template.category in {"Contract", "Testamentary"}:
        # A preparation date is not proof of execution. Keep supplied
        # parties and proposed clauses; remove execution claims from recitals.
        pattern = re.compile(
            r"\b(?:executed|signed and executed)\b|निष्पादित|हस्ताक्षरित", re.IGNORECASE
        )
        for heading in ("Parties", "Recitals"):
            if heading in result:
                kept = [line for line in result[heading].splitlines() if not pattern.search(line)]
                if heading == "Parties" and len(kept) != len(result[heading].splitlines()):
                    connector = "और" if hindi else "AND"
                    kept = [
                        fields.get("party_a_name", ""),
                        fields.get("party_a_address", ""),
                        "",
                        connector,
                        "",
                        fields.get("party_b_name", ""),
                        fields.get("party_b_address", ""),
                    ]
                result[heading] = "\n".join(kept).strip()
                if not result[heading]:
                    result[heading] = (
                        "यह मसौदा दिए गए उद्देश्य और प्रस्तावित शर्तों को दर्ज करता है।"
                        if hindi
                        else "This draft records the supplied purpose and proposed terms."
                    )
    if template.category == "Testamentary":
        lines = [
            "गवाह नीचे दिए गए स्थानों पर निष्पादन के समय हस्ताक्षर करेंगे।"
            if hindi
            else "Witnesses are to sign below at execution; this draft does not certify that signing has occurred."
        ]
        for index in (1, 2):
            label = "गवाह" if hindi else "Witness"
            details = ", ".join(
                filter(
                    None,
                    [
                        fields.get(f"witness{index}_name", ""),
                        fields.get(f"witness{index}_address", ""),
                    ],
                )
            )
            lines.extend(
                [
                    "",
                    f"{label} {index}: {details}",
                    "हस्ताक्षर: ________________" if hindi else "Signature: ________________",
                ]
            )
        result["Witness Attestation"] = "\n".join(lines)
    return result
