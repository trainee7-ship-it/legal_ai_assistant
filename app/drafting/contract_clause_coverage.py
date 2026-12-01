"""Contract-specific clause intake and deterministic coverage checks."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ClauseTopic:
    key: str
    label: str
    hindi_label: str
    pattern: str


_COMMON = (
    ClauseTopic(
        "notices_communication",
        "Notices and official communication method/address",
        "नोटिस और आधिकारिक संचार की विधि/पता",
        r"\bnotices?|official communication|deemed receipt\b",
    ),
    ClauseTopic(
        "force_majeure",
        "Force majeure events, notice and consequences",
        "अप्रत्याशित घटना, सूचना और परिणाम",
        r"\bforce majeure|beyond (?:a party|the parties).{0,30}control\b",
    ),
    ClauseTopic(
        "dispute_resolution",
        "Negotiation, mediation/arbitration and dispute forum",
        "वार्ता, मध्यस्थता/पंचाट और विवाद मंच",
        r"\bdispute resolution|arbitration|mediation|amicable settlement\b",
    ),
    ClauseTopic(
        "entire_agreement_amendment",
        "Entire agreement and amendment requirements",
        "संपूर्ण समझौता और संशोधन की आवश्यकताएँ",
        r"\bentire agreement|amend(?:ment|ed).{0,30}writing\b",
    ),
    ClauseTopic(
        "severability_waiver",
        "Severability, waiver and cumulative remedies",
        "पृथक्करणीयता, अधिकार-त्याग और उपचार",
        r"\bseverab|waiver|cumulative remedies\b",
    ),
)

_BY_TEMPLATE = {
    "rent_agreement": (
        ClauseTopic(
            "inspection_access",
            "Landlord inspection/access conditions and notice",
            "मकान-मालिक के निरीक्षण/प्रवेश की शर्तें और सूचना",
            r"\binspection|right of access|enter the premises\b",
        ),
        ClauseTopic(
            "damage_restoration",
            "Damage, alterations and restoration obligations",
            "क्षति, परिवर्तन और पुनर्स्थापन दायित्व",
            r"\bdamage|restor(?:e|ation)|alterations?\b",
        ),
        ClauseTopic(
            "insurance_risk",
            "Insurance and risk allocation, or confirmation that none is agreed",
            "बीमा और जोखिम आवंटन, या कोई सहमति न होने की पुष्टि",
            r"\binsurance|risk of loss|insured\b",
        ),
    ),
    "service_agreement": (
        ClauseTopic(
            "change_control",
            "Change-request, approval and pricing procedure",
            "परिवर्तन अनुरोध, अनुमोदन और मूल्य प्रक्रिया",
            r"\bchange (?:request|control|order)|scope change\b",
        ),
        ClauseTopic(
            "reporting_audit",
            "Reporting, records and audit/verification rights",
            "रिपोर्टिंग, अभिलेख और ऑडिट/सत्यापन अधिकार",
            r"\breporting|audit rights?|records? retention\b",
        ),
        ClauseTopic(
            "business_continuity",
            "Business continuity, backup and disaster recovery",
            "व्यवसाय निरंतरता, बैकअप और आपदा पुनर्प्राप्ति",
            r"\bbusiness continuity|disaster recovery|backup\b",
        ),
    ),
}


def clause_topics(draft_id: str) -> tuple[ClauseTopic, ...]:
    return (*_COMMON, *_BY_TEMPLATE.get(draft_id, ()))


def clause_coverage(
    draft_id: str,
    fields: dict[str, str],
    sections: dict[str, str],
    language: str = "english",
) -> dict[str, tuple[str, ...]]:
    """Report only supplied topics missing from the generated document."""
    text = "\n".join(sections.values())
    supplied = tuple(
        topic.key for topic in clause_topics(draft_id) if fields.get(topic.key, "").strip()
    )
    if language not in {"english", "hinglish"}:
        return {"supplied": supplied, "covered": (), "missing": (), "unverified": supplied}
    covered = tuple(
        topic.key
        for topic in clause_topics(draft_id)
        if topic.key in supplied and re.search(topic.pattern, text, re.IGNORECASE | re.DOTALL)
    )
    return {
        "supplied": supplied,
        "covered": covered,
        "missing": tuple(key for key in supplied if key not in covered),
        "unverified": (),
    }
