"""Plan bounded, section-level repairs for an under-depth legal draft.

The model is much more reliable when it is asked to finish one substantive
part of a document than when a 5--12 page document is regenerated in one
response.  This module is deliberately deterministic: it decides which
sections need work and their word budgets without another LLM call.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_NON_SUBSTANTIVE = re.compile(
    r"^(?:index|court|to|from|date|place|title|subject|salutation|cause title|"
    r"recipient|sender(?: details)?|address(?: block)?|party details|"
    r"signature(?: block)?|signatures|verification|witness(?: attestation)?|"
    r"enclosures|annexures|supporting affidavit|disclaimer|applicant details|"
    r"complainant details)$",
    re.IGNORECASE,
)
_HIGH_VALUE = re.compile(
    r"facts?|background|chronolog|grounds?|legal position|cause of action|"
    r"terms|conditions|obligations|operative|representations|warranties|"
    r"default|termination|indemn|confidential|dispute|relief|prayer|demand|request",
    re.IGNORECASE,
)
_LOW_VALUE = re.compile(r"^(?:introduction|reference|definitions?)$", re.IGNORECASE)


@dataclass(frozen=True)
class SectionRepair:
    heading: str
    current_words: int
    target_words: int


def word_count(text: str) -> int:
    return len(re.findall(r"\S+", text or ""))


def substantive_text(sections: Mapping[str, str]) -> str:
    return "\n".join(
        text for heading, text in sections.items() if not _NON_SUBSTANTIVE.search(heading.strip())
    )


def _weight(heading: str) -> float:
    if _NON_SUBSTANTIVE.search(heading.strip()):
        return 0.0
    if _HIGH_VALUE.search(heading):
        return 1.5
    if _LOW_VALUE.search(heading.strip()):
        return 0.55
    return 1.0


def plan_section_repairs(
    headings: Sequence[str],
    sections: Mapping[str, str],
    minimum_total_words: int,
    *,
    max_repairs: int = 4,
) -> tuple[SectionRepair, ...]:
    """Return the most under-developed substantive sections, worst first.

    Targets are a weighted share of the document floor.  A tolerance avoids
    needless calls for naturally concise sections.  Missing sections always
    rank ahead of merely short ones.
    """
    weighted = [(heading, _weight(heading)) for heading in headings]
    weighted = [(heading, weight) for heading, weight in weighted if weight > 0]
    total_weight = sum(weight for _, weight in weighted)
    if not weighted or total_weight <= 0 or minimum_total_words <= 0:
        return ()

    repairs: list[tuple[float, SectionRepair]] = []
    for heading, weight in weighted:
        # Models commonly land below an exact requested length. A modest
        # planning headroom makes the assembled document reach the audited
        # floor without another full-document rewrite.
        target = max(90, round(minimum_total_words * weight / total_weight * 1.25))
        current = word_count(sections.get(heading, ""))
        # Requiring 72% of the allocated target leaves room for variation
        # while still catching the half-page outputs seen in the live pilot.
        threshold = round(target * 0.72)
        if current < threshold:
            severity = (target - current) / target
            if current == 0:
                severity += 1.0
            repairs.append((severity, SectionRepair(heading, current, target)))

    repairs.sort(key=lambda item: (-item[0], headings.index(item[1].heading)))
    return tuple(item[1] for item in repairs[:max_repairs])


def section_repair_prompt(
    *,
    heading: str,
    target_words: int,
    language: str,
    facts: str,
    existing_section: str,
    neighbouring_sections: str,
    verified_legal_context: str,
    style_instruction: str = "",
) -> str:
    """Build a fact-locked prompt for exactly one replacement section."""
    return f"""You are revising exactly one section of an Indian legal document.

SECTION TO WRITE: {heading}
LANGUAGE: {language}
TARGET: about {target_words} substantive words, but remain shorter if the supplied facts do not support that depth.

SUPPLIED FACTS (the only factual source):
{facts}

CURRENT SECTION, IF ANY:
{existing_section or "[missing]"}

NEIGHBOURING DOCUMENT CONTEXT (for continuity only; do not repeat it):
{neighbouring_sections or "[none]"}

VERIFIED LEGAL CONTEXT:
{verified_legal_context or "None retrieved."}

TONE/REGISTER:
{style_instruction or "Use the conventional formal register for this document type."}

Write a complete, advocate-style section using numbered paragraphs or clauses where appropriate.
Preserve every supplied name, date, amount, identifier and obligation exactly. Do not invent facts,
evidence, admissions, payments, jurisdiction, limitation compliance or legal citations. Use a legal
citation only if the verified context above supports it. Do not add placeholders. Avoid generic padding
and do not repeat neighbouring sections. A tone instruction changes phrasing only: do not add any new allegation,
fact, threat, demand or claim.

Return only this exact heading followed by its content:
## {heading}
"""
