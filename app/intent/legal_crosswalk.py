"""Legacy-law -> current-law crosswalk questions ("Section 420 equivalent in BNS").

A question like "What is Section 420 equivalent in BNS?" does NOT ask about BNS
Section 420 (a different provision); it carries a LEGACY section number and asks
for the current code's counterpart. Reading it as a plain citation lookup sent
the literal number to the current Act (BNS has no s.420, so the answer was a
refusal), which is the confirmed failure this module exists to prevent.

Only mappings this project has verified are ever resolved
(`query_rewriter.IPC_TO_BNS_CROSSWALK`, each entry checked against the Act's own
headings). A crosswalk question with no verified mapping is still recognised --
so it is never mistaken for a literal lookup -- but resolves to nothing, and the
caller must say the mapping is unavailable rather than guess one.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.rag.query_rewriter import IPC_TO_BNS_CROSSWALK

# Words that turn "Section N ... BNS" from a citation into "what replaced N?".
_CROSSWALK_CUE_RE = re.compile(
    r"\b(?:equivalents?|corresponding|counterparts?|replac(?:ed|es|ing|ement)|substitutes?|"
    r"successor)\b"
    r"|\bnew\s+(?:law|code|section|number)\b"
    r"|\b(?:ab|now)\s+(?:under\s+|in\s+)?(?:bns|bnss|bsa)\b"
    r"|\bkaunsi\s+dhara\b|\bkis\s+dhara\b",
    re.IGNORECASE,
)
_TARGET_RE = re.compile(
    r"\b(?P<target>BNSS|BNS|BSA|bharatiya\s+nagarik\s+suraksha\s+sanhita"
    r"|bharatiya\s+nyaya\s+sanhita|bharatiya\s+sakshya\s+adhiniyam)\b",
    re.IGNORECASE,
)
_LEGACY_CODE_RE = re.compile(
    r"\b(?P<code>IPC|indian\s+penal\s+code|CrPC|cr\.?\s?p\.?\s?c\.?|code\s+of\s+criminal\s+procedure"
    r"|(?:indian\s+)?evidence\s+act)\b",
    re.IGNORECASE,
)
_SECTION_NUMBER_RE = re.compile(
    r"(?:section|sec\.?|s\.|धारा)\s*(?:no\.?|number)?\s*"
    r"(?P<number>\d{1,4}[A-Z]{0,2})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_CODE_THEN_NUMBER_RE = re.compile(
    r"\b(?:IPC|CrPC)\s*(?:section|sec\.?|s\.)?\s*(?:no\.?)?\s*(?P<number>\d{1,4}[A-Z]{0,2})(?![A-Za-z0-9])",
    re.IGNORECASE,
)

# The legacy code each current code replaced, used only to NAME the code a
# question most plausibly means when it does not say so.
_LEGACY_OF_TARGET = {"BNS": "IPC", "BNSS": "CrPC", "BSA": "Evidence Act"}
_FULL_NAME_TO_TARGET = {
    "bharatiya nagarik suraksha sanhita": "BNSS",
    "bharatiya nyaya sanhita": "BNS",
    "bharatiya sakshya adhiniyam": "BSA",
}


@dataclass(frozen=True)
class LegalCrosswalkRequest:
    legacy_code: str  # "IPC" | "CrPC" | "Evidence Act"
    legacy_section: str  # upper-cased as typed, e.g. "420", "498A"
    target_act: str  # "BNS" | "BNSS" | "BSA"
    legacy_code_assumed: bool  # True when the question never named the legacy code
    target_section: str | None  # verified current-code section, or None if unmapped


def _normalise_legacy_code(raw: str) -> str:
    lowered = re.sub(r"[\s.]", "", raw.lower())
    if lowered in {"ipc", "indianpenalcode"}:
        return "IPC"
    if lowered in {"crpc", "codeofcriminalprocedure"}:
        return "CrPC"
    return "Evidence Act"


def parse_legal_crosswalk(text: str) -> LegalCrosswalkRequest | None:
    """The crosswalk request `text` makes, or `None` when it is not one.

    Requires all three of: a crosswalk cue ("equivalent", "corresponding",
    "replaced by", "ab ... BNS mein kaunsi dhara"...), a section number, and a
    current code (BNS/BNSS/BSA) to translate INTO. A number attached directly to
    the current code ("BNS 318 equivalent in IPC") is the reverse direction and
    is deliberately left to ordinary citation handling.
    """
    if not _CROSSWALK_CUE_RE.search(text):
        return None
    target_match = _TARGET_RE.search(text)
    if target_match is None:
        return None
    raw_target = re.sub(r"\s+", " ", target_match.group("target").lower())
    target = _FULL_NAME_TO_TARGET.get(raw_target, raw_target.upper())

    legacy_match = _LEGACY_CODE_RE.search(text)
    number_match = _SECTION_NUMBER_RE.search(text) or _CODE_THEN_NUMBER_RE.search(text)
    if number_match is None:
        return None
    # Reverse direction: the number belongs to the current code ("BNS 318",
    # "Section 318 of BNS"), not to something being translated into it.
    attached_before = re.search(
        rf"\b{re.escape(target_match.group('target'))}\s*(?:section|sec\.?|s\.)?\s*(?:no\.?)?\s*"
        rf"{re.escape(number_match.group('number'))}\b",
        text,
        re.IGNORECASE,
    )
    attached_after = re.search(
        rf"{re.escape(number_match.group(0))}\s+(?:of|under)\s+(?:the\s+)?"
        rf"{re.escape(target_match.group('target'))}\b",
        text,
        re.IGNORECASE,
    )
    if attached_before or attached_after:
        return None

    number = number_match.group("number").upper()
    legacy_code = (
        _normalise_legacy_code(legacy_match.group("code"))
        if legacy_match
        else _LEGACY_OF_TARGET[target]
    )
    target_section = None
    if legacy_code == "IPC" and target == "BNS":
        verified = IPC_TO_BNS_CROSSWALK.get(number.lower())
        target_section = verified[0] if verified else None
    return LegalCrosswalkRequest(
        legacy_code=legacy_code,
        legacy_section=number,
        target_act=target,
        legacy_code_assumed=legacy_match is None,
        target_section=target_section,
    )


def crosswalk_unavailable_message(
    request: LegalCrosswalkRequest,
    language: str,
    curated: tuple[str, str, str] | None = None,
) -> str:
    """The safe reply for a crosswalk question with no verified mapping.

    `curated` is an optional `(code, section, note)` from the project's curated
    (NOT knowledge-base-verified) legacy map; when present it is offered as a
    lead to verify, never as an established answer.
    """
    legacy = f"{request.legacy_code} Section {request.legacy_section}"
    assumed = (
        f" (I assumed you meant the {request.legacy_code}, which {request.target_act} replaced.)"
        if request.legacy_code_assumed
        else ""
    )
    lead = ""
    if curated is not None:
        code, section, note = curated
        lead = (
            f"\n\nA curated reference list (not verified against the knowledge base) points to "
            f"{code} Section {section}. {note} Treat this only as a lead and confirm it."
        )
    if language in ("hindi", "hinglish", "hi"):
        return (
            f"{legacy} ka {request.target_act} mein verified equivalent mere paas maujood nahi hai, "
            f"isliye main andaza nahi lagaunga.{assumed} Kripya official concordance ya current "
            f"{request.target_act} ke text se confirm karein, ya kisi advocate se poochein.{lead}"
        )
    return (
        f"I don't have a verified crosswalk from {legacy} to the {request.target_act}, so I won't "
        f"guess a section number.{assumed} Please check the official concordance or the current "
        f"{request.target_act} text, or ask an advocate.{lead}"
    )
