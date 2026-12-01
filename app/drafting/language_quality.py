"""Deterministic language-purity checks for generated legal drafts.

This is deliberately a conservative gate.  It does not claim that text in a
particular script is good legal translation; it catches the more fundamental
failure where a non-Latin draft silently contains English prose.  English
statute names, citations, identifiers, email addresses and common legal
acronyms are protected because retaining those verbatim is often correct.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass

_SCRIPT_PATTERNS: dict[str, re.Pattern[str]] = {
    "devanagari": re.compile(r"[\u0900-\u097f]"),
    "bengali": re.compile(r"[\u0980-\u09ff]"),
    "gurmukhi": re.compile(r"[\u0a00-\u0a7f]"),
    "gujarati": re.compile(r"[\u0a80-\u0aff]"),
    "odia": re.compile(r"[\u0b00-\u0b7f]"),
    "tamil": re.compile(r"[\u0b80-\u0bff]"),
    "telugu": re.compile(r"[\u0c00-\u0c7f]"),
    "kannada": re.compile(r"[\u0c80-\u0cff]"),
    "malayalam": re.compile(r"[\u0d00-\u0d7f]"),
    "perso_arabic": re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]"),
    "ol_chiki": re.compile(r"[\u1c50-\u1c7f]"),
    "meetei_mayek": re.compile(r"[\uaaE0-\uaaff\uabc0-\uabff]", re.IGNORECASE),
}

_LANGUAGE_SCRIPT: dict[str, str] = {
    "hindi": "devanagari",
    "marathi": "devanagari",
    "sanskrit": "devanagari",
    "konkani": "devanagari",
    "nepali": "devanagari",
    "maithili": "devanagari",
    "dogri": "devanagari",
    "bodo": "devanagari",
    "bengali": "bengali",
    "assamese": "bengali",
    "punjabi": "gurmukhi",
    "gujarati": "gujarati",
    "odia": "odia",
    "tamil": "tamil",
    "telugu": "telugu",
    "kannada": "kannada",
    "malayalam": "malayalam",
    "urdu": "perso_arabic",
    "sindhi": "perso_arabic",
    "kashmiri": "perso_arabic",
    "santali": "ol_chiki",
    "manipuri": "meetei_mayek",
}

# Remove spans that are normally retained verbatim in an Indian legal draft.
_PROTECTED_SPANS = (
    re.compile(
        r"\bInformation\s+Technology\s*\(\s*Intermediary\s+Guidelines\s+and\s+"
        r"Digital\s+Media\s+Ethics\s+Code\s*\)\s+Rules(?:,?\s*\d{4})?\b",
        re.IGNORECASE,
    ),
    # PDF extractors can split a statute name immediately before ``Act``;
    # protect its distinctive title independently of that trailing token.
    re.compile(r"\bProtection\s+of\s+Women\s+from\s+Domestic\s+Violence\b", re.IGNORECASE),
    re.compile(r"\b[A-Z][A-Za-z&.,'() -]{1,80}\s+Act(?:,?\s*\d{4})?\b"),
    re.compile(r"\bCode\s+of\s+(?:[A-Z][A-Za-z.'()-]*\s*){1,8}(?:,?\s*\d{4})?\b"),
    re.compile(r"\bConstitution\s+of\s+India\b", re.IGNORECASE),
    re.compile(r"\bReserve\s+Bank\s+of\s+India\b", re.IGNORECASE),
    re.compile(
        r"\bBharatiya\s+(?:Nyaya\s+Sanhita|Nagarik\s+Suraksha\s+Sanhita|Sakshya\s+Adhiniyam)"
        r"(?:,?\s*\d{4})?\b"
    ),
    re.compile(
        r"\b(?:[A-Z][A-Za-z&.'()-]*\s+){1,8}(?:Rules|Regulations|Directions|Circular|Guidelines)"
        r"(?:,?\s*\d{4})?\b"
    ),
    re.compile(
        r"\b(?:Section|Sections|Article|Articles|Order|Rule|Rules)\s+[A-Z0-9()/. -]+", re.IGNORECASE
    ),
    re.compile(r"\b(?:AIR|SCC|SCR|FIR|GD|NCR|RBI|SEBI|GST|PAN|TAN|GSTIN|CIN|UIDAI|UPI|IMEI|PIN)\b"),
    re.compile(r"\bhttps?://\S+|\bwww\.\S+|\b[\w.+-]+@[\w.-]+\.\w+", re.IGNORECASE),
    re.compile(r"\b[A-Z]{2,}(?:-[A-Z0-9]+)+\b"),
)
_LATIN_WORD = re.compile(r"[A-Za-z]+(?:['-][A-Za-z]+)?")
_LATIN_RUN = re.compile(r"(?:\b[A-Za-z]+(?:['-][A-Za-z]+)?\b[\s,;:()/-]*){4,}")
_HINGLISH_MARKERS = re.compile(
    r"\b(?:hai|hain|tha|thi|hoga|hogi|honge|raha|rahi|rahe|karega|karegi|karna|"
    r"dena|lena|wala|wali|liye|saath|agar|lekin|aur|ya|nahi|nahin|mein|par|se|ko|ka|"
    r"ki|ke|maang|bhugtan|kiraya|kirayedar|makan|samjhauta|suchna|vivad)\b",
    re.IGNORECASE,
)

# Isolated conventional terms are not evidence that the body switched to
# English.  Four-word prose still fails even if one word is in this set.
_ALLOWED_WORDS = {
    "advocate",
    "applicant",
    "complainant",
    "petitioner",
    "respondent",
    "deponent",
    "notary",
    "court",
    "police",
    "bank",
    "mobile",
    "email",
    "online",
    "cyber",
    "rupees",
    "rs",
    "versus",
    "vs",
    "limited",
    "private",
    "public",
    "india",
}


@dataclass(frozen=True)
class LanguageQualityFinding:
    code: str
    detail: str


def _without_protected_spans(text: str) -> str:
    cleaned = text
    for pattern in _PROTECTED_SPANS:
        cleaned = pattern.sub(" ", cleaned)
    return cleaned


# A supplied value this short is a name, address, bank, reference or reason --
# something the drafting rules require to be kept verbatim -- not free prose.
_MAX_PROTECTED_VALUE_WORDS = 8


def supplied_value_words(values: Iterable[str]) -> frozenset[str]:
    """Latin words from SHORT user-supplied values (names, addresses, banks, dates).

    Long narrative fields are deliberately excluded, so a model cannot pass the
    gate by copying the user's English sentences into a native-language draft.
    """
    words: set[str] = set()
    for value in values:
        if not value or len(value.split()) > _MAX_PROTECTED_VALUE_WORDS:
            continue
        words.update(word.lower() for word in _LATIN_WORD.findall(value))
    return frozenset(words)


def audit_language_quality(
    text: str, language: str, protected_words: Collection[str] = ()
) -> tuple[LanguageQualityFinding, ...]:
    """Return actionable findings for an obviously mixed-language draft.

    English and Hinglish are Latin-script products and are therefore outside
    this detector.  For every other accepted language we require meaningful
    target-script presence and reject sustained, non-protected English prose.
    `protected_words` are Latin words the user themselves supplied in short
    fields (see `supplied_value_words`); keeping those verbatim is correct.
    """
    normalized_language = (language or "english").strip().lower()
    if not text.strip():
        return ()
    if normalized_language == "hinglish":
        latin_words = _LATIN_WORD.findall(_without_protected_spans(text))
        markers = _HINGLISH_MARKERS.findall(text)
        if len(latin_words) >= 80 and len(markers) < max(6, len(latin_words) // 60):
            return (
                LanguageQualityFinding(
                    "hinglish_register_missing",
                    f"only {len(markers)} Roman-Hindi markers in {len(latin_words)} Latin words",
                ),
            )
        return ()

    script = _LANGUAGE_SCRIPT.get(normalized_language)
    if script is None:
        return ()

    script_pattern = _SCRIPT_PATTERNS[script]
    script_chars = len(script_pattern.findall(text))
    cleaned = _without_protected_spans(text)
    allowed = _ALLOWED_WORDS | set(protected_words)
    latin_words = [word for word in _LATIN_WORD.findall(cleaned) if word.lower() not in allowed]
    latin_chars = sum(len(word) for word in latin_words)
    findings: list[LanguageQualityFinding] = []

    if normalized_language == "hindi" and "पॉइंट" in text:
        findings.append(
            LanguageQualityFinding(
                "invalid_hindi_currency_words",
                "amount-in-words contains the invalid transliteration 'पॉइंट'",
            )
        )

    if script_chars < 20:
        findings.append(
            LanguageQualityFinding(
                "target_script_missing",
                f"only {script_chars} target-script characters found",
            )
        )

    total_letters = script_chars + latin_chars
    target_ratio = script_chars / total_letters if total_letters else 0.0
    if total_letters >= 40 and target_ratio < 0.60:
        findings.append(
            LanguageQualityFinding(
                "target_script_ratio_low",
                f"target-script ratio {target_ratio:.1%} ({script_chars} target / {latin_chars} Latin letters)",
            )
        )

    prose_runs = [" ".join(_LATIN_WORD.findall(run)) for run in _LATIN_RUN.findall(cleaned)]
    prose_runs = [
        run for run in prose_runs if sum(w.lower() not in allowed for w in run.split()) >= 4
    ]
    if len(latin_words) >= 6 or prose_runs:
        sample = (prose_runs[0] if prose_runs else " ".join(latin_words[:10]))[:120]
        findings.append(
            LanguageQualityFinding(
                "english_prose_leak",
                f"{len(latin_words)} non-protected English words; sample={sample!r}",
            )
        )

    return tuple(findings)


def narrative_matches_language(text: str, language: str) -> bool:
    """Whether free-form source prose is safe to copy into a fallback draft."""
    normalized = (language or "english").strip().lower()
    if normalized == "english" or not text.strip():
        return True
    words = _LATIN_WORD.findall(text)
    if normalized == "hinglish":
        return bool(_HINGLISH_MARKERS.search(text)) or len(words) <= 5
    script = _LANGUAGE_SCRIPT.get(normalized)
    if script is None:
        return True
    script_chars = len(_SCRIPT_PATTERNS[script].findall(text))
    latin_chars = sum(len(word) for word in words)
    return script_chars >= 5 and script_chars >= latin_chars * 0.45
