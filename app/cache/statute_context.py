"""Deterministic legal-context extraction for the answer cache.

Root cause this exists to fix: `ResponseCache` bucketed entries by language +
intent only (plus a section number for section-citation intents). A question
like "BNS commencement date" and "BNSS commencement date" land in the SAME
bucket, and because the two Act names embed almost identically the semantic
leg cleared `SIMILARITY_THRESHOLD`, so one statute's cached answer (and its
sources) was served for the other.

The fix is structural, not a threshold tweak: the canonical statute identity
(and any Schedule/Form identifier) named by the query is part of the bucket
key, is stored with every entry, and is re-validated -- together with the
status of every cited source -- before an entry is served.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

# (canonical code, regex over lower-cased, punctuation-normalized text).
# Order does not matter: every pattern is bounded by non-alphanumerics, so
# "bns" can never match inside "bnss".
_B = r"(?<![a-z0-9ऀ-ॿ])"
_E = r"(?![a-z0-9ऀ-ॿ])"
_STATUTE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (code, re.compile(pattern))
    for code, pattern in (
        (
            "BNSS",
            rf"{_B}(?:bnss|bharatiya\s+nagar[ie]k\s+suraksha\s+sanhita|बीएनएसएस|भारतीय\s+नागरिक\s+सुरक्षा\s+संहिता){_E}",
        ),
        ("BNS", rf"{_B}(?:bns|bharatiya\s+nyaya\s+sanhita|बीएनएस|भारतीय\s+न्याय\s+संहिता){_E}"),
        ("BSA", rf"{_B}(?:bsa|bharatiya\s+sakshya\s+adhiniyam|बीएसए){_E}"),
        ("IPC", rf"{_B}(?:ipc|indian\s+penal\s+code|आईपीसी){_E}"),
        (
            "CRPC",
            rf"{_B}(?:crpc|cr\s+pc|code\s+of\s+criminal\s+procedure|criminal\s+procedure\s+code){_E}",
        ),
        ("CPC", rf"{_B}(?:cpc|code\s+of\s+civil\s+procedure|civil\s+procedure\s+code){_E}"),
        ("IEA", rf"{_B}(?:indian\s+evidence\s+act|evidence\s+act){_E}"),
        ("NI_ACT", rf"{_B}(?:ni\s+act|negotiable\s+instruments\s+act){_E}"),
        ("IT_ACT", rf"{_B}(?:it\s+act|information\s+technology\s+act){_E}"),
        ("TPA", rf"{_B}(?:tpa|transfer\s+of\s+property\s+act){_E}"),
        ("CONTRACT", rf"{_B}(?:indian\s+contract\s+act|contract\s+act){_E}"),
        ("CONSUMER", rf"{_B}(?:consumer\s+protection\s+act|consumer\s+act){_E}"),
        ("CONSTITUTION", rf"{_B}(?:constitution\s+of\s+india|indian\s+constitution){_E}"),
    )
)

_ORDINALS = "first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|1st|2nd|3rd|4th|5th"
_SCHEDULE_RE = re.compile(
    rf"{_B}(?:({_ORDINALS})\s+schedule|schedule\s+(i{{1,3}}|iv|v|vi{{0,3}}|\d{{1,2}})){_E}"
)
_FORM_RE = re.compile(rf"{_B}form\s*(?:no\.?|number|#)?\s*(\d{{1,3}}[a-z]?){_E}")

_ORDINAL_CANON = {
    "1st": "first", "2nd": "second", "3rd": "third", "4th": "fourth", "5th": "fifth",
}  # fmt: skip
_ROMAN_CANON = {"i": "first", "ii": "second", "iii": "third", "iv": "fourth", "v": "fifth"}
_DIGIT_CANON = {"1": "first", "2": "second", "3": "third", "4": "fourth", "5": "fifth"}


_SQUASHED_NAMES: tuple[tuple[str, str], ...] = (
    ("BNSS", "nagariksurakshasanhita"),
    ("BNS", "bharatiyanyayasanhita"),
    ("BSA", "bharatiyasakshyaadhiniyam"),
)


def _normalize(text: str) -> str:
    lowered = (text or "").lower()
    # "B.N.S.S." / "B N S S" style dotted abbreviations -> "bnss".
    lowered = re.sub(
        r"(?<![a-z0-9])(?:[a-z]\.){2,}[a-z]?\.?",
        lambda match: match.group(0).replace(".", ""),
        lowered,
    )
    # File names and keys use "_" / "-" as word separators.
    lowered = re.sub(r"[_\-/]+", " ", lowered)
    return " ".join(lowered.split())


def extract_statute_identity(text: str) -> frozenset[str]:
    """Canonical codes of every statute explicitly named in `text`."""
    normalized = _normalize(text)
    return frozenset(code for code, pattern in _STATUTE_PATTERNS if pattern.search(normalized))


def extract_schedule_form_ids(text: str) -> frozenset[str]:
    """Canonical `schedule:<n>` / `form:<n>` identifiers named in `text`."""
    normalized = _normalize(text)
    found: set[str] = set()
    for match in _SCHEDULE_RE.finditer(normalized):
        raw = (match.group(1) or match.group(2) or "").lower()
        canon = _ORDINAL_CANON.get(raw) or _ROMAN_CANON.get(raw) or _DIGIT_CANON.get(raw) or raw
        found.add(f"schedule:{canon}")
    for match in _FORM_RE.finditer(normalized):
        found.add(f"form:{match.group(1).lower()}")
    return frozenset(found)


def legal_scope(text: str) -> str:
    """Stable, slug-safe scope token for cache bucketing: sorted statute codes
    plus sorted schedule/form identifiers, or "none" when the query names
    neither. Two queries with different scopes can never share a bucket."""
    parts = sorted(extract_statute_identity(text)) + sorted(extract_schedule_form_ids(text))
    return "+".join(part.replace(":", "-").lower() for part in parts) or "none"


def source_statute_code(source: dict[str, Any]) -> str | None:
    """The single statute a cited source belongs to, or `None` when it cannot
    be determined. The Act name is authoritative; the file name is only a
    fallback, because a commencement notification's text may mention other
    Acts but its `act_name` names the one it is about."""
    for field in ("act_name", "source_document", "label"):
        codes = extract_statute_identity(str(source.get(field) or ""))
        if len(codes) == 1:
            return next(iter(codes))
    # PDF text extraction letter-spaces official titles ("BHARA TIY A NY A Y A
    # SANHITA", "The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023.pdf"); compare the
    # squashed letters so those official Gazettes are still identified.
    for field in ("act_name", "source_document"):
        squashed = re.sub(r"[^a-z]", "", str(source.get(field) or "").lower())
        found = {code for code, needle in _SQUASHED_NAMES if needle in squashed}
        if len(found) == 1:
            return next(iter(found))
    return None


def cross_statute_conflict(
    query_identity: frozenset[str], sources: Iterable[dict[str, Any]]
) -> str | None:
    """Reason a cached answer's sources are incompatible with the statute(s)
    the query explicitly names, else `None`.

    - any cited source from a recognised statute the query did not name is a
      conflict (BNSS source behind a BNS question, and vice versa);
    - when the query names a statute, at least one source must belong to it.
    A query that names no statute imposes no restriction here (it is bucketed
    separately, so it can only ever see entries stored for an unnamed-statute
    query).
    """
    if not query_identity:
        return None
    codes = [source_statute_code(source) for source in sources]
    known = [code for code in codes if code is not None]
    foreign = [code for code in known if code not in query_identity]
    if foreign:
        return f"foreign_statute:{foreign[0]}"
    if codes and not any(code in query_identity for code in known):
        return "no_source_in_requested_statute"
    return None


# The three 2023 criminal codes are the pair-wise confusable family (names embed
# almost identically, section numbers collide). Legacy codes (IPC/CrPC/IEA) are
# deliberately outside it: an "IPC 420" question is *meant* to retrieve BNS.
_CONFUSABLE_CODES = frozenset({"BNS", "BNSS", "BSA"})


def foreign_statute_chunk(query_identity: frozenset[str], metadata: dict[str, Any]) -> bool:
    """Whether a retrieved chunk belongs to a confusable statute the query did
    not name. Used to keep an explicit-BNS question from being answered/cited
    from BNSS (and vice versa) at retrieval time, not only in the cache.

    Applies only when the query names at least one of BNS/BNSS/BSA and no legacy
    code; chunks whose statute cannot be identified are kept, and a chunk found
    by the deterministic Schedule/form route is never dropped (a BNS-section
    question about the BNSS First Schedule is *supposed* to cite the BNSS)."""
    if not query_identity or not query_identity <= _CONFUSABLE_CODES:
        return False
    if metadata.get("schedule_form_anchor"):
        return False
    code = source_statute_code(metadata)
    return code in _CONFUSABLE_CODES and code not in query_identity
