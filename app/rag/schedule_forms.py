"""Deterministic routing for BNSS First Schedule rows and Second Schedule forms.

Root cause this exists to fix: the official BNSS Gazette is chunked into 2400
character blobs, and the First Schedule ("Classification of Offences") and the
58 Second Schedule forms carry no schedule/form identity in their metadata
(`section_number` is mostly empty or wrong, `chapter` is "XXXIX" or garbage).
A natural-language question such as "Which court tries section 103 offences per
the BNSS First Schedule?" therefore had to win a similarity contest against
operative sections that mention the same words, and lost some of the time.

The text of the table rows is clean and readable, so the fix is to route such
questions by their explicit identifiers (schedule / form number / BNS section)
to the exact official chunks, found by matching the row/form header in the
chunk text -- never by similarity, never from a non-official or non-active
document (the store applies the standard lifecycle filters), and with no
change to stored data.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from app.cache.statute_context import extract_statute_identity
from app.rag.bnss_forms import BNSS_FORM_TITLES

# Chunk-metadata key carrying the regex (MULTILINE) of the row/form header the
# chunk was selected for.
SCHEDULE_FORM_ANCHOR_KEY = "schedule_form_anchor"
SCHEDULE_FORM_REF_KEY = (
    "schedule_form_ref"  # human-readable provision, e.g. "First Schedule, entry for section 103"
)
SCHEDULE_FORM_ROWS_KEY = (
    "schedule_form_rows"  # BNS sections whose First Schedule row the chunk carries
)
# A row/form is considered fully captured when at least this much chunk text follows its header.
COMPLETE_ENTRY_MIN_CHARS = 600
MAX_FORM_NUMBER = 58  # Second Schedule of the BNSS: Forms 1-58.

_SECTION_RE = re.compile(
    r"(?<![a-z0-9])(?:sections?|sec\.?|s\.|u/s|धारा)\s*(\d{1,3})\s*[a-z]?(?:\s*\(\s*\w+\s*\))*",
    re.IGNORECASE,
)
_SECTION_LIST_RE = re.compile(
    r"(?<![a-z0-9])(?:sections?|sec\.?)\s*((?:\d{1,3}\s*(?:,|and|&|or)\s*)+\d{1,3})", re.IGNORECASE
)
_FORM_RE = re.compile(
    r"(?<![a-z0-9])forms?\s*(?:no\.?|number|#)?\s*(\d{1,4})(?![0-9])", re.IGNORECASE
)
_FIRST_SCHEDULE_RE = re.compile(
    r"(?<![a-z0-9])(?:first\s+schedule|schedule\s+(?:i|1)|1st\s+schedule|classification\s+of\s+offences)(?![a-z0-9])",
    re.IGNORECASE,
)
_SECOND_SCHEDULE_RE = re.compile(
    r"(?<![a-z0-9])(?:second\s+schedule|schedule\s+(?:ii|2)|2nd\s+schedule)(?![a-z0-9])",
    re.IGNORECASE,
)
# Questions that ask for a First-Schedule *classification* of an offence.
_CLASSIFICATION_CUE_RE = re.compile(
    r"(?<![a-z0-9])(?:cognizable|cognisable|non-?cognizable|bailable|non-?bailable|"
    r"triable|tried|try|trial\s+court|which\s+court|what\s+court|by\s+what\s+court|"
    r"court\s+of\s+session|classification|classified)(?![a-z0-9])",
    re.IGNORECASE,
)
_FORM_WORD_RE = re.compile(r"(?<![a-z0-9])forms?(?![a-z0-9])", re.IGNORECASE)


@dataclass(frozen=True)
class ScheduleFormIntent:
    kind: Literal[
        "form",
        "form_title",
        "first_schedule_row",
        "first_schedule",
        "second_schedule",
        "invalid_form",
    ]
    form_number: int | None = None
    form_numbers: tuple[int, ...] = ()
    sections: tuple[str, ...] = ()
    raw_form: str | None = None


_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "to",
        "for",
        "on",
        "in",
        "by",
        "or",
        "and",
        "under",
        "at",
        "is",
        "are",
        "was",
        "be",
        "what",
        "which",
        "who",
        "how",
        "do",
        "does",
        "did",
        "me",
        "my",
        "i",
        "you",
        "please",
        "tell",
        "show",
        "give",
        "need",
        "want",
        "bnss",
        "form",
        "forms",
        "format",
        "sanhita",
        "nagarik",
        "suraksha",
        "schedule",
        "second",
        "prescribed",
        "used",
        "use",
        "number",
        "no",
    ]
)


def _tokens(text: str) -> frozenset[str]:
    words = re.findall(r"[a-z]+", text.lower().replace("-", " "))
    return frozenset(
        w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words if w not in _STOPWORDS
    )


_TITLE_TOKENS: dict[int, frozenset[str]] = {n: _tokens(t) for n, t in BNSS_FORM_TITLES.items()}


def match_form_titles(query: str) -> tuple[int, ...]:
    """Form number(s) whose official title the query describes, else ().

    A title is matched only when all of its content words are in the
    query and EVERY content word of the title is (full coverage), so
    "Warrant of Arrest" cannot be satisfied by the many longer titles that
    merely contain "warrant". Genuine ties (Forms 18 and 48 share a title) are
    all returned; the caller then surfaces both rather than guessing.
    """
    query_tokens = _tokens(query)
    hits = [number for number, tokens in _TITLE_TOKENS.items() if tokens and tokens <= query_tokens]
    if not hits:
        return ()
    # Prefer the most specific (longest) title(s): a query naming a long title
    # also covers every shorter title that is a subset of it.
    best = max(len(_TITLE_TOKENS[n]) for n in hits)
    return tuple(n for n in hits if len(_TITLE_TOKENS[n]) == best)


def _sections(text: str) -> tuple[str, ...]:
    found: list[str] = []
    for match in _SECTION_LIST_RE.finditer(text):
        found.extend(re.findall(r"\d{1,3}", match.group(1)))
    for match in _SECTION_RE.finditer(text):
        found.append(match.group(1))
    seen: dict[str, None] = {}
    for number in found:
        seen.setdefault(number.lstrip("0") or "0", None)
    return tuple(seen)


def parse_schedule_form_query(query: str) -> ScheduleFormIntent | None:
    """The Schedule/form lookup a query explicitly asks for, else `None`.

    Conservative on purpose: "Form 16" or "form 12 for a visa" must not be
    hijacked. A form lookup needs BNSS context (the Act is named, or the
    Second Schedule is) and a First-Schedule row lookup needs the First
    Schedule, or a BNS/BNSS-named classification question about a section.
    """
    statutes = extract_statute_identity(query)
    bnss_ctx = "BNSS" in statutes
    other_statute = bool(statutes - {"BNSS", "BNS"})
    second = bool(_SECOND_SCHEDULE_RE.search(query))
    first = bool(_FIRST_SCHEDULE_RE.search(query))

    form_match = _FORM_RE.search(query)
    if form_match and (bnss_ctx or second) and not other_statute and not first:
        raw = form_match.group(1)
        number = int(raw)
        if 1 <= number <= MAX_FORM_NUMBER:
            return ScheduleFormIntent("form", form_number=number, raw_form=raw)
        return ScheduleFormIntent("invalid_form", raw_form=raw)

    if (bnss_ctx or second) and not other_statute and not first and _FORM_WORD_RE.search(query):
        titled = match_form_titles(query)
        if titled:
            return ScheduleFormIntent("form_title", form_numbers=titled)

    sections = _sections(query)
    # A First-Schedule row lookup: the schedule is named (and the Act, if named,
    # is BNSS/BNS), or a classification question cites a section of BNS/BNSS.
    # A BNSS-only section reference without the schedule named ("Which court
    # tries BNSS section 482") is a procedure question, not a classification
    # row, so the row lookup needs the schedule or a BNS-named section.
    classification_of_bns_section = bool(
        _CLASSIFICATION_CUE_RE.search(query) and "BNS" in statutes and not second
    )
    if not other_statute and sections and (first or classification_of_bns_section):
        return ScheduleFormIntent("first_schedule_row", sections=sections)
    if first and not other_statute:
        return ScheduleFormIntent("first_schedule")
    if second and not other_statute and not _FORM_WORD_RE.search(query):
        return ScheduleFormIntent("second_schedule")
    return None


# ----------------------------------------------------------------- lookups ---

# The official BNSS Gazette's `act_name` is frequently mangled by PDF text
# extraction ("THE BHARA TIY A NAGARIK SURAKSHA SANHITA"), so identify it by a
# whitespace-tolerant letter pattern as well as by file name.
BNSS_ACT_NAME_REGEX = r"n\s*a\s*g\s*a\s*r\s*i\s*k\s+s\s*u\s*r\s*a\s*k\s*s\s*h\s*a"
BNSS_SOURCE_DOCUMENT_REGEX = r"bnss|nagarik[_\- ]*suraksha"


def first_schedule_row_regex(section: str) -> str:
    """Matches a First-Schedule table row that starts with `section`
    ("103( 1) Murder.", "105 Culpable homicide ...") but never the operative
    heading "103. ..." (the period) or a number inside prose."""
    # A lookbehind for the newline rather than `^`: a chunk can begin mid-number
    # ("143( 3)" cut to "3( 3)"), and a match at offset 0 would be a false row
    # for section 3.
    return rf"(?<=\n){re.escape(section)}(?:\s*\(\s*\w+\s*\))?\s+[A-Z(]"


def form_header_regex(number: int) -> str:
    """Matches the header of Second Schedule Form `number`. The chunker can cut
    a chunk mid-word, so the leading "F" is optional; case-sensitive so prose
    such as "in Form No. 1 of the Second Schedule" does not match."""
    return rf"^\s*F?ORM\s+No\.?\s*{number}(?![0-9])"


def row_matches(section: str, text: str) -> bool:
    return bool(re.search(first_schedule_row_regex(section), text, re.MULTILINE)) and bool(
        re.search(r"cognizable", text, re.IGNORECASE)
    )


def form_matches(number: int, text: str) -> bool:
    return bool(re.search(form_header_regex(number), text, re.MULTILINE))
