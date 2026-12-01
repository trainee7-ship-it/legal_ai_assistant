"""Deterministic scan for the clauses that matter most in a contract.

Runs over the WHOLE document regardless of what the model did, for two reasons:
it is cheap, and it guarantees that termination, notice, jurisdiction and the
like are surfaced even when a segment's model call failed, was skipped for time
or budget, or simply did not report them. Every hit carries the page its text
was read from (or `None` when the source has no pages) and the clause number as
printed, if any.

This is a keyword scan. It finds where a topic is mentioned; it does not
interpret what the clause says. Findings from it are labelled accordingly.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

from app.services.document_text import TextBlock, normalize

# Priority order: earlier categories sort first in every merged list.
CATEGORY_PRIORITY: tuple[str, ...] = (
    "termination",
    "notice_period",
    "jurisdiction",
    "governing_law",
    "liability",
    "indemnity",
    "dispute_resolution",
    "renewal",
    "penalty",
    "schedule",
)

_NUMBER_WORDS = (
    r"\d+|one|two|three|four|five|six|seven|ten|fifteen|twenty|thirty|forty|sixty|ninety"
    r"|एक|दो|तीन|पंद्रह|तीस"
)

_PATTERNS: dict[str, re.Pattern[str]] = {
    "termination": re.compile(
        r"\bterminat(?:e|es|ed|ing|ion)\b|\bdetermination of (?:the |this )?(?:agreement|tenancy|lease)\b"
        r"|समाप्त|अंत|रद्द",
        re.IGNORECASE,
    ),
    "notice_period": re.compile(
        rf"\bnotice\b[^.\n]{{0,80}}\b(?:{_NUMBER_WORDS})\b[^.\n]{{0,20}}\b(?:days?|weeks?|months?)\b"
        rf"|\b(?:{_NUMBER_WORDS})\b[\s-]*(?:calendar |working |clear )?(?:days?|weeks?|months?)['’]?"
        r"\s*(?:prior |advance |previous )?(?:written )?notice\b"
        r"|नोटिस",
        re.IGNORECASE,
    ),
    "jurisdiction": re.compile(
        r"\bjurisdiction\b|\bcourts? (?:at|of|in|located)\b|\bvenue\b"
        r"|क्षेत्राधिकार|न्यायालय",
        re.IGNORECASE,
    ),
    "governing_law": re.compile(
        r"\bgoverned by\b|\bgoverning law\b|\bconstrued (?:and enforced )?in accordance with\b"
        r"|\blaws? of india\b",
        re.IGNORECASE,
    ),
    "liability": re.compile(
        r"\bliab(?:le|ility|ilities)\b|\bnot be liable\b|\bresponsib(?:le|ility) for (?:any )?(?:loss|damage)",
        re.IGNORECASE,
    ),
    "indemnity": re.compile(
        r"\bindemnif(?:y|ies|ied|ication)\b|\bindemnity\b|\bhold harmless\b", re.IGNORECASE
    ),
    "dispute_resolution": re.compile(
        r"\barbitrat(?:ion|or|ors|e)\b|\bdispute resolution\b|\bmediation\b|\bconciliation\b"
        r"|मध्यस्थता",
        re.IGNORECASE,
    ),
    "renewal": re.compile(
        r"\brenew(?:al|ed|able|s)?\b|\bauto(?:matic(?:ally)?)?[- ]renew|\bextension of (?:the )?"
        r"(?:term|tenancy|agreement|lease)\b|नवीनीकरण",
        re.IGNORECASE,
    ),
    "penalty": re.compile(
        r"\bpenalt(?:y|ies)\b|\bliquidated damages\b|\bforfeit(?:ure|ed|s)?\b|\bfine of\b"
        r"|जुर्माना|दंड",
        re.IGNORECASE,
    ),
    "schedule": re.compile(
        r"^\s*(?:schedule|annexure|appendix|exhibit)\b|^\s*(?:अनुसूची|परिशिष्ट)",
        re.IGNORECASE | re.MULTILINE,
    ),
}

# A clause number as printed at the start of a paragraph: "14.2 Either party...",
# "5. Payment", "(3) The tenant", "Clause 7: ...". A bare number with no
# punctuation only counts when followed by a capitalised word, so a sentence
# that merely starts with a count ("30 days after...") is not read as a clause.
_CLAUSE_REF = re.compile(
    r"^\s*(?:clause|section|article|para(?:graph)?)?\s*\(?"
    r"(\d{1,2}(?:\.\d{1,2})+[a-z]?|\d{1,2}[a-z]?)\)?"
    r"(?:\s*[.):\-]\s|\s+(?=(?-i:[A-Z(ऀ-ॿ])))",
    re.IGNORECASE,
)
_PARAGRAPH_SPLIT = re.compile(
    r"\n\s*\n|\n(?=\s*(?:\(?\d{1,2}(?:\.\d{1,2})*[a-z]?[.)]|\([a-z]\)|\d{1,2}\.\d{1,2}\s)\s*)"
)
_EXCERPT_LIMIT = 400


@dataclass(frozen=True)
class ClauseHit:
    category: str
    text: str
    page: int | None
    clause_ref: str

    def as_dict(self) -> dict[str, object]:
        return {
            "category": self.category,
            "text": self.text,
            "page": self.page,
            "clause_ref": self.clause_ref,
            "source": "keyword_scan",
        }


def scan_critical_clauses(blocks: Sequence[TextBlock], per_category: int = 6) -> list[ClauseHit]:
    """Every paragraph that mentions a critical topic, at most `per_category`
    per topic, in document order within each topic."""
    hits: list[ClauseHit] = []
    counts: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    for block in blocks:
        for paragraph in _PARAGRAPH_SPLIT.split(block.text):
            body = paragraph.strip()
            if len(body) < 12:
                continue
            for category in CATEGORY_PRIORITY:
                if counts.get(category, 0) >= per_category:
                    continue
                if not _PATTERNS[category].search(body):
                    continue
                excerpt = re.sub(r"\s+", " ", body)[:_EXCERPT_LIMIT]
                key = (category, normalize(excerpt)[:80])
                if key in seen:
                    continue
                seen.add(key)
                counts[category] = counts.get(category, 0) + 1
                ref = _CLAUSE_REF.match(body)
                hits.append(ClauseHit(category, excerpt, block.page, ref.group(1) if ref else ""))
    return hits


CATEGORY_PATTERNS = _PATTERNS


def find_quote_start(text: str, quote: str) -> int | None:
    """Offset in `text` where `quote` starts, tolerant of the whitespace and
    line-break differences between a model's copy and the stored text; `None`
    when it is not there."""
    tokens = re.findall(r"\S+", quote or "")[:8]
    if not tokens:
        return None
    probe = re.compile(r"\s+".join(re.escape(token) for token in tokens), re.IGNORECASE)
    found = probe.search(text)
    return found.start() if found else None


def clause_for_quote(text: str, quote: str) -> str:
    """The clause number, as printed, of the paragraph in `text` that contains
    `quote` -- or of the nearest numbered paragraph just above it. `""` when
    the text carries no clause numbering near the quote. Never guessed."""
    tokens = re.findall(r"\S+", quote or "")[:8]
    if not tokens:
        return ""
    probe = re.compile(r"\s+".join(re.escape(token) for token in tokens), re.IGNORECASE)
    found = probe.search(text)
    if found is None:
        return ""
    starts = [0]
    for separator in re.finditer(
        r"\n\s*\n|\n(?=\s*(?:\(?\d+(?:\.\d+)*[a-z]?[.)]|\([a-z]\))\s)", text
    ):
        starts.append(separator.end())
    containing = max(
        (index for index, start in enumerate(starts) if start <= found.start()), default=0
    )
    for index in range(containing, max(containing - 4, -1), -1):
        end = starts[index + 1] if index + 1 < len(starts) else len(text)
        match = _CLAUSE_REF.match(text[starts[index] : end])
        if match:
            return match.group(1)
    return ""


def category_rank(category: str) -> int:
    try:
        return CATEGORY_PRIORITY.index(category)
    except ValueError:
        return len(CATEGORY_PRIORITY)
