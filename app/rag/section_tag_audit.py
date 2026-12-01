"""Read-only analysis of chunk `section_number` tags (never writes anything).

Used by `scripts/kb_section_tag_audit_readonly.py` and
`scripts/kb_section_tag_repair_dry_run.py`. Everything here is a pure function
over chunk text and metadata so the repair logic can be unit-tested without a
database.

How a tag is meant to be derived: `MetadataExtractor._section_number` returns the
FIRST match of the highest-priority pattern -- real headings first, then a
bracketed cross-reference, then the loosest "section N" mention
(`section_number_provenance` = heading / cross_reference / fallback). A chunk
tagged with `fallback`/`cross_reference` provenance whose text contains a real
heading was therefore tagged by an older extractor that did not yet know that
heading shape; the *current* extractor, re-run on the same text, names the
section. That is the evidence this module uses -- never vector similarity, and
never a section number remembered from the Act.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from app.rag.metadata import (
    _SECTION_NUMBER_PATTERNS,
    SECTION_NUMBER_PROVENANCE_HEADING,
)

# Section-number token as printed: 35, 35A, 35-A, 35 A (not 326 inside a list).
_NUMBER = r"\d{1,4}(?:[ \-]?[A-Z]{1,2})?"

# A provision heading at the start of a line, in the shapes Indian bare Acts use:
#   "35. When police may arrest ...--"   (title then a dash)
#   "35. (1) Any police officer ..."     (number straight into sub-section 1)
#   "2[143A. Power to ...]"              (amendment-insertion marker)
#   "Section 35." / "SECTION 35 -"       (spelled-out keyword form)
# Plain numbered list items ("1. text") are deliberately NOT headings.
HEADING_RE = re.compile(
    r"(?m)^[ \t]*(?:\d{1,2}\[)?(?P<number>" + _NUMBER + r")\.[ \t]+"
    r"(?:\(1\)|(?P<title>[A-Z\[“\"][^\n]{0,180}?)[—–�]"
    r"|(?P<title2>[A-Z\[“\"][^\n]{0,180}?)\.-{1,2})"
)
KEYWORD_HEADING_RE = re.compile(
    r"(?m)^[ \t]*(?:SECTION|Section)[ \t]+(?P<number>" + _NUMBER + r")(?![\dA-Za-z])[ \t]*[.\-—–:]"
)
_WELL_FORMED_RE = re.compile(r"^\d{1,4}[A-Z]{0,2}$")
_TOC_HEADING_COUNT = 8
_NEAR_DISTANCE = 5


def normalize_section(raw: Any) -> str | None:
    """ "35-A"/"35 a"/"35A." -> "35A"; anything that is not a section token -> None."""
    if raw in (None, ""):
        return None
    cleaned = re.sub(r"[\s\-.]", "", str(raw)).upper()
    return cleaned if _WELL_FORMED_RE.match(cleaned) else None


def section_value(section: str | None) -> int | None:
    match = re.match(r"\d+", section or "")
    return int(match.group()) if match else None


@dataclass(frozen=True)
class Heading:
    number: str
    position: int
    title: str
    line: str


def detect_strong_headings(text: str) -> list[Heading]:
    """Every provision heading in `text`, in order. A number that only appears
    inside running prose or a cross-reference list never qualifies: it must open
    a line in one of the heading shapes above."""
    found: dict[int, Heading] = {}
    for match in HEADING_RE.finditer(text or ""):
        number = normalize_section(match.group("number"))
        if number:
            title = (match.group("title") or match.group("title2") or "").strip()
            line_end = text.find("\n", match.start())
            line = text[match.start() : line_end if line_end != -1 else len(text)].strip()
            found[match.start()] = Heading(number, match.start(), title, line[:160])
    for match in KEYWORD_HEADING_RE.finditer(text or ""):
        number = normalize_section(match.group("number"))
        if number and match.start() not in found:
            line_end = text.find("\n", match.start())
            line = text[match.start() : line_end if line_end != -1 else len(text)].strip()
            found[match.start()] = Heading(number, match.start(), "", line[:160])
    return [found[key] for key in sorted(found)]


def current_extractor_view(text: str) -> tuple[str, str] | None:
    """What the CURRENT ingestion extractor would tag this exact text with."""
    for pattern, provenance in _SECTION_NUMBER_PATTERNS:
        match = pattern.search(text or "")
        if match:
            return match.group(1).strip().upper(), provenance
    return None


def classify_chunk(text: str, stored: Any) -> tuple[str, list[str]]:
    """(severity, detected heading numbers). Severity: valid | continuation |
    toc | missing | malformed | suspicious | critical."""
    headings = list(dict.fromkeys(h.number for h in detect_headings(text)))
    if len(headings) >= _TOC_HEADING_COUNT:
        return "toc", headings
    stored_text = str(stored).strip() if stored not in (None, "") else ""
    if not stored_text:
        return ("missing" if headings else "valid"), headings
    if not _WELL_FORMED_RE.match(stored_text):
        return "malformed", headings
    if not headings:
        return "continuation", headings
    if stored_text.upper() in headings:
        return "valid", headings
    stored_number = section_value(stored_text)
    distances = (
        [abs(stored_number - n) for h in headings if (n := section_value(h)) is not None]
        if stored_number is not None
        else []
    )
    if stored_number is not None and distances and min(distances) <= _NEAR_DISTANCE:
        return "suspicious", headings
    return "critical", headings


@dataclass
class ChunkRecord:
    chunk_id: str
    document: str
    text: str
    stored_section: str | None
    stored_provenance: str | None
    act_name: str = ""
    page: Any = None
    # The chunk document's own top-level `section_number` / provenance (written by an
    # earlier pipeline stage, NOT read by retrieval filters). Independent corroboration.
    top_level_section: str | None = None
    top_level_provenance: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


def link_overlap_neighbours(
    chunks: Iterable[ChunkRecord], min_overlap: int = 60
) -> dict[str, tuple[str | None, str | None]]:
    """chunk_id -> (previous chunk id, next chunk id), within one document.

    The chunker carries the last ~250 characters of a buffer (or of a split
    section) into the head of the next chunk, so B follows A exactly when B's
    opening text occurs inside A's tail. Chunks that open on a fresh heading
    carry no overlap and simply have no known previous neighbour; "unknown" is
    never treated as evidence either way."""
    chunks = list(chunks)
    heads: dict[str, list[str]] = {}
    for chunk in chunks:
        head = chunk.text.strip()[:min_overlap]
        if len(head) >= min_overlap:
            heads.setdefault(head, []).append(chunk.chunk_id)
    previous: dict[str, str] = {}
    for chunk in chunks:
        tail = chunk.text[-400:]
        for offset in range(max(len(tail) - min_overlap, 0) + 1):
            for candidate in heads.get(tail[offset : offset + min_overlap], ()):
                if candidate != chunk.chunk_id:
                    previous.setdefault(candidate, chunk.chunk_id)
    following = {prev: nxt for nxt, prev in previous.items()}
    return {c.chunk_id: (previous.get(c.chunk_id), following.get(c.chunk_id)) for c in chunks}


# A contents-table line: "35. When police may arrest without warrant." (no dash,
# nothing after the title). Only trusted inside a chunk that has many of them.
_TOC_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?P<number>" + _NUMBER + r")\.[ \t]+(?P<title>[A-Z][^\n]{4,140}?)\.?[ \t]*$"
)


def section_title_index(chunks: Iterable[ChunkRecord]) -> dict[str, str]:
    """section number -> title, so a report can say what a WRONG tag's section is
    actually called. Titles printed on the provision's own heading win; a
    contents-table line (only in a chunk full of them) fills the gaps."""
    titles: dict[str, str] = {}
    toc_titles: dict[str, str] = {}
    for chunk in chunks:
        for heading in detect_headings(chunk.text):
            if heading.title and heading.number not in titles:
                titles[heading.number] = heading.title[:120]
        toc_lines = list(_TOC_LINE_RE.finditer(chunk.text))
        if len(toc_lines) >= _TOC_HEADING_COUNT:
            for match in toc_lines:
                number = normalize_section(match.group("number"))
                if number and number not in toc_titles:
                    toc_titles[number] = match.group("title").strip()[:120]
    return {**toc_titles, **titles}


@dataclass
class RepairProposal:
    chunk_id: str
    document: str
    page: Any
    category: str  # A | B | C | D
    action: str  # RETAG | REVIEW | NONE
    current_section: str | None
    proposed_section: str | None
    detected_sections: list[str]
    current_title: str | None
    detected_title: str | None
    current_provenance: str | None
    extractor_view: str | None
    confidence: float
    evidence: str
    reason: str
    pattern: str  # failure cluster


def _neighbour_headings(record: ChunkRecord | None) -> tuple[str | None, str | None]:
    """(last, first) heading number in a neighbouring chunk."""
    if record is None:
        return None, None
    headings = detect_headings(record.text)
    return (headings[-1].number if headings else None, headings[0].number if headings else None)


def propose_repair(
    record: ChunkRecord,
    *,
    previous: ChunkRecord | None = None,
    following: ChunkRecord | None = None,
    titles: Mapping[str, str] | None = None,
) -> RepairProposal:
    """Classify one chunk whose tag looks wrong and propose a correction.

    A = clearly wrong and deterministically repairable
    B = likely wrong, needs a human
    C = correct (the tag is supported by the chunk's own text)
    D = insufficient evidence
    """
    titles = titles or {}
    stored = normalize_section(record.stored_section)
    headings = detect_headings(record.text)
    numbers = list(dict.fromkeys(h.number for h in headings))
    extractor = current_extractor_view(record.text)
    extractor_number = normalize_section(extractor[0]) if extractor else None
    extractor_provenance = extractor[1] if extractor else None

    def build(
        category: str,
        action: str,
        proposed: str | None,
        confidence: float,
        evidence: str,
        reason: str,
        pattern: str,
    ) -> RepairProposal:
        heading = next((h for h in headings if h.number == proposed), None) if proposed else None
        return RepairProposal(
            chunk_id=record.chunk_id,
            document=record.document,
            page=record.page,
            category=category,
            action=action,
            current_section=record.stored_section,
            proposed_section=proposed,
            detected_sections=numbers,
            current_title=titles.get(stored or ""),
            detected_title=(
                heading.title if heading and heading.title else titles.get(proposed or "")
            ),
            current_provenance=record.stored_provenance,
            extractor_view=f"{extractor_number}:{extractor_provenance}" if extractor else None,
            confidence=confidence,
            evidence=evidence[:200],
            reason=reason,
            pattern=pattern,
        )

    if not headings:
        return build(
            "D",
            "NONE",
            None,
            0.0,
            "",
            "no heading-shaped line in this chunk",
            "no_heading_evidence",
        )
    if len(numbers) >= _TOC_HEADING_COUNT:
        return build(
            "D", "NONE", None, 0.0, headings[0].line, "contents-table style chunk", "contents_table"
        )
    if stored is None:
        pattern = "missing_section"
    elif not _WELL_FORMED_RE.match(str(record.stored_section).strip().upper()):
        pattern = "malformed_section"
    else:
        pattern = "wrong_section"
    if stored and stored in numbers:
        return build(
            "C",
            "NONE",
            stored,
            1.0,
            next(h.line for h in headings if h.number == stored),
            "stored tag is a heading in this chunk",
            "tag_supported_by_text",
        )

    # Evidence 0: the stored number may be the section THIS chunk continues -- its
    # heading closing the previous chunk -- with the next section merely opening at
    # the tail. That tag is right for the chunk's first part; it is not an error.
    prev_last, _ = _neighbour_headings(previous)
    if stored and prev_last == stored:
        return build(
            "C",
            "NONE",
            stored,
            0.8,
            next(h.line for h in headings if h.number == numbers[0]),
            f"chunk continues section {stored} from the previous chunk and opens {numbers} at its tail",
            "continuation_of_previous_section",
        )
    # How does the stored number appear in this chunk at all? As a cross-reference
    # inside running prose ("... the purposes of section 195 ..."), or not at all.
    stored_evidence = "none"
    if stored:
        mention = re.search(r"(?<![\dA-Za-z])" + re.escape(stored) + r"(?![\dA-Za-z])", record.text)
        stored_evidence = "cross_reference_or_other_mention" if mention else "absent_from_text"

    # Evidence 1: the current extractor reads a REAL heading out of this text.
    extractor_is_heading = (
        extractor_provenance == SECTION_NUMBER_PROVENANCE_HEADING and extractor_number in numbers
    )
    # Evidence 2: the old tag is not a heading in this chunk. Its recorded
    # provenance is NOT trusted on its own ("heading" was found stamped on tags
    # that are plainly a cross-reference number or a year), so what the chunk
    # text shows about the stored number decides.
    weak_stored = (
        record.stored_provenance or "fallback"
    ) != SECTION_NUMBER_PROVENANCE_HEADING or stored_evidence in (
        "cross_reference_or_other_mention",
        "absent_from_text",
    )
    # Evidence 3: document order. The previous chunk must not already be past the
    # proposed section and the next chunk must not start before it.
    proposed = (
        extractor_number if extractor_is_heading else (numbers[0] if len(numbers) == 1 else None)
    )
    if proposed is None:
        return build(
            "B",
            "REVIEW",
            None,
            0.4,
            headings[0].line,
            "several headings and the extractor does not single one out",
            pattern,
        )
    value = section_value(proposed)
    _, next_first = _neighbour_headings(following)
    order_ok = True
    order_known = False
    if prev_last is not None and (pv := section_value(prev_last)) is not None and value is not None:
        order_known = True
        order_ok &= pv <= value
    if (
        next_first is not None
        and (nv := section_value(next_first)) is not None
        and value is not None
    ):
        order_known = True
        order_ok &= value <= nv
    evidence = next(h.line for h in headings if h.number == proposed)
    if not order_ok:
        return build(
            "B",
            "REVIEW",
            proposed,
            0.5,
            evidence,
            "heading contradicts document order of neighbouring chunks",
            "page_boundary_or_order_conflict",
        )
    previous_known = previous is not None
    if extractor_is_heading and weak_stored and len(numbers) == 1:
        confidence = 0.99 if order_known else 0.95
        return build(
            "A",
            "RETAG",
            proposed,
            confidence,
            evidence,
            f"single real heading; stored tag is {stored_evidence.replace('_', ' ')}, not a heading",
            pattern,
        )
    if extractor_is_heading and weak_stored and previous_known and order_known:
        # Several headings: the ingestion convention tags the FIRST one. With the
        # previous chunk known (so it is not a continuation) and document order
        # agreeing, that tag is deterministic -- but the chunk straddles sections.
        return build(
            "A",
            "RETAG",
            proposed,
            0.9,
            evidence,
            f"first of several headings; stored tag is {stored_evidence.replace('_', ' ')}, "
            "previous chunk known and order consistent (chunk straddles sections)",
            "multi_heading_chunk_first_heading",
        )
    corroborated = (
        extractor_is_heading
        and weak_stored
        and normalize_section(record.top_level_section) == proposed
        and record.top_level_provenance == SECTION_NUMBER_PROVENANCE_HEADING
    )
    if corroborated:  # `order_ok` already held, or we returned above
        # No previous chunk to rule out a continuation -- but the chunk's own
        # independently-recorded top-level section (heading provenance) names the
        # same first heading, the stored tag is shown to be a cross-reference or
        # absent from the text, and neighbouring order does not contradict.
        return build(
            "A",
            "RETAG",
            proposed,
            0.93,
            evidence,
            f"first of several headings; stored tag is {stored_evidence.replace('_', ' ')}; "
            "corroborated by the chunk's own top-level section (heading provenance)",
            "multi_heading_chunk_first_heading_corroborated",
        )
    if extractor_is_heading and weak_stored:
        return build(
            "B",
            "REVIEW",
            proposed,
            0.8,
            evidence,
            "several headings; extractor picks the first, a human should confirm "
            "(no previous chunk to rule out a continuation)",
            "multi_heading_chunk",
        )
    return build(
        "B",
        "REVIEW",
        proposed,
        0.6,
        evidence,
        "stored tag disagrees with this chunk's headings and the extractor's view",
        "heading_signal_conflict",
    )


def trim_to_section(text: str, section: str | None) -> str:
    """The part of `text` that is the provision `section` itself.

    A chunk can open with the tail of the PREVIOUS provision and only reach the
    requested section's heading part-way through (BNSS s.35 starts at character
    ~1850 of its chunk). Quoting such a chunk from its first character shows the
    user another section's words under this section's name. When the heading is
    found at a later position, return the text from that heading up to the next
    heading; otherwise return `text` unchanged. A verbatim substring -- nothing
    is rewritten."""
    number = normalize_section(section)
    if not number:
        return text
    headings = detect_headings(text)
    for index, heading in enumerate(headings):
        if heading.number == number:
            if heading.position == 0:
                return text
            end = headings[index + 1].position if index + 1 < len(headings) else len(text)
            return text[heading.position : end]
    return _trim_to_cross_chunk_heading(text, number)


def _trim_to_cross_chunk_heading(text: str, number: str) -> str:
    """`trim_to_section` for a provision whose heading is sentence-shaped and sits
    alone in its chunk (confirmed across chunks, see `confirm_cross_chunk_headings`),
    so `detect_headings` cannot see it. Callers only trim a chunk the retriever
    already chose for this section, so the first line-start `N. <Sentence>` is the
    heading; the span ends at the next heading or the next sentence-shaped line
    numbered `N+1`/`N+2`."""
    if not number.isdigit():
        return text
    wanted = int(number)
    start: int | None = None
    ends = [h.position for h in detect_headings(text)]
    for match in _SENTENCE_HEADING_RE.finditer(text):
        if _FOOTNOTE_OPENER_RE.match(match.group("opener")):
            continue
        value = section_value(normalize_section(match.group("number")))
        if start is None and value == wanted:
            start = match.start()
        elif start is not None and value in (wanted + 1, wanted + 2):
            ends.append(match.start())
    if not start:
        return text
    end = min((position for position in ends if position > start), default=len(text))
    return text[start:end]


# --------------------------------------------------------------------------------
# Sequence-confirmed sentence-shaped headings.
#
# Many Gazette PDFs print a provision's title as a MARGINAL note, so the provision
# itself reads "79. A warrant of arrest may be executed at any place in India." --
# a number followed by an ordinary sentence, with no title, dash or "(1)". No
# per-line pattern can tell that from a numbered list item or a footnote without
# context, and a closed opener vocabulary (see `metadata.SECTION_HEADING_GRAMMATICAL
# _OPENER_RE`) can never cover every opening word. What does distinguish it is the
# NUMBERING: such a line sits in an unbroken ascending run that reaches a heading we
# already trust ("76. ... 77. ... 78. ... 79. ... 80. (1) When a warrant ...").
#
# So a sentence-shaped candidate is accepted only if it is chained, through
# neighbours that differ by at most `_MAX_GAP` in number and ascend in position,
# to a heading in one of the strong shapes. Footnote lines are excluded by their
# fixed openers. An isolated "12. The ..." with no strong heading nearby stays
# unrecognised -- the safe direction.
# --------------------------------------------------------------------------------
_SENTENCE_HEADING_RE = re.compile(
    r"(?m)^[ \t]*(?:\d{1,2}\[)?(?P<number>"
    + _NUMBER
    + r")\.[ \t]+(?P<opener>[A-Z\u201c\"\[(][^\n]{0,200})"
)
_FOOTNOTE_OPENER_RE = re.compile(
    r"^(?:Ins|Subs|Omitted|Rep|Added|Inserted|Substituted|Renumbered|The\s+(?:words|figures|letters"
    r"|brackets|expression|marginal|proviso)|Clause|Sub-?\s?(?:section|clause|rule)|Entry|Vide|See\b"
    r"|S\.|Ss\.|Sec\.|Act\s+\d|Cf\.|w\.e\.f)",
    re.IGNORECASE,
)
_MAX_GAP = 2


def detect_headings(text: str) -> list[Heading]:
    """Every provision heading in `text`: the strong shapes plus sentence-shaped
    headings confirmed by the numbering run they sit in (see above)."""
    strong = detect_strong_headings(text)
    strong_positions = {h.position for h in strong}
    candidates: list[Heading] = []
    for match in _SENTENCE_HEADING_RE.finditer(text or ""):
        if match.start() in strong_positions:
            continue
        number = normalize_section(match.group("number"))
        if not number or _FOOTNOTE_OPENER_RE.match(match.group("opener")):
            continue
        line_end = text.find("\n", match.start())
        line = text[match.start() : line_end if line_end != -1 else len(text)].strip()
        candidates.append(Heading(number, match.start(), "", line[:160]))
    if not candidates or not strong:
        return strong
    merged = sorted([*strong, *candidates], key=lambda h: h.position)
    accepted = {h.position for h in strong}
    changed = True
    while changed:
        changed = False
        for index, heading in enumerate(merged):
            if heading.position in accepted:
                continue
            value = section_value(heading.number)
            for neighbour_index in (index - 1, index + 1):
                if not 0 <= neighbour_index < len(merged):
                    continue
                neighbour = merged[neighbour_index]
                other = section_value(neighbour.number)
                if neighbour.position not in accepted or value is None or other is None:
                    continue
                ascending = (value > other) if neighbour_index < index else (value < other)
                if ascending and abs(value - other) <= _MAX_GAP:
                    accepted.add(heading.position)
                    changed = True
                    break
    return [h for h in merged if h.position in accepted]


# --------------------------------------------------------------------------------
# Cross-chunk chain confirmation.
#
# `detect_headings` confirms a sentence-shaped heading only against neighbours INSIDE
# the same chunk. A provision that sits alone in its chunk ("147. A copy of the order
# ...", chunk before it ends at 146, chunk after opens at 148) has no strong neighbour
# in its own text and stays unrecognised. Across the whole document the numbering
# still proves it: such a candidate belongs to a contiguous RUN of sentence-shaped
# candidates (consecutive members at most `_MAX_GAP` apart) that is bracketed by
# already-recognised headings on BOTH sides. One-sided evidence is never enough, and
# a number that is already a recognised heading elsewhere in the document is never a
# candidate (a list item "3. The accused" inside a provision cannot displace section 3).
# --------------------------------------------------------------------------------
def sentence_heading_candidates(text: str) -> dict[int, str]:
    """Plain-integer sentence-shaped heading lines in `text` that `detect_headings`
    did not itself confirm: number -> the line. Footnote openers are excluded."""
    confirmed = {h.position for h in detect_headings(text)}
    found: dict[int, str] = {}
    for match in _SENTENCE_HEADING_RE.finditer(text or ""):
        if match.start() in confirmed or _FOOTNOTE_OPENER_RE.match(match.group("opener")):
            continue
        number = normalize_section(match.group("number"))
        if number and number.isdigit():
            line_end = text.find("\n", match.start())
            end = line_end if line_end != -1 else len(text)
            found.setdefault(int(number), text[match.start() : end].strip()[:160])
    return found


def confirm_cross_chunk_headings(candidates: Iterable[int], recognised: Iterable[int]) -> set[int]:
    """Candidate numbers confirmed by a run bracketed on both sides by `recognised`
    heading numbers (document-wide). Pure; see the block comment above."""
    known = set(recognised)
    pool = sorted({number for number in candidates if number not in known})
    runs: list[list[int]] = []
    for number in pool:
        if runs and number - runs[-1][-1] <= _MAX_GAP:
            runs[-1].append(number)
        else:
            runs.append([number])
    confirmed: set[int] = set()
    for run in runs:
        below = any(run[0] - gap in known for gap in range(1, _MAX_GAP + 1))
        above = any(run[-1] + gap in known for gap in range(1, _MAX_GAP + 1))
        if below and above:
            confirmed.update(run)
    return confirmed


_GAZETTE_ENGLISH_BODY_RE = re.compile(r"(?m)^[ \t]*(?:MINISTRY|DEPARTMENT|OFFICE)\s+OF\b")


def trim_gazette_front_matter(text: str) -> str:
    """The English body of a Gazette-of-India notification, without the bilingual
    masthead before it.

    An Extraordinary Gazette opens with a Hindi/English masthead ("PUBLISHED BY
    AUTHORITY", registry numbers, the issue date) and only then the issuing
    "MINISTRY OF ..." line and the notification itself. A quote that begins at the
    masthead spends its whole excerpt on that. Applied only to text that carries the
    masthead, and returns a verbatim substring (nothing is rewritten); anything else is
    returned unchanged."""
    if "PUBLISHED BY AUTHORITY" not in text:
        return text
    match = _GAZETTE_ENGLISH_BODY_RE.search(text, text.index("PUBLISHED BY AUTHORITY"))
    return text[match.start() :] if match else text
