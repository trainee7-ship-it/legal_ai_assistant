"""Page-aware text blocks and segmentation for document analysis.

A document is a list of `TextBlock`s (one per indexed chunk, each carrying the
page it was read from, or `None` when the format has no pages). Segmentation
packs consecutive blocks into pieces no larger than the per-call budget. It
never drops text: a block bigger than the budget is split on paragraph, then
sentence, then character boundaries, so every character of the document lands
in exactly one segment.

Page numbers are never invented. A segment's `pages` lists only pages that
some block in it actually carried.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

# Characters reserved per block for the "[Page N]" marker line.
_MARKER_OVERHEAD = 24

_QUOTES = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        " ": " ",
    }
)


@dataclass(frozen=True)
class TextBlock:
    text: str
    page: int | None = None


@dataclass(frozen=True)
class Segment:
    index: int
    text: str
    pages: tuple[int, ...]
    blocks: tuple[TextBlock, ...]

    @property
    def label(self) -> str:
        if not self.pages:
            return f"part {self.index + 1}"
        first, last = self.pages[0], self.pages[-1]
        span = f"page {first}" if first == last else f"pages {first}-{last}"
        return f"part {self.index + 1} ({span})"


def normalize(text: str) -> str:
    """Case-folded, whitespace-collapsed, quote/dash-folded form used for every
    "is this excerpt really in the document" comparison."""
    return re.sub(r"\s+", " ", (text or "").translate(_QUOTES)).strip().lower()


def blocks_from_text(text: str, max_chars: int) -> list[TextBlock]:
    """A pasted text (no pages) as blocks of at most `max_chars`."""
    return [TextBlock(piece, None) for piece in _split_piece(text, max_chars) if piece.strip()]


def _split_piece(text: str, limit: int) -> list[str]:
    """`text` cut into pieces of at most `limit` characters, at the most natural
    boundary available, losing nothing."""
    if limit <= 0 or len(text) <= limit:
        return [text]
    pieces: list[str] = []
    remainder = text
    while len(remainder) > limit:
        window = remainder[:limit]
        cut = max(window.rfind("\n\n"), window.rfind("\n"))
        if cut < limit // 2:
            sentence = max(window.rfind(". "), window.rfind("। "), window.rfind("? "))
            cut = sentence + 1 if sentence >= limit // 2 else -1
        if cut < limit // 2:
            cut = window.rfind(" ")
        if cut < limit // 2:
            cut = limit
        pieces.append(remainder[:cut])
        remainder = remainder[cut:].lstrip("\n")
    if remainder:
        pieces.append(remainder)
    return pieces


def _render(block: TextBlock, with_pages: bool) -> str:
    if not with_pages:
        return block.text
    marker = f"[Page {block.page}]" if block.page is not None else "[Page not recorded]"
    return f"{marker}\n{block.text}"


def build_segments(blocks: Sequence[TextBlock], max_chars: int) -> list[Segment]:
    """Greedy page-order packing of `blocks` into segments of at most
    `max_chars` rendered characters."""
    usable = [block for block in blocks if block.text and block.text.strip()]
    if not usable:
        return []
    with_pages = any(block.page is not None for block in usable)
    overhead = _MARKER_OVERHEAD if with_pages else 0
    piece_limit = max(1, max_chars - overhead)

    pieces: list[TextBlock] = []
    for block in usable:
        for part in _split_piece(block.text, piece_limit):
            if part.strip():
                pieces.append(TextBlock(part, block.page))

    segments: list[Segment] = []
    current: list[TextBlock] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        if not current:
            return
        pages = tuple(sorted({b.page for b in current if b.page is not None}))
        text = "\n\n".join(_render(b, with_pages) for b in current)
        segments.append(Segment(len(segments), text, pages, tuple(current)))
        current, size = [], 0

    for piece in pieces:
        rendered = len(_render(piece, with_pages)) + 2
        if current and size + rendered > max_chars:
            flush()
        current.append(piece)
        size += rendered
    flush()
    return segments


def locate_page(blocks: Sequence[TextBlock], excerpt: str) -> int | None:
    """The page of the first block containing `excerpt` (compared on
    `normalize`d text), or `None` when it cannot be located. Used so a page is
    attached to a finding only when the quoted text really is on that page."""
    needle = normalize(excerpt)[:120]
    if len(needle) < 12:
        return None
    for block in blocks:
        if needle in normalize(block.text):
            return block.page
    return None


def contains_verbatim(blocks: Sequence[TextBlock], excerpt: str) -> bool:
    """Whether `excerpt` appears, whole, in the document text (whitespace, case,
    quote and dash style folded). Stricter than `locate_page`, which only checks
    a prefix."""
    needle = normalize(excerpt)
    if not needle:
        return False
    return any(needle in normalize(block.text) for block in blocks)
