"""Cheap structural checks on how a statute was chunked.

Every bug found in the 2026-10-12 audit was silent: sections merged into their
neighbour because their heading shape was not recognised, chunks tagged from a
cross-reference, a mislabelled Act name. Nothing failed -- questions about the
missing sections just returned "no verified document". These checks run at index
time (log a warning) and from `scripts/kb_quality_audit.py` (whole-KB report) so the
same class of problem is visible the day a document is ingested.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# A statute/instrument with fewer numeric sections than this is too small for a
# sequence-gap check to mean anything.
MIN_SECTIONS_FOR_GAP_CHECK = 30
# Share of the 1..max range that may be absent before it is reported.
MAX_MISSING_SHARE = 0.10
# Share of non-index chunks without a section tag before it is reported.
MAX_UNTAGGED_SHARE = 0.35
MIN_CHUNKS_FOR_UNTAGGED_CHECK = 10
# Largest step between consecutive section numbers still treated as one sequence.
MAX_JUMP = 25

_LEADING_INT_RE = re.compile(r"^(\d{1,4})")


def _dense_maximum(numbers: set[int]) -> int:
    """Largest number reached before the first jump of more than MAX_JUMP.

    A stray tag such as a year ("2014") or a cross-referenced section of another
    Act must not stretch the expected range and make a complete Act look gappy."""
    last = 0
    for n in sorted(numbers):
        if n - last > MAX_JUMP:
            break
        last = n
    return last


@dataclass
class ChunkingQuality:
    chunk_count: int
    untagged_share: float
    numeric_sections: int
    max_section: int
    missing_sections: list[int] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues


def assess_chunking(section_numbers: list[str | None]) -> ChunkingQuality:
    """`section_numbers` holds one entry per chunk (None/"" when untagged)."""
    total = len(section_numbers)
    untagged = sum(1 for value in section_numbers if not value)
    share = untagged / total if total else 0.0
    numbers = {
        int(match.group(1))
        for value in section_numbers
        if value and (match := _LEADING_INT_RE.match(str(value)))
    }
    maximum = _dense_maximum(numbers)
    missing: list[int] = []
    issues: list[str] = []
    if total >= MIN_CHUNKS_FOR_UNTAGGED_CHECK and share > MAX_UNTAGGED_SHARE:
        issues.append(f"{untagged}/{total} chunks ({share:.0%}) carry no section number")
    if len(numbers) >= MIN_SECTIONS_FOR_GAP_CHECK:
        missing = [n for n in range(1, maximum + 1) if n not in numbers]
        if maximum and len(missing) / maximum > MAX_MISSING_SHARE:
            issues.append(
                f"{len(missing)} of sections 1..{maximum} have no chunk of their own "
                f"(first missing: {missing[:8]})"
            )
    return ChunkingQuality(total, share, len(numbers), maximum, missing, issues)
