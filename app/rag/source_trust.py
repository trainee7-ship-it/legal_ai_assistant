"""Trust signals about WHICH copy of an Act a chunk came from.

An operator can flag a document as a redundant second scan of an Act that is
also indexed from its official source (`document_key` ending "-dup", or a
`version_label` opening "Redundant duplicate ..."). Such a copy stays
retrievable -- it may be the only place a provision was extracted cleanly --
but it must never outrank, or be the only copy an exact citation is answered
from, while a trusted copy of the same Act exists: its chunk boundaries and
section tags are the unreliable ones (BNSS s.35's heading sits at the very tail
of a duplicate-scan chunk that mostly holds the previous provision).

This module only READS metadata; it never changes a document's status.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from app.schemas.common import RetrievedChunk

_DUPLICATE_DOCUMENT_KEY_RE = re.compile(r"(?:^|[-_])dup(?:licate)?$", re.IGNORECASE)
_DUPLICATE_VERSION_LABEL_RE = re.compile(r"^\s*redundant\s+duplicate\b", re.IGNORECASE)

# Score subtracted from a flagged-duplicate chunk during reranking, so the
# trusted copy wins an otherwise near-equal contest. A preference, not a filter.
DUPLICATE_SOURCE_PENALTY = 0.05


def is_flagged_duplicate_source(metadata: Mapping[str, Any] | None) -> bool:
    metadata = metadata or {}
    return bool(
        _DUPLICATE_DOCUMENT_KEY_RE.search(str(metadata.get("document_key") or ""))
        or _DUPLICATE_VERSION_LABEL_RE.search(str(metadata.get("version_label") or ""))
    )


def prefer_trusted_sources(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Stable reorder: chunks from flagged-duplicate documents go last."""
    return sorted(chunks, key=lambda chunk: is_flagged_duplicate_source(chunk.metadata))
