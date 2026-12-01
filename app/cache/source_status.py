"""Serve-time check that a cached answer's cited sources are still usable.

A cached answer is only as trustworthy as the documents it cites. Between
store and serve a document may have been archived (`document_status=
superseded`), withdrawn, or sent back to review. The KB-generation counter
normally makes such entries unreachable, but the counter lives in Redis; this
check does not depend on it, so it is the backstop when the counter was lost,
reset, or not bumped by a manual database edit.

Fails closed: if the status cannot be established, the source is treated as
unusable and the caller falls through to normal retrieval.
"""

from __future__ import annotations

import time
from collections.abc import Iterable

import structlog
from pymongo.errors import PyMongoError

from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA

log = structlog.get_logger(__name__)

_ACTIVE_STATE = {
    "metadata.document_status": "active",
    "metadata.review_status": "approved",
    # `verified` (human) or `machine_verified` (cross-checked against the
    # official source URL): the two statuses docs/SOURCE_VERIFICATION_CHECKLIST.md
    # accepts for retrieval.
    "metadata.verification_status": {"$in": ["verified", "machine_verified"]},
}
_MEMO_TTL_SECONDS = 30.0
_MEMO_MAX_ENTRIES = 512
# (source_document, kb_generation) -> (checked_at, usable). Keyed by generation
# so any KB mutation that bumps it discards every memoised verdict implicitly.
_memo: dict[tuple[str, int], tuple[float, bool]] = {}


def clear_memo() -> None:
    _memo.clear()


async def _usable(source_document: str, generation: int) -> bool:
    key = (source_document, generation)
    now = time.monotonic()
    hit = _memo.get(key)
    if hit is not None and now - hit[0] < _MEMO_TTL_SECONDS:
        return hit[1]
    try:
        found = await mongodb.db[EMBEDDINGS_METADATA].find_one(
            {"metadata.source_document": source_document, **_ACTIVE_STATE}, {"_id": 1}
        )
        usable = found is not None
    except (PyMongoError, RuntimeError, AttributeError) as exc:
        # `RuntimeError`/`AttributeError`: database handle not initialised.
        log.warning("cache_source_status_check_failed", error=type(exc).__name__)
        return False  # fail closed; deliberately not memoised
    if len(_memo) >= _MEMO_MAX_ENTRIES:
        _memo.clear()
    _memo[key] = (now, usable)
    return usable


async def unusable_sources(source_documents: Iterable[str], generation: int) -> list[str]:
    """Source documents with no active + approved + verified chunk."""
    bad: list[str] = []
    for source_document in sorted({s for s in source_documents if s}):
        if not await _usable(source_document, generation):
            bad.append(source_document)
    return bad
