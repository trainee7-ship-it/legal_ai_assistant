"""Cache for completed document analyses (and the per-section results under them).

What makes a cached analysis reusable is exactly what determines it, so all of
that is in the key:

* the document's immutable identity (`document_id`) AND its content (a hash of
  the text actually analysed -- a re-extraction or OCR change yields a new key);
* a fingerprint of everything that shapes the answer: the three prompts, the
  segmentation/limit settings, the injection policy, the analysis type and the
  response language, plus an explicit schema version to bump when the response
  model changes.

Access control is not this module's job and is not skipped: `DocumentService`
reads the cache only AFTER it has resolved the document and checked ownership,
and the document id in the key means one document's entry can never answer for
another.

Only a `completed` analysis is stored. A partial or fallback result describes a
failure, not the document, and replaying it later as if it were the analysis
would be wrong; those are recomputed (their already-finished sections come from
the per-section cache, so a retry converges instead of starting over).

Redis is best effort. Any cache failure is a miss, never an error.
"""

import asyncio
import hashlib
from collections.abc import Awaitable, Callable
from typing import Any

import orjson
import structlog

from app.cache.redis_client import CACHE_UNAVAILABLE_ERRORS, redis_client
from app.core.config import settings
from app.llm.prompts import prompt_registry
from app.observability.metrics import metrics
from app.services.document_text import Segment

log = structlog.get_logger(__name__)

# Bump when `DocumentAnalysisResponse` or the merge/synthesis logic changes in a
# way that makes an old cached result wrong to replay.
ANALYSIS_SCHEMA_VERSION = "docanalysis-v1"
_PREFIX = "legal:docanalysis"
_PROMPTS = (
    "document_analysis_prompt",
    "document_segment_analysis_prompt",
    "document_synthesis_prompt",
)


def content_hash(texts: list[str]) -> str:
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8", "replace"))
        digest.update(b"\x00")
    return digest.hexdigest()[:32]


def config_fingerprint(analysis_type: str, language: str) -> str:
    parts = [
        ANALYSIS_SCHEMA_VERSION,
        analysis_type,
        language,
        str(settings.document_analysis_max_chars),
        str(settings.document_analysis_max_segments),
        settings.document_injection_policy,
    ]
    parts.extend(prompt_registry.load(name) for name in _PROMPTS)
    return hashlib.sha1("\x1f".join(parts).encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


def analysis_key(document_id: str, text_hash: str, fingerprint: str) -> str:
    return f"{_PREFIX}:{document_id}:{text_hash}:{fingerprint}"


def _index_key(document_id: str) -> str:
    return f"{_PREFIX}:index:{document_id}"


class DocumentAnalysisCache:
    def __init__(self) -> None:
        # In-process single-flight: concurrent analyses of the same document
        # wait for the first instead of paying for the same model calls twice.
        self._locks: dict[str, tuple[asyncio.Lock, int]] = {}

    @property
    def enabled(self) -> bool:
        return settings.document_analysis_cache_enabled

    # -- storage -----------------------------------------------------------

    async def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        try:
            raw = await redis_client.client.get(key)
            if raw is None:
                return None
            value = orjson.loads(raw)
        except CACHE_UNAVAILABLE_ERRORS:
            return None
        return value if isinstance(value, dict) else None

    async def set(self, document_id: str, key: str, value: dict[str, Any]) -> bool:
        if not self.enabled:
            return False
        ttl = settings.document_analysis_cache_ttl_seconds
        try:
            client = redis_client.client
            await client.set(key, orjson.dumps(value), ex=ttl)
            # The index lets deletion find every entry for a document without
            # scanning the keyspace.
            await client.sadd(_index_key(document_id), key)
            await client.expire(_index_key(document_id), ttl)
        except CACHE_UNAVAILABLE_ERRORS:
            return False
        return True

    async def invalidate_document(self, document_id: str) -> int:
        """Removes every cached analysis and section result for a document.
        Raises on a Redis failure so the caller does not report the document
        as fully deleted while cached analysis text may remain (the entries
        also expire on their own TTL)."""
        removed = 0
        try:
            client = redis_client.client
            keys = [
                key.decode() if isinstance(key, bytes) else str(key)
                async for key in client.sscan_iter(_index_key(document_id))
            ]
            if keys:
                removed = int(await client.delete(*keys))
            await client.delete(_index_key(document_id))
        except CACHE_UNAVAILABLE_ERRORS as exc:
            if isinstance(exc, RuntimeError):
                # No Redis in this deployment: nothing was ever cached.
                return 0
            log.warning(
                "document_cache_invalidation_failed",
                document_id=document_id,
                error_type=type(exc).__name__,
            )
            raise
        if removed:
            metrics.increment("document_analysis_cache_invalidated", removed)
        return removed

    # -- single flight -----------------------------------------------------

    async def get_or_compute(
        self,
        document_id: str,
        key: str,
        compute: Callable[[], Awaitable[dict[str, Any]]],
        *,
        cacheable: Callable[[dict[str, Any]], bool],
    ) -> tuple[dict[str, Any], bool]:
        """`(value, from_cache)`. A failed or non-cacheable result is returned
        to the caller but never stored."""
        cached = await self.get(key)
        if cached is not None:
            metrics.increment("document_analysis_cache_hit")
            return cached, True
        lock, users = self._locks.get(key, (asyncio.Lock(), 0))
        self._locks[key] = (lock, users + 1)
        try:
            async with lock:
                cached = await self.get(key)
                if cached is not None:
                    metrics.increment("document_analysis_cache_hit")
                    return cached, True
                metrics.increment("document_analysis_cache_miss")
                value = await compute()
                if cacheable(value) and await self.set(document_id, key, value):
                    metrics.increment("document_analysis_cache_store")
                return value, False
        finally:
            lock_now, users_now = self._locks[key]
            if users_now <= 1:
                self._locks.pop(key, None)
            else:
                self._locks[key] = (lock_now, users_now - 1)


class SectionCache:
    """Per-section results for one document analysis (the `SegmentCache` the
    pipeline expects). Keyed by the section's own text, so an unchanged section
    is reused and an edited one is recomputed."""

    def __init__(
        self, cache: DocumentAnalysisCache, document_id: str, text_hash: str, fingerprint: str
    ) -> None:
        self.cache = cache
        self.document_id = document_id
        self.prefix = f"{_PREFIX}:seg:{document_id}:{text_hash}:{fingerprint}"

    def _key(self, segment: Segment) -> str:
        digest = hashlib.sha1(segment.text.encode("utf-8", "replace"), usedforsecurity=False)
        return f"{self.prefix}:{segment.index}:{digest.hexdigest()[:16]}"

    async def get(self, segment: Segment) -> dict[str, Any] | None:
        value = await self.cache.get(self._key(segment))
        if value is not None:
            metrics.increment("document_analysis_section_cache_hit")
        return value

    async def set(self, segment: Segment, data: dict[str, Any]) -> None:
        await self.cache.set(self.document_id, self._key(segment), data)


document_analysis_cache = DocumentAnalysisCache()
