"""Deleting an uploaded document, completely and honestly, and expiring temporary ones.

What "delete" covers (every step is idempotent and safe to retry):

1. **retire** -- the document's chunks are withdrawn from every retrieval path at
   once (`document_status="deleting"` in Mongo and the BM25/ANN mirrors), so the
   content is unreachable even if a later step fails;
2. **chunks** -- the indexed text and embeddings are physically removed (Mongo,
   BM25 and ANN mirrors);
3. **versions** -- the document's version-ledger rows;
4. **transcript** -- any stored formatted retype of the document;
5. **cache** -- cached analyses and per-section results (Redis);
6. **file** -- the uploaded file on disk;
7. **record** -- the document record itself, LAST, so a failed run can be found
   and retried.

A deletion is reported complete only if every required step succeeded. If any
failed the document record stays, marked `deletion_state="partial"` with the
failed step names, `DocumentCleanupError` is raised (HTTP 503) and the periodic
sweeper retries it. Clearing the conversation's pointer to the document is
cosmetic and best effort.

NOT covered, because it is outside this application's control: database or file
backups, infrastructure snapshots, application logs (which hold document ids but
never document text), and any copy the external AI/OCR provider retained under
its own policy. Cached entries also expire on their own TTL. See
`docs/DOCUMENT_PRIVACY.md`.
"""

import asyncio
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog

from app.core.config import settings
from app.core.exceptions import AppError
from app.models.collections import DOCUMENT_VERSIONS
from app.repositories.base import MongoRepository
from app.repositories.document_transcripts import DocumentTranscriptRepository
from app.repositories.documents import DocumentRepository
from app.services.document_analysis_cache import DocumentAnalysisCache, document_analysis_cache

log = structlog.get_logger(__name__)

# The server-generated storage key `DocumentService.upload_and_index` writes:
# `<uuid4><suffix>`. Anything else is not a file this service created.
_STORAGE_KEY = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\.[a-z0-9]{1,8}$"
)

REQUIRED_STEPS = ("retire", "chunks", "versions", "transcript", "cache", "file")


class DocumentCleanupError(AppError):
    """Deletion did not fully complete; the document is retired and will be retried."""

    status_code = 503
    code = "document_cleanup_incomplete"


class _VersionRepository(MongoRepository):
    collection_name = DOCUMENT_VERSIONS


@dataclass
class PurgeReport:
    document_id: str
    chunks_deleted: int = 0
    steps: dict[str, str] = field(default_factory=dict)
    failed: list[str] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.failed


def retention_expiry(user_id: str | None, now: datetime | None = None) -> datetime | None:
    """When a new upload should expire, or `None` for "keep until deleted".

    Uploads with no signed-in owner are temporary session uploads and expire
    after `session_upload_retention_hours`. Signed-in users' documents are
    persistent unless `user_upload_retention_days` is set. Retention can be
    turned off entirely with `DOCUMENT_RETENTION_ENABLED=false`."""
    if not settings.document_retention_enabled:
        return None
    moment = now or datetime.now(UTC)
    if not user_id:
        return moment + timedelta(hours=settings.session_upload_retention_hours)
    if settings.user_upload_retention_days > 0:
        return moment + timedelta(days=settings.user_upload_retention_days)
    return None


class DocumentLifecycle:
    def __init__(
        self,
        *,
        documents: Any = None,
        vector_store: Any = None,
        versions: Any = None,
        transcripts: Any = None,
        cache: DocumentAnalysisCache | None = None,
        upload_dir: Path | None = None,
        memory: Any = None,
    ) -> None:
        self.documents = documents or DocumentRepository()
        self.versions = versions or _VersionRepository()
        self.transcripts = transcripts or DocumentTranscriptRepository()
        self.cache = cache or document_analysis_cache
        self.upload_dir = upload_dir
        self.memory = memory
        self._vector_store = vector_store

    @property
    def vector_store(self) -> Any:
        if self._vector_store is None:
            from app.rag.vector_store import MongoVectorStore

            self._vector_store = MongoVectorStore()
        return self._vector_store

    # ------------------------------------------------------------------ purge

    async def purge(self, document_id: str, record: dict[str, Any] | None = None) -> PurgeReport:
        """Removes everything held for `document_id`. No authorization here: the
        caller (owner-checked delete, or the retention sweeper) has already
        decided this document must go."""
        record = record or await self.documents.find_by_id(document_id)
        report = PurgeReport(document_id)
        await self._mark(document_id, "pending")

        async def retire() -> None:
            await self.vector_store.retire_document_chunks(document_id)

        async def chunks() -> None:
            report.chunks_deleted = int(await self.vector_store.delete_version_chunks(document_id))

        async def versions() -> None:
            await self.versions.collection.delete_many({"document_id": document_id})

        async def transcript() -> None:
            await self.transcripts.delete_by_id(document_id)

        async def cache() -> None:
            await self.cache.invalidate_document(document_id)

        async def file() -> None:
            await self._delete_file((record or {}).get("filename"))

        for name, step in (
            ("retire", retire),
            ("chunks", chunks),
            ("versions", versions),
            ("transcript", transcript),
            ("cache", cache),
            ("file", file),
        ):
            await self._run(report, name, step)

        await self._clear_session_reference(record, document_id)

        if report.failed:
            await self._mark(document_id, "partial", failed=report.failed)
            log.warning(
                "document_cleanup_incomplete", document_id=document_id, failed=report.failed
            )
            return report
        try:
            await self.documents.delete_by_id(document_id)
            report.steps["record"] = "ok"
        except Exception as exc:  # noqa: BLE001 - reported, never raised past the report
            report.steps["record"] = "failed"
            report.failed.append("record")
            log.warning(
                "document_cleanup_step_failed",
                document_id=document_id,
                step="record",
                error_type=type(exc).__name__,
            )
        return report

    @staticmethod
    async def _run(report: PurgeReport, name: str, step: Any) -> None:
        try:
            await step()
            report.steps[name] = "ok"
        except Exception as exc:  # noqa: BLE001 - one failed step must not stop the others
            report.steps[name] = "failed"
            report.failed.append(name)
            log.warning(
                "document_cleanup_step_failed",
                document_id=report.document_id,
                step=name,
                error_type=type(exc).__name__,
            )

    async def _mark(self, document_id: str, state: str, *, failed: list[str] | None = None) -> None:
        updates: dict[str, Any] = {"deletion_state": state, "index_status": "deleting"}
        if failed is not None:
            updates["deletion_failed_steps"] = failed
        try:
            await self.documents.update_by_id(document_id, updates)
        except Exception as exc:  # noqa: BLE001 - a missing marker must not block the deletion itself
            log.info("document_deletion_mark_failed", error_type=type(exc).__name__)

    def _directory(self) -> Path:
        return Path(self.upload_dir or settings.upload_storage_dir)

    async def _delete_file(self, storage_key: str | None) -> None:
        """Removes the uploaded file. A missing file is success (idempotent); a
        name that is not one of our storage keys is never touched."""
        if not storage_key:
            return
        name = Path(str(storage_key)).name
        if name != str(storage_key) or not _STORAGE_KEY.match(name):
            log.info("document_file_not_a_storage_key_skipped")
            return
        directory = self._directory().resolve()
        target = (directory / name).resolve()
        if target.parent != directory:
            return
        await asyncio.to_thread(target.unlink, True)

    async def _clear_session_reference(
        self, record: dict[str, Any] | None, document_id: str
    ) -> None:
        session_id = (record or {}).get("owner_session_id")
        if not session_id:
            return
        try:
            from app.memory.store import ConversationMemoryStore

            store = self.memory or ConversationMemoryStore()
            memory = await store.load(session_id)
            remaining = [
                item
                for item in (memory.get("uploaded_documents") or [])
                if isinstance(item, dict) and item.get("document_id") != document_id
            ]
            updates: dict[str, Any] = {"uploaded_documents": remaining}
            if memory.get("last_uploaded_document_id") == document_id:
                updates["last_uploaded_document_id"] = (
                    remaining[-1]["document_id"] if remaining else None
                )
            await store.update(session_id, **updates)
        except Exception as exc:  # noqa: BLE001 - cosmetic pointer cleanup, best effort
            log.info("document_session_reference_cleanup_failed", error_type=type(exc).__name__)

    # --------------------------------------------------------------- sweeping

    async def sweep(self, *, limit: int = 100, now: datetime | None = None) -> dict[str, int]:
        """One retention pass: expire due temporary uploads and retry deletions
        that previously left work behind."""
        moment = now or datetime.now(UTC)
        stats = {"expired": 0, "retried": 0, "failed": 0}
        due = {"expires_at": {"$ne": None, "$lte": moment}}
        retry = {"deletion_state": {"$in": ["pending", "partial"]}}
        cursor = self.documents.collection.find({"$or": [due, retry]}).limit(limit)
        async for record in cursor:
            document_id = str(record["_id"])
            retried = record.get("deletion_state") in {"pending", "partial"}
            report = await self.purge(document_id, record)
            if report.complete:
                stats["retried" if retried else "expired"] += 1
            else:
                stats["failed"] += 1
        if stats["expired"] or stats["retried"] or stats["failed"]:
            log.info("document_retention_sweep", **stats)
        return stats


class DocumentRetentionScheduler:
    """Runs `DocumentLifecycle.sweep` periodically (same shape as the KB
    automation schedulers; started and stopped from the FastAPI lifespan)."""

    def __init__(self, lifecycle: DocumentLifecycle | None = None) -> None:
        self.lifecycle = lifecycle
        self.task: asyncio.Task[None] | None = None

    def start(self) -> None:
        if settings.document_retention_enabled and (self.task is None or self.task.done()):
            self.lifecycle = self.lifecycle or DocumentLifecycle()
            self.task = asyncio.create_task(self._loop())

    async def close(self) -> None:
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
            self.task = None

    async def _loop(self) -> None:
        assert self.lifecycle is not None
        while True:
            try:
                await self.lifecycle.sweep()
                from app.services.document_jobs import sweep_stale_jobs

                await sweep_stale_jobs()
            except Exception as exc:  # noqa: BLE001 - the loop must survive any single failure
                log.error("document_retention_cycle_failed", error_type=type(exc).__name__)
            await asyncio.sleep(max(60, settings.document_cleanup_interval_minutes * 60))


document_retention_scheduler = DocumentRetentionScheduler()
