"""Asynchronous document uploads with real progress.

`POST /upload` still works unchanged for callers that want to wait. For a large
scan that is a long, silent request; this module runs the same indexing in the
background and reports where it is.

Lifecycle of a job::

    stage_upload()  -> validated + scanned file on disk (errors are immediate 4xx)
    queued          -> waiting for an indexing slot (`document_index_concurrency`)
    running         -> extraction / ocr / chunking / embedding / indexing
    completed       -> ONLY after indexing finished and the document is retrievable
    failed          -> file kept so the job can be retried
    cancelled       -> file removed; staged chunks cleaned by the pipeline

Guarantees:

* `completed` is never reported early: the job is marked complete only after
  `index_staged` returns, i.e. after the new version is active.
* Cancellation is cooperative. The pipeline checks at page/stage boundaries and
  unwinds through its normal failure cleanup, instead of a task being killed in
  the middle of a database write.
* Progress does not block or duplicate work: writes are throttled, run on the
  event loop, and worker threads only schedule updates.
* A process restart cannot leave a job "running" forever: on startup every
  queued/running job is marked failed (interrupted) and stays retryable.
* A job is visible only to its owner. Anyone else gets "not found".

Retry means "run the indexing again on the file already received", bounded by
`upload_job_max_attempts`. Failed/cancelled jobs and their staged files are
removed by the retention sweeper after `upload_job_retention_hours`.
"""

import asyncio
import time
from contextlib import suppress
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import structlog
from fastapi import UploadFile

from app.core.config import settings
from app.core.exceptions import AppError, BadRequestError, NotFoundError, ServiceUnavailableError
from app.models.collections import DOCUMENT_UPLOAD_JOBS
from app.rag.progress import UploadCancelled, progress_scope
from app.repositories.base import MongoRepository
from app.schemas.document import UploadJobError, UploadJobResponse, UploadResponse
from app.services.upload_ownership import owner_upload_lock

log = structlog.get_logger(__name__)

TERMINAL = {"completed", "failed", "cancelled"}
# Where each stage sits on the 0-100 bar; progress within a stage is interpolated.
_STAGE_RANGE: dict[str, tuple[int, int]] = {
    "upload": (0, 5),
    "extraction": (5, 25),
    "ocr": (25, 60),
    "chunking": (60, 65),
    "embedding": (65, 90),
    "indexing": (90, 99),
    "done": (100, 100),
}
_PERSIST_INTERVAL_SECONDS = 0.4


class UploadJobRepository(MongoRepository):
    collection_name = DOCUMENT_UPLOAD_JOBS


def percent_for(stage: str, done: int | None, total: int | None) -> int:
    low, high = _STAGE_RANGE.get(stage, (0, 0))
    if stage == "done":
        return 100
    if done is None or not total:
        return low
    fraction = max(0.0, min(1.0, done / total))
    return int(low + (high - low) * fraction)


class JobProgress:
    """The `ProgressReporter` for one job."""

    def __init__(self, service: "UploadJobService", job_id: str) -> None:
        self.service = service
        self.job_id = job_id
        self.loop = asyncio.get_running_loop()
        self.cancelled = False
        self._last_persist = 0.0
        self._last_stage = ""
        self._pending: dict[str, Any] | None = None

    def request_cancel(self) -> None:
        self.cancelled = True

    async def report(
        self, stage: str, done: int | None, total: int | None, message: str | None
    ) -> None:
        if self.cancelled:
            raise UploadCancelled()
        update: dict[str, Any] = {
            "stage": stage,
            "processed_pages": done,
            "total_pages": total,
            "progress_percent": percent_for(stage, done, total),
        }
        if message:
            update["message"] = message
        now = time.monotonic()
        stage_changed = stage != self._last_stage
        finished_stage = done is not None and total is not None and done >= total
        if not (
            stage_changed or finished_stage or now - self._last_persist >= _PERSIST_INTERVAL_SECONDS
        ):
            self._pending = update  # coalesced into the next write
            return
        self._last_stage = stage
        self._last_persist = now
        self._pending = None
        await self.service.repository.update_by_id(self.job_id, update)

    def report_threadsafe(
        self, stage: str, done: int | None, total: int | None, message: str | None
    ) -> None:
        async def _safe() -> None:
            with suppress(UploadCancelled):
                await self.report(stage, done, total, message)

        self.loop.call_soon_threadsafe(lambda: self.loop.create_task(_safe()))


class UploadJobService:
    def __init__(self) -> None:
        self.repository = UploadJobRepository()
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._reporters: dict[str, JobProgress] = {}
        self._semaphore: asyncio.Semaphore | None = None

    # ------------------------------------------------------------ plumbing

    def _slot(self) -> asyncio.Semaphore:
        if self._semaphore is None:
            self._semaphore = asyncio.Semaphore(settings.document_index_concurrency)
        return self._semaphore

    @staticmethod
    def _upload_dir() -> Path:
        return Path(settings.upload_storage_dir)

    @staticmethod
    def _owns(job: dict[str, Any], user_id: str | None, session_id: str | None) -> bool:
        if job.get("owner_user_id"):
            return bool(user_id) and user_id == job["owner_user_id"]
        return bool(session_id) and session_id == job.get("owner_session_id")

    async def _owned(
        self, job_id: str, user_id: str | None, session_id: str | None
    ) -> dict[str, Any]:
        job = await self.repository.find_by_id(job_id)
        if job is None or not self._owns(job, user_id, session_id):
            # Someone else's job is indistinguishable from a missing one.
            raise NotFoundError("That upload is not available.")
        return job

    def view(self, job: dict[str, Any]) -> UploadJobResponse:
        status = job.get("status", "queued")
        file_present = (
            bool(job.get("storage_key")) and (self._upload_dir() / str(job["storage_key"])).exists()
        )
        can_retry = (
            status == "failed"
            and file_present
            and int(job.get("attempts", 1)) < settings.upload_job_max_attempts
        )
        result = job.get("result")
        error = job.get("error")
        return UploadJobResponse(
            job_id=str(job["_id"]),
            filename=str(job.get("filename", "document")),
            status=status,
            stage=job.get("stage", "upload"),
            message=str(job.get("message") or ""),
            processed_pages=job.get("processed_pages"),
            total_pages=job.get("total_pages"),
            progress_percent=int(job.get("progress_percent") or 0),
            document_id=job.get("document_id"),
            result=UploadResponse.model_validate(result) if result else None,
            error=UploadJobError.model_validate(error) if error else None,
            attempts=int(job.get("attempts", 1)),
            can_cancel=status in {"queued", "running"},
            can_retry=can_retry,
            created_at=job.get("created_at"),
            updated_at=job.get("updated_at"),
        )

    # ------------------------------------------------------------- commands

    async def submit(
        self, service: Any, file: UploadFile, *, session_id: str | None, user_id: str | None
    ) -> UploadJobResponse:
        async with owner_upload_lock(user_id):
            return await self._submit(service, file, session_id=session_id, user_id=user_id)

    async def _submit(
        self,
        service: Any,
        file: UploadFile,
        *,
        session_id: str | None,
        user_id: str | None,
    ) -> UploadJobResponse:
        """Validates and stores the upload now, indexes it in the background."""
        staged = await service.stage_upload(file)
        job_id = await self.repository.insert(
            {
                "owner_user_id": user_id,
                "owner_session_id": session_id,
                "filename": staged.original_filename,
                "storage_key": staged.path.name,
                "status": "queued",
                "stage": "upload",
                "message": "Upload received. Waiting to start.",
                "progress_percent": percent_for("upload", 1, 1),
                "attempts": 1,
                "lease_expires_at": datetime.now(UTC) + timedelta(seconds=90),
            }
        )
        self._launch(job_id, service, staged, session_id, user_id)
        return self.view(await self._fetch(job_id))

    async def _fetch(self, job_id: str) -> dict[str, Any]:
        job = await self.repository.find_by_id(job_id)
        if job is None:  # pragma: no cover - inserted a moment ago
            raise NotFoundError("That upload is not available.")
        return job

    def _launch(
        self, job_id: str, service: Any, staged: Any, session_id: str | None, user_id: str | None
    ) -> None:
        reporter = JobProgress(self, job_id)
        self._reporters[job_id] = reporter
        task = asyncio.create_task(
            self._run(job_id, service, staged, session_id, user_id, reporter)
        )
        self._tasks[job_id] = task

        def forget_completed(_task: asyncio.Task[None]) -> None:
            self._forget(job_id)

        task.add_done_callback(forget_completed)

    def _forget(self, job_id: str) -> None:
        self._tasks.pop(job_id, None)
        self._reporters.pop(job_id, None)

    async def _run(
        self,
        job_id: str,
        service: Any,
        staged: Any,
        session_id: str | None,
        user_id: str | None,
        reporter: JobProgress,
    ) -> None:
        heartbeat = asyncio.create_task(self._heartbeat(job_id))
        try:
            async with self._slot():
                if reporter.cancelled:
                    raise UploadCancelled()
                await self.repository.update_by_id(
                    job_id, {"status": "running", "message": "Starting"}
                )
                with progress_scope(reporter):
                    response = await service.index_staged(
                        staged, session_id=session_id, user_id=user_id, keep_file_on_failure=True
                    )
        except UploadCancelled:
            await self._finish_cancelled(job_id, staged.path)
        except AppError as exc:
            await self._finish_failed(job_id, exc.code, exc.message)
        except Exception as exc:  # noqa: BLE001 - a job must always end in a terminal state
            log.error("upload_job_crashed", job_id=job_id, error_type=type(exc).__name__)
            await self._finish_failed(
                job_id, "indexing_failed", "Indexing failed unexpectedly. You can retry."
            )
        else:
            await self.repository.update_by_id(
                job_id,
                {
                    "status": "completed",
                    "stage": "done",
                    "message": "Ready",
                    "progress_percent": 100,
                    "document_id": response.document_id,
                    "result": response.model_dump(mode="json"),
                    "error": None,
                    "finished_at": datetime.now(UTC),
                },
            )
        finally:
            heartbeat.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat

    async def _heartbeat(self, job_id: str) -> None:
        while True:
            await asyncio.sleep(15)
            try:
                await self.repository.update_by_id(
                    job_id, {"lease_expires_at": datetime.now(UTC) + timedelta(seconds=90)}
                )
            except Exception as exc:  # noqa: BLE001 - retain the task for retry on the next tick
                log.warning(
                    "upload_job_heartbeat_failed", job_id=job_id, error_type=type(exc).__name__
                )

    async def erase_owned_jobs(self, user_id: str) -> int:
        """Caller holds owner_upload_lock, so no new local submission can race deletion."""
        jobs = [job async for job in self.repository.collection.find({"owner_user_id": user_id})]
        waiting = []
        for job in jobs:
            job_id = str(job["_id"])
            reporter = self._reporters.get(job_id)
            if reporter is not None:
                reporter.request_cancel()
            task = self._tasks.get(job_id)
            if task is not None:
                waiting.append(asyncio.shield(task))
            elif job.get("status") in {"queued", "running"}:
                raise ServiceUnavailableError(
                    "An upload is still stopping. Retry data deletion shortly."
                )
        if waiting:
            try:
                await asyncio.wait_for(asyncio.gather(*waiting), timeout=45)
            except TimeoutError as exc:
                raise ServiceUnavailableError(
                    "Uploads are stopping. Retry data deletion shortly."
                ) from exc
        root = self._upload_dir().resolve()
        for job in jobs:
            # Completed upload files are removed by DocumentLifecycle below.
            current = await self._fetch(str(job["_id"]))
            if current.get("status") != "completed" and job.get("storage_key"):
                path = (root / str(job["storage_key"])).resolve()
                if path.is_relative_to(root) and path != root:
                    path.unlink(missing_ok=True)
            await self.repository.delete_by_id(str(job["_id"]))
        return len(jobs)

    async def _finish_failed(self, job_id: str, code: str, message: str) -> None:
        await self.repository.update_by_id(
            job_id,
            {
                "status": "failed",
                "message": "Failed",
                "error": {"code": code, "message": message},
                "finished_at": datetime.now(UTC),
            },
        )

    async def _finish_cancelled(self, job_id: str, path: Path) -> None:
        with suppress(OSError):
            path.unlink(missing_ok=True)
        await self.repository.update_by_id(
            job_id,
            {
                "status": "cancelled",
                "message": "Cancelled",
                "finished_at": datetime.now(UTC),
            },
        )

    async def get(
        self, job_id: str, *, user_id: str | None, session_id: str | None
    ) -> UploadJobResponse:
        return self.view(await self._owned(job_id, user_id, session_id))

    async def cancel(
        self, job_id: str, *, user_id: str | None, session_id: str | None
    ) -> UploadJobResponse:
        job = await self._owned(job_id, user_id, session_id)
        if job.get("status") in TERMINAL:
            return self.view(job)  # idempotent
        reporter = self._reporters.get(job_id)
        if reporter is not None:
            reporter.request_cancel()
            await self.repository.update_by_id(job_id, {"message": "Cancelling"})
        else:
            # Not running in this process (e.g. orphaned by a restart): there is
            # nothing to unwind, so settle it directly.
            await self._finish_cancelled(job_id, self._upload_dir() / str(job.get("storage_key")))
        return self.view(await self._fetch(job_id))

    async def retry(
        self, service: Any, job_id: str, *, user_id: str | None, session_id: str | None
    ) -> UploadJobResponse:
        async with owner_upload_lock(user_id):
            return await self._retry(service, job_id, user_id=user_id, session_id=session_id)

    async def _retry(
        self, service: Any, job_id: str, *, user_id: str | None, session_id: str | None
    ) -> UploadJobResponse:
        job = await self._owned(job_id, user_id, session_id)
        view = self.view(job)
        if not view.can_retry:
            raise BadRequestError(
                "This upload cannot be retried. Please upload the file again.",
                {"status": job.get("status"), "attempts": job.get("attempts", 1)},
            )
        from app.services.document_service import StagedUpload

        staged = StagedUpload(
            self._upload_dir() / str(job["storage_key"]), str(job.get("filename", "document"))
        )
        await self.repository.update_by_id(
            job_id,
            {
                "status": "queued",
                "stage": "upload",
                "message": "Retrying. Waiting to start.",
                "progress_percent": percent_for("upload", 1, 1),
                "attempts": int(job.get("attempts", 1)) + 1,
                "error": None,
                "finished_at": None,
                "lease_expires_at": datetime.now(UTC) + timedelta(seconds=90),
            },
        )
        self._launch(job_id, service, staged, job.get("owner_session_id"), job.get("owner_user_id"))
        return self.view(await self._fetch(job_id))

    # ------------------------------------------------------------ lifecycle

    async def recover_interrupted(self) -> int:
        """Called at startup: a job still queued/running belongs to a process
        that no longer exists. Mark it failed (retryable), never leave it hanging."""
        result = await self.repository.collection.update_many(
            {
                "status": {"$in": ["queued", "running"]},
                "$or": [
                    {"lease_expires_at": {"$lte": datetime.now(UTC)}},
                    {"lease_expires_at": {"$exists": False}},
                ],
            },
            {
                "$set": {
                    "status": "failed",
                    "message": "Interrupted",
                    "error": {
                        "code": "interrupted",
                        "message": "The server restarted while this document was being processed. "
                        "You can retry.",
                    },
                    "finished_at": datetime.now(UTC),
                    "updated_at": datetime.now(UTC),
                }
            },
        )
        return int(result.modified_count)

    async def close(self) -> None:
        for task in list(self._tasks.values()):
            task.cancel()
        for task in list(self._tasks.values()):
            with suppress(asyncio.CancelledError, Exception):
                await task


upload_jobs = UploadJobService()


async def sweep_stale_jobs(now: datetime | None = None) -> int:
    """Removes finished jobs past retention: failed/cancelled jobs lose their
    staged file too (it was never indexed), completed jobs keep the file (it is
    the document's own file, owned by the document's lifecycle)."""
    await upload_jobs.recover_interrupted()
    moment = now or datetime.now(UTC)
    cutoff = moment - timedelta(hours=settings.upload_job_retention_hours)
    removed = 0
    cursor = upload_jobs.repository.collection.find(
        {"status": {"$in": ["failed", "cancelled", "completed"]}, "finished_at": {"$lte": cutoff}}
    ).limit(200)
    async for job in cursor:
        if job.get("status") in {"failed", "cancelled"} and job.get("storage_key"):
            from app.services.document_lifecycle import _STORAGE_KEY

            name = Path(str(job["storage_key"])).name
            if _STORAGE_KEY.match(name):
                with suppress(OSError):
                    (Path(settings.upload_storage_dir) / name).unlink(missing_ok=True)
        await upload_jobs.repository.delete_by_id(str(job["_id"]))
        removed += 1
    return removed
