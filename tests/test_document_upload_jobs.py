"""Asynchronous uploads: honest progress, cancellation, retry, recovery."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.rag.progress import report_progress, report_progress_from_thread
from app.schemas.document import UploadResponse
from app.services import document_jobs
from app.services.document_jobs import UploadJobService, percent_for, sweep_stale_jobs
from app.services.document_service import StagedUpload


class _FakeRepo:
    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.collection = self

    async def insert(self, document: dict[str, Any]) -> str:
        document.setdefault("_id", str(uuid.uuid4()))
        document.setdefault("created_at", datetime.now(UTC))
        document.setdefault("updated_at", datetime.now(UTC))
        self.rows[document["_id"]] = dict(document)
        return document["_id"]

    async def find_by_id(self, job_id: str) -> dict[str, Any] | None:
        row = self.rows.get(job_id)
        return dict(row) if row else None

    async def update_by_id(self, job_id: str, updates: dict[str, Any]) -> bool:
        if job_id in self.rows:
            self.rows[job_id].update(updates)
            return True
        return False

    async def delete_by_id(self, job_id: str) -> bool:
        return self.rows.pop(job_id, None) is not None

    async def update_many(self, query: dict[str, Any], update: dict[str, Any]) -> Any:
        wanted = set(query["status"]["$in"])
        count = 0
        for row in self.rows.values():
            if row.get("status") in wanted:
                lease = row.get("lease_expires_at")
                if "$or" in query and lease and lease > datetime.now(UTC):
                    continue
                row.update(update["$set"])
                count += 1
        return SimpleNamespace(modified_count=count)

    def find(self, query: dict[str, Any]) -> "_FakeRepo._Cursor":
        if "owner_user_id" in query:
            return self._Cursor(
                [
                    dict(row)
                    for row in self.rows.values()
                    if row.get("owner_user_id") == query["owner_user_id"]
                ]
            )
        statuses = set(query["status"]["$in"])
        cutoff = query["finished_at"]["$lte"]
        due = [
            dict(r)
            for r in self.rows.values()
            if r.get("status") in statuses and r.get("finished_at") and r["finished_at"] <= cutoff
        ]
        return self._Cursor(due)

    class _Cursor:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def limit(self, _n: int) -> "_FakeRepo._Cursor":
            return self

        def __aiter__(self):
            async def gen():
                for row in self.rows:
                    yield row

            return gen()


class _FakeService:
    """Stands in for `DocumentService`: `stage_upload` writes a file,
    `index_staged` reports progress and can be gated or made to fail."""

    def __init__(self, directory: Path, pages: int = 4) -> None:
        self.directory = directory
        self.pages = pages
        self.fail: Exception | None = None
        self.gate: asyncio.Event | None = None
        self.reached_page: dict[str, int] = {}
        self.started: list[str] = []
        self.thread_progress = False

    async def stage_upload(self, file: Any) -> StagedUpload:
        path = self.directory / f"{uuid.uuid4()}.pdf"
        path.write_bytes(b"%PDF-1.4 staged")
        return StagedUpload(path, "scan.pdf")

    async def index_staged(
        self,
        staged: StagedUpload,
        session_id: str | None = None,
        user_id: str | None = None,
        *,
        keep_file_on_failure: bool = False,
    ) -> UploadResponse:
        self.started.append(staged.path.name)
        for page in range(1, self.pages + 1):
            await report_progress("ocr", page, self.pages, f"Reading page {page} of {self.pages}")
            self.reached_page[staged.path.name] = page
            if self.gate is not None and page == 3:
                await self.gate.wait()
            await asyncio.sleep(0)
        if self.thread_progress:
            await asyncio.to_thread(report_progress_from_thread, "ocr", 2, 4, "from a thread")
            await asyncio.sleep(0.05)
        if self.fail is not None:
            raise self.fail
        return UploadResponse(
            document_id="doc-new",
            filename=staged.original_filename,
            status="indexed",
            chunks_indexed=7,
            detected_language="english",
        )


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    repo = _FakeRepo()
    jobs = UploadJobService()
    jobs.repository = repo  # type: ignore[assignment]
    monkeypatch.setattr(settings, "upload_storage_dir", tmp_path)
    monkeypatch.setattr(settings, "document_index_concurrency", 2)
    monkeypatch.setattr(document_jobs, "_PERSIST_INTERVAL_SECONDS", 0.0)
    monkeypatch.setattr(document_jobs, "upload_jobs", jobs)
    return SimpleNamespace(jobs=jobs, repo=repo, service=_FakeService(tmp_path), dir=tmp_path)


def _submit(env: Any, user: str | None = "u1", session: str | None = "s1"):
    return env.jobs.submit(env.service, object(), session_id=session, user_id=user)


async def _settle(env: Any, job_id: str, *, user: str | None = "u1", session: str | None = "s1"):
    for _ in range(400):
        view = await env.jobs.get(job_id, user_id=user, session_id=session)
        if view.status in {"completed", "failed", "cancelled"}:
            return view
        await asyncio.sleep(0.01)
    raise AssertionError("job never finished")


# ---------------------------------------------------------------- progress


def test_percent_never_goes_backwards_across_stages() -> None:
    marks = [
        percent_for("upload", 1, 1),
        percent_for("extraction", 3, 3),
        percent_for("ocr", 0, 40),
        percent_for("ocr", 12, 40),
        percent_for("ocr", 40, 40),
        percent_for("chunking", None, None),
        percent_for("embedding", 60, 120),
        percent_for("indexing", 0, 10),
        percent_for("done", None, None),
    ]
    assert marks == sorted(marks) and marks[-1] == 100
    assert percent_for("ocr", 12, 40) < 100


@pytest.mark.asyncio
async def test_recovery_leaves_a_live_upload_alone(env) -> None:
    job = await _submit(env)
    await env.jobs.recover_interrupted()
    assert env.repo.rows[job.job_id]["status"] != "failed"
    await _settle(env, job.job_id)


@pytest.mark.asyncio
async def test_erasure_waits_for_running_upload_and_preserves_other_owners(env) -> None:
    own = await _submit(env)
    other = await _submit(env, user="u2", session="s2")
    removed = await env.jobs.erase_owned_jobs("u1")
    assert removed == 1
    assert own.job_id not in env.repo.rows
    assert other.job_id in env.repo.rows
    await _settle(env, other.job_id, user="u2", session="s2")


@pytest.mark.asyncio
async def test_erasure_removes_failed_staged_file(env) -> None:
    env.service.fail = BadRequestError("Cannot index")
    job = await _submit(env)
    await _settle(env, job.job_id)
    file = env.dir / env.repo.rows[job.job_id]["storage_key"]
    assert file.exists()
    await env.jobs.erase_owned_jobs("u1")
    assert not file.exists()


def test_progress_is_visible_while_running_and_completion_comes_last(env) -> None:
    async def scenario() -> None:
        env.service.gate = asyncio.Event()
        accepted = await _submit(env)
        assert accepted.status in {"queued", "running"} and accepted.can_cancel

        for _ in range(200):
            view = await env.jobs.get(accepted.job_id, user_id="u1", session_id="s1")
            if view.processed_pages == 3:
                break
            await asyncio.sleep(0.01)
        # Mid-flight: reading page 3 of 4, and explicitly NOT complete yet.
        assert view.status == "running" and view.stage == "ocr"
        assert (view.processed_pages, view.total_pages) == (3, 4)
        assert view.message == "Reading page 3 of 4"
        assert view.result is None and view.document_id is None
        assert 25 <= view.progress_percent < 100

        env.service.gate.set()
        done = await _settle(env, accepted.job_id)
        assert done.status == "completed" and done.stage == "done" and done.progress_percent == 100
        assert done.document_id == "doc-new" and done.result and done.result.chunks_indexed == 7
        assert done.can_cancel is False

    asyncio.run(scenario())


def test_worker_threads_can_report_progress_without_blocking_the_loop(env) -> None:
    async def scenario() -> None:
        env.service.thread_progress = True
        accepted = await _submit(env)
        done = await _settle(env, accepted.job_id)
        assert done.status == "completed"

    asyncio.run(scenario())


# ---------------------------------------------------------------- failures


def test_a_failed_job_keeps_its_file_and_can_be_retried(env) -> None:
    async def scenario() -> None:
        env.service.fail = BadRequestError("Document failed indexing quality checks.")
        accepted = await _submit(env)
        failed = await _settle(env, accepted.job_id)
        assert failed.status == "failed" and failed.can_retry
        assert failed.error and failed.error.message == "Document failed indexing quality checks."
        assert any(env.dir.iterdir())  # staged file kept for the retry

        env.service.fail = None
        retried = await env.jobs.retry(env.service, accepted.job_id, user_id="u1", session_id="s1")
        assert retried.attempts == 2 and retried.error is None
        done = await _settle(env, accepted.job_id)
        assert done.status == "completed" and done.attempts == 2

    asyncio.run(scenario())


def test_retries_are_bounded_and_only_failed_jobs_can_be_retried(
    env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "upload_job_max_attempts", 2)

    async def scenario() -> None:
        env.service.fail = BadRequestError("nope")
        accepted = await _submit(env)
        await _settle(env, accepted.job_id)
        await env.jobs.retry(env.service, accepted.job_id, user_id="u1", session_id="s1")
        second = await _settle(env, accepted.job_id)
        assert second.status == "failed" and second.can_retry is False
        with pytest.raises(BadRequestError):
            await env.jobs.retry(env.service, accepted.job_id, user_id="u1", session_id="s1")

        env.service.fail = None
        env.service.pages = 1
        ok_job = await _submit(env)
        await _settle(env, ok_job.job_id)
        with pytest.raises(BadRequestError):
            await env.jobs.retry(env.service, ok_job.job_id, user_id="u1", session_id="s1")

    asyncio.run(scenario())


def test_an_unexpected_crash_ends_failed_without_leaking_internals(env) -> None:
    async def scenario() -> None:
        env.service.fail = RuntimeError("mongodb://user:SECRET@host exploded")
        accepted = await _submit(env)
        failed = await _settle(env, accepted.job_id)
        assert failed.status == "failed"
        assert "SECRET" not in failed.model_dump_json()
        assert failed.error and failed.error.code == "indexing_failed"

    asyncio.run(scenario())


# ------------------------------------------------------------ cancellation


def test_cancelling_a_running_job_stops_it_and_removes_the_file(env) -> None:
    async def scenario() -> None:
        env.service.gate = asyncio.Event()
        accepted = await _submit(env)
        for _ in range(200):
            if env.service.reached_page:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        cancelling = await env.jobs.cancel(accepted.job_id, user_id="u1", session_id="s1")
        assert cancelling.status == "running"  # not claimed done until it really stops
        env.service.gate.set()
        final = await _settle(env, accepted.job_id)
        assert final.status == "cancelled" and final.result is None
        assert not any(env.dir.iterdir())
        again = await env.jobs.cancel(accepted.job_id, user_id="u1", session_id="s1")
        assert again.status == "cancelled"  # idempotent

    asyncio.run(scenario())


def test_a_queued_job_cancelled_before_it_starts_never_runs(
    env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "document_index_concurrency", 1)

    async def scenario() -> None:
        env.service.gate = asyncio.Event()
        first = await _submit(env)
        second = await _submit(env)
        await asyncio.sleep(0.1)
        assert (await env.jobs.get(second.job_id, user_id="u1", session_id="s1")).status == "queued"
        await env.jobs.cancel(second.job_id, user_id="u1", session_id="s1")
        env.service.gate.set()
        assert (await _settle(env, first.job_id)).status == "completed"
        assert (await _settle(env, second.job_id)).status == "cancelled"
        assert len(env.service.started) == 1

    asyncio.run(scenario())


# ----------------------------------------------------------------- access


def test_jobs_are_visible_only_to_their_owner(env) -> None:
    async def scenario() -> None:
        env.service.pages = 1
        owned = await _submit(env, user="u1", session="s1")
        await _settle(env, owned.job_id)
        for caller in (
            {"user_id": "u2", "session_id": "s1"},
            {"user_id": None, "session_id": "s9"},
        ):
            with pytest.raises(NotFoundError):
                await env.jobs.get(owned.job_id, **caller)
            with pytest.raises(NotFoundError):
                await env.jobs.cancel(owned.job_id, **caller)
            with pytest.raises(NotFoundError):
                await env.jobs.retry(env.service, owned.job_id, **caller)

        anonymous = await _submit(env, user=None, session="s5")
        await _settle(env, anonymous.job_id, user=None, session="s5")
        assert (
            await env.jobs.get(anonymous.job_id, user_id=None, session_id="s5")
        ).status == "completed"
        with pytest.raises(NotFoundError):
            await env.jobs.get(anonymous.job_id, user_id=None, session_id="s6")
        with pytest.raises(NotFoundError):
            await env.jobs.get("no-such-job", user_id="u1", session_id="s1")

    asyncio.run(scenario())


# ---------------------------------------------------- recovery and sweeping


def test_jobs_left_running_by_a_dead_process_are_failed_and_retryable(env) -> None:
    async def scenario() -> None:
        key = f"{uuid.uuid4()}.pdf"
        (env.dir / key).write_bytes(b"x")
        for status in ("queued", "running", "completed"):
            await env.repo.insert(
                {
                    "_id": status,
                    "owner_user_id": "u1",
                    "filename": "a.pdf",
                    "storage_key": key,
                    "status": status,
                    "attempts": 1,
                }
            )
        assert await env.jobs.recover_interrupted() == 2
        interrupted = await env.jobs.get("running", user_id="u1", session_id=None)
        assert interrupted.status == "failed" and interrupted.error.code == "interrupted"  # type: ignore[union-attr]
        assert interrupted.can_retry
        assert (
            await env.jobs.get("completed", user_id="u1", session_id=None)
        ).status == "completed"

    asyncio.run(scenario())


def test_the_sweeper_removes_old_failed_files_but_never_a_completed_documents_file(env) -> None:
    async def scenario() -> None:
        old = datetime.now(UTC) - timedelta(hours=settings.upload_job_retention_hours + 1)
        failed_key, done_key, fresh_key = (f"{uuid.uuid4()}.pdf" for _ in range(3))
        for key in (failed_key, done_key, fresh_key):
            (env.dir / key).write_bytes(b"x")
        await env.repo.insert(
            {"_id": "f", "status": "failed", "storage_key": failed_key, "finished_at": old}
        )
        await env.repo.insert(
            {"_id": "d", "status": "completed", "storage_key": done_key, "finished_at": old}
        )
        await env.repo.insert(
            {
                "_id": "n",
                "status": "failed",
                "storage_key": fresh_key,
                "finished_at": datetime.now(UTC),
            }
        )

        removed = await sweep_stale_jobs()

        assert removed == 2
        assert set(env.repo.rows) == {"n"}
        assert not (env.dir / failed_key).exists()  # never indexed: staged file removed
        assert (env.dir / done_key).exists()  # it is the document's own file
        assert (env.dir / fresh_key).exists()  # still inside the retry window

    asyncio.run(scenario())


# --------------------------------------------------------------------- HTTP


def test_bad_uploads_are_rejected_immediately_without_creating_a_job() -> None:
    from app.main import create_app

    client = TestClient(create_app())
    response = client.post(
        "/upload/async",
        files={"file": ("virus.exe", b"MZ" + b"\x00" * 64, "application/x-msdownload")},
    )
    assert response.status_code == 400


def test_status_endpoint_hides_other_peoples_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.main import create_app

    async def missing(self, job_id, *, user_id, session_id):
        raise NotFoundError("That upload is not available.")

    monkeypatch.setattr(UploadJobService, "get", missing)
    response = TestClient(create_app()).get("/upload/jobs/not-mine")
    assert response.status_code == 404


def test_polling_a_job_does_not_use_up_the_general_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A UI polling progress once a second must not get its chat requests
    refused: status polling has its own budget, and is bounded by it."""
    from app.cache.redis_client import redis_client
    from app.core import middleware
    from app.main import create_app
    from app.observability.metrics import metrics

    async def missing(self, job_id, *, user_id, session_id):
        raise NotFoundError("That upload is not available.")

    # A 429 from the middleware happens before routing, so it records an
    # `http.GET.unmatched` timing key; leave the shared registry as found or
    # `test_request_metrics_cardinality` fails depending on test order.
    timing_keys = set(metrics.timings)
    monkeypatch.setattr(redis_client, "_client", None)  # per-process counters
    monkeypatch.setattr(middleware, "_local_counter", middleware._LocalWindowCounter())
    monkeypatch.setattr(settings, "rate_limit_per_minute", 5)
    monkeypatch.setattr(settings, "job_poll_rate_limit_per_minute", 40)
    monkeypatch.setattr(UploadJobService, "get", missing)
    client = TestClient(create_app())

    for _ in range(30):
        assert client.get("/upload/jobs/j1").status_code == 404
    assert client.get("/api").status_code == 200  # general budget untouched

    for _ in range(10):
        client.get("/upload/jobs/j1")
    try:
        assert client.get("/upload/jobs/j1").status_code == 429  # but polling is bounded too
    finally:
        for key in set(metrics.timings) - timing_keys:
            del metrics.timings[key]
