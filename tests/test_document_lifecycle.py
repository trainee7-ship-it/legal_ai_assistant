"""Document deletion and retention: complete, honest, retryable, and scoped."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from document_test_support import FakeRedis, happy_handler, long_rows, make_service
from fastapi.testclient import TestClient

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.exceptions import ForbiddenError, NotFoundError
from app.schemas.document import DocumentAnalysisRequest
from app.services.document_analysis_cache import DocumentAnalysisCache
from app.services.document_lifecycle import (
    DocumentCleanupError,
    DocumentLifecycle,
    DocumentRetentionScheduler,
    retention_expiry,
)
from app.services.document_service import DocumentService
from app.services.phase3 import AuditService


class _FakeDocs:
    """In-memory stand-in for `DocumentRepository`."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = {record["_id"]: dict(record) for record in records}
        self.collection = self

    async def find_by_id(self, document_id: str) -> dict[str, Any] | None:
        return self.records.get(document_id)

    async def update_by_id(self, document_id: str, updates: dict[str, Any]) -> bool:
        if document_id in self.records:
            self.records[document_id].update(updates)
            return True
        return False

    async def delete_by_id(self, document_id: str) -> bool:
        return self.records.pop(document_id, None) is not None

    def find(self, _query: dict[str, Any]) -> "_FakeDocs._Cursor":
        now = datetime.now(UTC)
        due = [
            r
            for r in self.records.values()
            if (r.get("expires_at") and r["expires_at"] <= now)
            or r.get("deletion_state") in {"pending", "partial"}
        ]
        return self._Cursor(due)

    class _Cursor:
        def __init__(self, rows: list[dict[str, Any]]) -> None:
            self.rows = rows

        def limit(self, count: int) -> "_FakeDocs._Cursor":
            self.rows = self.rows[:count]
            return self

        def __aiter__(self):
            async def gen():
                for row in self.rows:
                    yield row

            return gen()


class _Store:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.fail_on: set[str] = set()

    async def retire_document_chunks(self, document_id: str) -> int:
        self.calls.append("retire")
        if "retire" in self.fail_on:
            raise RuntimeError("retire failed")
        return 3

    async def delete_version_chunks(self, document_id: str) -> int:
        self.calls.append("chunks")
        if "chunks" in self.fail_on:
            raise RuntimeError("mongo down")
        return 3


def _storage_key() -> str:
    return f"{uuid.uuid4()}.pdf"


def _lifecycle(
    tmp_path: Path, records: list[dict[str, Any]]
) -> tuple[DocumentLifecycle, _FakeDocs, _Store]:
    docs = _FakeDocs(records)
    store = _Store()
    lifecycle = DocumentLifecycle(
        documents=docs,
        vector_store=store,
        versions=MagicMock(),
        transcripts=MagicMock(),
        cache=MagicMock(),
        upload_dir=tmp_path,
        memory=MagicMock(),
    )
    lifecycle.versions.collection.delete_many = AsyncMock(return_value=None)
    lifecycle.transcripts.delete_by_id = AsyncMock(return_value=True)
    lifecycle.cache.invalidate_document = AsyncMock(return_value=2)
    lifecycle.memory.load = AsyncMock(
        return_value={
            "uploaded_documents": [
                {"document_id": "doc-1", "filename": "a.pdf"},
                {"document_id": "doc-2", "filename": "b.pdf"},
            ],
            "last_uploaded_document_id": "doc-1",
        }
    )
    lifecycle.memory.update = AsyncMock(return_value={})
    return lifecycle, docs, store


def _record(storage_key: str, **extra: Any) -> dict[str, Any]:
    return {
        "_id": "doc-1",
        "filename": storage_key,
        "owner_user_id": "u1",
        "owner_session_id": "s1",
        **extra,
    }


@pytest.fixture(autouse=True)
def _audit(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_audit(self: AuditService, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(AuditService, "record", _no_audit)


# ------------------------------------------------------------------- purge


def test_purge_removes_everything_and_the_record_goes_last(tmp_path: Path) -> None:
    key = _storage_key()
    (tmp_path / key).write_bytes(b"%PDF-1.4 secret contract")
    lifecycle, docs, store = _lifecycle(tmp_path, [_record(key)])

    report = asyncio.run(lifecycle.purge("doc-1"))

    assert report.complete and report.chunks_deleted == 3
    assert store.calls == ["retire", "chunks"]  # withdrawn from retrieval BEFORE removal
    assert not (tmp_path / key).exists()
    assert "doc-1" not in docs.records
    lifecycle.versions.collection.delete_many.assert_awaited_once_with({"document_id": "doc-1"})
    lifecycle.transcripts.delete_by_id.assert_awaited_once_with("doc-1")
    lifecycle.cache.invalidate_document.assert_awaited_once_with("doc-1")
    # The conversation no longer points at the deleted document.
    update = lifecycle.memory.update.await_args.kwargs
    assert [d["document_id"] for d in update["uploaded_documents"]] == ["doc-2"]
    assert update["last_uploaded_document_id"] == "doc-2"


def test_a_failed_step_keeps_the_record_and_is_never_reported_as_deleted(
    tmp_path: Path,
) -> None:
    key = _storage_key()
    (tmp_path / key).write_bytes(b"x")
    lifecycle, docs, store = _lifecycle(tmp_path, [_record(key)])
    store.fail_on = {"chunks"}

    report = asyncio.run(lifecycle.purge("doc-1"))

    assert not report.complete and report.failed == ["chunks"]
    assert "doc-1" in docs.records
    assert docs.records["doc-1"]["deletion_state"] == "partial"
    assert docs.records["doc-1"]["deletion_failed_steps"] == ["chunks"]
    # The steps that could run did run: the file and caches are already gone.
    assert not (tmp_path / key).exists()
    lifecycle.cache.invalidate_document.assert_awaited_once()


def test_a_retry_after_a_partial_failure_completes_the_deletion(tmp_path: Path) -> None:
    key = _storage_key()
    lifecycle, docs, store = _lifecycle(tmp_path, [_record(key)])
    store.fail_on = {"chunks"}
    asyncio.run(lifecycle.purge("doc-1"))
    assert "doc-1" in docs.records

    store.fail_on = set()
    retry = asyncio.run(lifecycle.purge("doc-1"))

    assert retry.complete and "doc-1" not in docs.records


def test_purge_is_idempotent_when_everything_is_already_gone(tmp_path: Path) -> None:
    lifecycle, _docs, _store = _lifecycle(tmp_path, [])
    report = asyncio.run(lifecycle.purge("doc-gone"))
    assert report.complete  # nothing left to remove is success, not an error


def test_a_cache_failure_makes_the_deletion_incomplete(tmp_path: Path) -> None:
    lifecycle, docs, _store = _lifecycle(tmp_path, [_record(_storage_key())])
    lifecycle.cache.invalidate_document = AsyncMock(side_effect=ConnectionError("redis"))
    report = asyncio.run(lifecycle.purge("doc-1"))
    assert report.failed == ["cache"] and "doc-1" in docs.records


def test_only_server_generated_storage_keys_are_ever_unlinked(tmp_path: Path) -> None:
    decoy = tmp_path / "notes.txt"
    decoy.write_text("not ours")
    outside = tmp_path.parent / f"{uuid.uuid4()}.pdf"
    outside.write_bytes(b"outside the upload dir")
    for bad_name in ("notes.txt", f"../{outside.name}", "", None):
        lifecycle, docs, _ = _lifecycle(tmp_path, [_record("x")])
        docs.records["doc-1"]["filename"] = bad_name
        assert asyncio.run(lifecycle.purge("doc-1")).complete
    assert decoy.exists() and outside.exists()
    outside.unlink()


# ------------------------------------------------------- service-level delete


def _service(tmp_path: Path, record: dict[str, Any] | None, **fail: bool) -> DocumentService:
    service = DocumentService(llm=MagicMock())
    docs = _FakeDocs([record] if record else [])
    service.documents = docs
    service.pipeline = MagicMock()
    store = _Store()
    store.fail_on = {name for name, failing in fail.items() if failing}
    service.pipeline.vector_store = store
    lifecycle = service.lifecycle
    lifecycle.upload_dir = tmp_path
    lifecycle.versions = MagicMock()
    lifecycle.versions.collection.delete_many = AsyncMock()
    lifecycle.transcripts = MagicMock()
    lifecycle.transcripts.delete_by_id = AsyncMock()
    lifecycle.cache = MagicMock()
    lifecycle.cache.invalidate_document = AsyncMock(return_value=0)
    lifecycle.memory = MagicMock()
    lifecycle.memory.load = AsyncMock(return_value={})
    lifecycle.memory.update = AsyncMock()
    return service


def test_owner_deletes_successfully(tmp_path: Path) -> None:
    service = _service(tmp_path, _record(_storage_key()))
    deleted = asyncio.run(service.delete_owned("doc-1", "u1", "s1"))
    assert deleted == 3
    assert "doc-1" not in service.documents.records


def test_unauthorized_deletion_touches_nothing(tmp_path: Path) -> None:
    key = _storage_key()
    (tmp_path / key).write_bytes(b"private")
    service = _service(tmp_path, _record(key))
    with pytest.raises(ForbiddenError):
        asyncio.run(service.delete_owned("doc-1", "intruder", "other"))
    assert (tmp_path / key).exists()
    assert service.pipeline.vector_store.calls == []
    assert "deletion_state" not in service.documents.records["doc-1"]


def test_partial_cleanup_failure_raises_instead_of_reporting_success(tmp_path: Path) -> None:
    service = _service(tmp_path, _record(_storage_key()), chunks=True)
    with pytest.raises(DocumentCleanupError) as caught:
        asyncio.run(service.delete_owned("doc-1", "u1", "s1"))
    assert caught.value.status_code == 503
    assert caught.value.details == {"incomplete_steps": ["chunks"]}
    assert "doc-1" in service.documents.records  # still there to retry


def test_repeated_deletion_is_not_found_and_changes_nothing(tmp_path: Path) -> None:
    service = _service(tmp_path, _record(_storage_key()))
    asyncio.run(service.delete_owned("doc-1", "u1", "s1"))
    with pytest.raises(NotFoundError):
        asyncio.run(service.delete_owned("doc-1", "u1", "s1"))


def test_deleting_a_document_invalidates_its_cached_analysis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = FakeRedis()
    monkeypatch.setattr(redis_client, "_client", fake)
    monkeypatch.setattr(settings, "document_analysis_cache_enabled", True)
    monkeypatch.setattr(settings, "document_analysis_max_chars", 12_000)
    analyser, _llm = make_service(happy_handler, long_rows())
    asyncio.run(
        analyser.analyze(
            DocumentAnalysisRequest(document_id="doc-1", session_id="s1"),
            authenticated_user_id="u1",
        )
    )
    assert any(":doc-1:" in key for key in fake.kv)

    service = _service(tmp_path, _record(_storage_key()))
    service.lifecycle.cache = DocumentAnalysisCache()
    asyncio.run(service.delete_owned("doc-1", "u1", "s1"))

    assert not [key for key in fake.kv if ":doc-1:" in key]


def test_list_owned_hides_documents_being_deleted() -> None:
    service = DocumentService(llm=MagicMock())
    captured: dict[str, Any] = {}

    class _Cursor:
        def sort(self, *_a: object) -> "_Cursor":
            return self

        def __aiter__(self):
            async def gen():
                return
                yield

            return gen()

    class _Docs:
        collection = type(
            "C",
            (),
            {"find": lambda self, query, projection=None: (captured.update(query), _Cursor())[1]},
        )()

    service.documents = _Docs()
    asyncio.run(service.list_owned(user_id="u1"))
    assert captured["deletion_state"] == {"$exists": False}


# ------------------------------------------------------------ retention / sweep


def test_retention_policy_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 10, 9, 12, 0, tzinfo=UTC)
    monkeypatch.setattr(settings, "document_retention_enabled", True)
    monkeypatch.setattr(settings, "session_upload_retention_hours", 24)
    monkeypatch.setattr(settings, "user_upload_retention_days", 0)
    # anonymous/session upload: temporary
    assert retention_expiry(None, now) == now + timedelta(hours=24)
    # signed-in user's document: persistent, NOT subject to the 24h default
    assert retention_expiry("u1", now) is None
    monkeypatch.setattr(settings, "user_upload_retention_days", 30)
    assert retention_expiry("u1", now) == now + timedelta(days=30)
    monkeypatch.setattr(settings, "document_retention_enabled", False)
    assert retention_expiry(None, now) is None


def test_sweep_purges_only_expired_documents_and_retries_partial_ones(tmp_path: Path) -> None:
    past = datetime.now(UTC) - timedelta(hours=1)
    future = datetime.now(UTC) + timedelta(hours=5)
    lifecycle, docs, _store = _lifecycle(
        tmp_path,
        [
            {"_id": "expired", "filename": _storage_key(), "expires_at": past},
            {"_id": "fresh", "filename": _storage_key(), "expires_at": future},
            {"_id": "persistent", "filename": _storage_key(), "owner_user_id": "u1"},
            {"_id": "half-deleted", "filename": _storage_key(), "deletion_state": "partial"},
        ],
    )

    stats = asyncio.run(lifecycle.sweep())

    assert stats == {"expired": 1, "retried": 1, "failed": 0}
    assert set(docs.records) == {"fresh", "persistent"}


def test_sweep_reports_failures_and_keeps_the_document_for_the_next_pass(
    tmp_path: Path,
) -> None:
    past = datetime.now(UTC) - timedelta(minutes=1)
    lifecycle, docs, store = _lifecycle(
        tmp_path, [{"_id": "expired", "filename": _storage_key(), "expires_at": past}]
    )
    store.fail_on = {"chunks"}
    stats = asyncio.run(lifecycle.sweep())
    assert stats["failed"] == 1 and "expired" in docs.records
    store.fail_on = set()
    assert asyncio.run(lifecycle.sweep())["retried"] == 1
    assert "expired" not in docs.records


def test_scheduler_starts_and_stops_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lifecycle, _docs, _store = _lifecycle(tmp_path, [])
    scheduler = DocumentRetentionScheduler(lifecycle)

    async def run() -> None:
        scheduler.start()
        assert scheduler.task is not None and not scheduler.task.done()
        await asyncio.sleep(0.05)
        await scheduler.close()
        assert scheduler.task is None

    asyncio.run(run())


def test_session_upload_gets_an_expiry_but_a_signed_in_upload_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _File:
        def __init__(self) -> None:
            self.filename = "lease.pdf"
            self._sent = False

        async def read(self, _n: int) -> bytes:
            if self._sent:
                return b""
            self._sent = True
            return b"%PDF-1.4 fake"

    async def upload(user_id: str | None) -> dict[str, Any]:
        service = DocumentService(llm=MagicMock())
        service.pipeline.index_file = AsyncMock(
            return_value=("doc-new", "english", [MagicMock(metadata={})])
        )
        service.memory.update = AsyncMock(return_value={})
        service.memory.load = AsyncMock(return_value={})
        service.documents = MagicMock()
        service.documents.update_by_id = AsyncMock(return_value=True)
        service.scanner = MagicMock()
        service.scanner.scan = AsyncMock()
        await service.upload_and_index(_File(), session_id="s1", user_id=user_id)  # type: ignore[arg-type]
        calls = service.documents.update_by_id.await_args_list
        return calls[0].args[1] if calls else {}

    anonymous = asyncio.run(upload(None))
    assert anonymous["retention_policy"] == "session_upload"
    assert anonymous["expires_at"] > datetime.now(UTC) + timedelta(hours=23)
    assert asyncio.run(upload("u1")) == {}


# ---------------------------------------------------------------- HTTP surface


def test_delete_endpoint_reports_503_when_cleanup_is_incomplete(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import create_app

    monkeypatch.setattr(
        DocumentService,
        "delete_owned",
        AsyncMock(
            side_effect=DocumentCleanupError("not finished", {"incomplete_steps": ["cache"]})
        ),
    )
    response = TestClient(create_app()).delete("/documents/doc-1")
    assert response.status_code == 503
    assert "deleted" not in response.text.lower() or "not finished" in response.text.lower()


def test_delete_endpoint_reports_success_only_after_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.main import create_app

    monkeypatch.setattr(DocumentService, "delete_owned", AsyncMock(return_value=5))
    response = TestClient(create_app()).delete("/documents/doc-1")
    assert response.status_code == 200
    assert response.json() == {"status": "deleted", "document_id": "doc-1", "chunks_deleted": 5}
