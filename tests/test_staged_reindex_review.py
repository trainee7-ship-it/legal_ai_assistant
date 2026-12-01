"""Part 29 (2026-09-29): `IndexingPipeline.index_file(..., activate=False)`
and its two companion methods, `activate_staged_version`/
`discard_staged_version` -- producing a genuinely re-chunked CANDIDATE of an
already-approved source through the real pipeline, without it ever being
retrievable and without touching the currently-serving version, until a
human explicitly resolves it.

Fakes mirror `tests/test_reindex_failure_safety.py`'s own convention (real
loader/chunker, faked Mongo-backed collaborators, no live MongoDB) but are
kept local and minimal since only the staged-review path is under test here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from app.core.exceptions import BadRequestError
from app.rag.chunker import SectionAwareChunker
from app.rag.loader import DocumentLoader
from app.rag.pipeline import IndexingPipeline
from app.rag.quality import DocumentQualityChecker
from app.rag.types import DocumentChunk


class _FakeVectorStore:
    def __init__(self) -> None:
        self.upserted: list[DocumentChunk] = []
        self.activate_calls: list[tuple[str, str | None]] = []
        self.deleted_document_ids: list[str] = []

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        self.upserted.extend(chunks)

    async def count_by_document_id(self, document_id: str) -> int:
        return sum(1 for chunk in self.upserted if chunk.document_id == document_id)

    async def activate_version(self, new_document_id: str, old_document_id: str | None) -> None:
        self.activate_calls.append((new_document_id, old_document_id))
        for chunk in self.upserted:
            if chunk.document_id == new_document_id:
                chunk.metadata["document_status"] = "active"
            elif old_document_id and chunk.document_id == old_document_id:
                chunk.metadata["document_status"] = "superseded"

    async def delete_version_chunks(self, document_id: str) -> int:
        self.deleted_document_ids.append(document_id)
        before = len(self.upserted)
        self.upserted = [c for c in self.upserted if c.document_id != document_id]
        return before - len(self.upserted)


class _FakeCollectionHandle:
    """Enough of a Motor collection for the queries this test's code paths
    actually issue: exact `_id` lookup (used by the base repository's own
    `find_by_id`) and the `{"document_id":..., "document_status":...}` shape
    `activate_staged_version`/`discard_staged_version` use to locate a
    staged row without already knowing its own `_id`."""

    def __init__(self, store: dict[str, dict[str, Any]]) -> None:
        self._store = store

    async def find_one(self, query: dict[str, Any]) -> dict[str, Any] | None:
        if "_id" in query:
            return self._store.get(query["_id"])
        for doc in self._store.values():
            if all(doc.get(k) == v for k, v in query.items()):
                return doc
        return None

    async def delete_one(self, query: dict[str, Any]) -> None:
        self._store.pop(query.get("_id"), None)

    def find(self, _query: dict[str, Any], _projection: dict[str, Any] | None = None) -> Any:
        async def _gen():
            return
            yield  # pragma: no cover - makes this an async generator

        return _gen()


class _FakeVersionRepository:
    def __init__(self, existing: dict[str, Any] | None = None) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        self.collection = _FakeCollectionHandle(self.docs)
        self._existing_latest = existing

    async def latest_for_source(
        self, _source_document: str, **_scope: Any
    ) -> dict[str, Any] | None:
        return self._existing_latest

    async def claim_staging(self, document: dict[str, Any]) -> str | None:
        version_id = str(uuid4())
        self.docs[version_id] = {**document, "_id": version_id}
        return version_id

    async def activate(self, version_id: str, updates: dict[str, Any]) -> bool:
        if version_id in self.docs:
            self.docs[version_id].update(updates)
        return True

    async def update_by_id(self, version_id: str, updates: dict[str, Any]) -> bool:
        if version_id in self.docs:
            self.docs[version_id].update(updates)
        return True

    async def delete_by_id(self, version_id: str) -> bool:
        self.docs.pop(version_id, None)
        return True


class _FakeDocumentRepository:
    def __init__(self) -> None:
        self.docs: dict[str, dict[str, Any]] = {}
        self.collection = _FakeCollectionHandle(self.docs)

    async def insert(self, document: dict[str, Any]) -> str:
        self.docs[document["_id"]] = document
        return str(document["_id"])

    async def update_by_id(self, document_id: str, updates: dict[str, Any]) -> bool:
        if document_id in self.docs:
            self.docs[document_id].update(updates)
        return True


class _FakeEmbeddings:
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2, 0.3] for _ in texts]


_ACT_TEXT_V1 = "12. Grievance redressal.—Every complaint shall be filed within thirty days.\n"
_ACT_TEXT_V2 = (
    "12. Grievance redressal.—Every complaint shall be filed within thirty days.\n\n"
    "13.  Appeal.\nAn appeal lies to the Tribunal within sixty days of the order.\n"
)


def _build_pipeline(
    vector_store: _FakeVectorStore, versions: _FakeVersionRepository
) -> IndexingPipeline:
    pipeline = IndexingPipeline(
        loader=DocumentLoader(),
        chunker=SectionAwareChunker(),
        embeddings=_FakeEmbeddings(),
        vector_store=vector_store,
    )
    pipeline.documents = _FakeDocumentRepository()  # type: ignore[assignment]
    pipeline.versions = versions  # type: ignore[assignment]
    pipeline.quality_checker = DocumentQualityChecker()
    return pipeline


def _write(tmp_path: Path, text: str, name: str = "sample_act.txt") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.asyncio
async def test_staged_candidate_never_touches_the_previous_active_version(tmp_path: Path) -> None:
    previous = {
        "_id": "v1",
        "document_id": "old-doc",
        "source_document": "sample_act.txt",
        "version_number": 1,
        "document_status": "active",
    }
    vector_store = _FakeVectorStore()
    vector_store.upserted.append(
        DocumentChunk(
            chunk_id="old-chunk",
            document_id="old-doc",
            text=_ACT_TEXT_V1,
            metadata={"document_status": "active", "review_status": "approved"},
        )
    )
    pipeline = _build_pipeline(vector_store, _FakeVersionRepository(existing=previous))

    document_id, _language, chunks = await pipeline.index_file(
        _write(tmp_path, _ACT_TEXT_V2),
        activate=False,
    )

    assert len(chunks) >= 1
    # The candidate's own chunks are staged, never active.
    candidate_chunks = [c for c in vector_store.upserted if c.document_id == document_id]
    assert candidate_chunks and all(
        c.metadata.get("document_status") != "active" for c in candidate_chunks
    )
    # `activate_version` was never called for this candidate.
    assert vector_store.activate_calls == []
    # The previous version's own chunk is completely untouched.
    old_chunk = next(c for c in vector_store.upserted if c.document_id == "old-doc")
    assert old_chunk.metadata["document_status"] == "active"
    assert old_chunk.metadata["review_status"] == "approved"
    assert "old-doc" not in vector_store.deleted_document_ids


@pytest.mark.asyncio
async def test_activate_staged_version_promotes_and_supersedes(tmp_path: Path) -> None:
    previous = {
        "_id": "v1",
        "document_id": "old-doc",
        "source_document": "sample_act.txt",
        "version_number": 1,
        "document_status": "active",
    }
    vector_store = _FakeVectorStore()
    vector_store.upserted.append(
        DocumentChunk(chunk_id="old-chunk", document_id="old-doc", text=_ACT_TEXT_V1, metadata={})
    )
    versions = _FakeVersionRepository(existing=previous)
    pipeline = _build_pipeline(vector_store, versions)

    document_id, _language, _chunks = await pipeline.index_file(
        _write(tmp_path, _ACT_TEXT_V2),
        activate=False,
    )
    # A human, later, reviews and approves it.
    result = await pipeline.activate_staged_version(document_id)

    assert result["superseded_document_id"] == "old-doc"
    assert (document_id, "old-doc") in vector_store.activate_calls
    assert (
        "old-doc" in vector_store.deleted_document_ids
    )  # physically cleaned up, matches index_file's own behavior
    activated_version = next(v for v in versions.docs.values() if v["document_id"] == document_id)
    assert activated_version["document_status"] == "active"


@pytest.mark.asyncio
async def test_activate_staged_version_refuses_when_nothing_is_staged() -> None:
    pipeline = _build_pipeline(_FakeVectorStore(), _FakeVersionRepository())
    with pytest.raises(BadRequestError):
        await pipeline.activate_staged_version("not-a-real-document-id")


@pytest.mark.asyncio
async def test_discard_staged_version_deletes_candidate_and_leaves_previous_alone(
    tmp_path: Path,
) -> None:
    previous = {
        "_id": "v1",
        "document_id": "old-doc",
        "source_document": "sample_act.txt",
        "version_number": 1,
        "document_status": "active",
    }
    vector_store = _FakeVectorStore()
    vector_store.upserted.append(
        DocumentChunk(
            chunk_id="old-chunk",
            document_id="old-doc",
            text=_ACT_TEXT_V1,
            metadata={"document_status": "active"},
        )
    )
    versions = _FakeVersionRepository(existing=previous)
    pipeline = _build_pipeline(vector_store, versions)

    document_id, _language, _chunks = await pipeline.index_file(
        _write(tmp_path, _ACT_TEXT_V2),
        activate=False,
    )
    result = await pipeline.discard_staged_version(document_id)

    assert result["deleted_chunks"] >= 1
    assert all(c.document_id != document_id for c in vector_store.upserted)
    assert document_id not in versions.docs
    assert document_id not in pipeline.documents.docs  # type: ignore[attr-defined]
    # The previous version's own chunk is untouched.
    old_chunk = next(c for c in vector_store.upserted if c.document_id == "old-doc")
    assert old_chunk.metadata["document_status"] == "active"


@pytest.mark.asyncio
async def test_discard_staged_version_refuses_when_nothing_is_staged() -> None:
    pipeline = _build_pipeline(_FakeVectorStore(), _FakeVersionRepository())
    with pytest.raises(BadRequestError):
        await pipeline.discard_staged_version("not-a-real-document-id")
