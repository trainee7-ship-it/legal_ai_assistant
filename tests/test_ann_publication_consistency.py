"""ANN rebuild vs. concurrent incremental changes (publication races).

A background rebuild streams the corpus from Mongo with NO lock held, builds a
new index off to the side, then swaps it in. Incremental hooks
(`add_or_update_chunks`, `remove_chunk_ids`, `mark_document_status`) keep
mutating the OLD index meanwhile -- and they are the ONLY way a change reaches
the ANN index when nothing bumps `kb-generation` (private uploads do not). If
the swap simply replaces the old state with the freshly built one, every change
made after the build's scan passed that point is silently lost: new chunks
vanish, removed chunks reappear, superseded chunks turn active again.

Every test drives the real `_fetch_and_build` against a fake collection and
injects the concurrent change in the window between "scan finished" and
"swap". Deterministic: no sleeps decide the outcome.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import numpy as np
import pytest

from app.models.collections import EMBEDDINGS_METADATA
from app.rag import bm25_index as bm25_module
from app.rag import local_ann_index as ann_module
from app.rag.bm25_index import BM25Index
from app.rag.types import DocumentChunk

faiss = pytest.importorskip("faiss")

DIM = 8


def _vec(axis: int) -> list[float]:
    v = [0.0] * DIM
    v[axis] = 1.0
    return v


ACTIVE = {"document_status": "active", "owner_session_id": None}


class _FakeCollection:
    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs

    def find(self, *_a, **_k):
        snapshot = list(self.docs)

        async def gen():
            for doc in snapshot:
                await asyncio.sleep(0)
                yield doc

        return gen()


def _doc(chunk_id: str, axis: int, **meta) -> dict:
    return {"_id": chunk_id, "metadata": {**ACTIVE, **meta}, "embedding": _vec(axis)}


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setattr(
        bm25_module, "bm25_index", BM25Index(cache_path=tmp_path / "bm25.pkl")
    )  # unloaded: nothing for the ANN rebuild to wait on
    monkeypatch.setattr(ann_module.settings, "embedding_dimensions", DIM)
    monkeypatch.setattr(ann_module.settings, "local_ann_rebuild_quiet_seconds", 0.0)
    docs = [_doc("a", 0), _doc("b", 1), _doc("c", 2)]
    monkeypatch.setattr(
        ann_module, "mongodb", SimpleNamespace(db={EMBEDDINGS_METADATA: _FakeCollection(docs)})
    )
    index = ann_module.LocalAnnIndex(cache_dir=tmp_path / "ann")
    # Start from a loaded index built from the same three documents.
    built = asyncio.run(index._fetch_and_build())
    index._swap_in(built)
    index._kb_generation = b"1"
    monkeypatch.setattr(index, "_save_to_disk", lambda: None)
    return SimpleNamespace(index=index, docs=docs)


async def _rebuild_with_window(index, window) -> None:
    """Run the real background rebuild, running `window()` after the scan has
    finished and before the swap (the point at which changes used to be lost)."""
    real_fetch = index._fetch_and_build

    async def fetch_then_change():
        built = await real_fetch()
        await window()
        return built

    index._fetch_and_build = fetch_then_change  # type: ignore[method-assign]
    index._kick_off_background_rebuild(b"2")
    await asyncio.wait_for(index._background_rebuild_task, timeout=10.0)


def _chunk(chunk_id: str, axis: int) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        document_id="doc-new",
        text="new chunk text",
        embedding=_vec(axis),
        metadata={**ACTIVE},
    )


async def _top(index, axis: int, limit: int = 3) -> list[str]:
    results = await index.search(_vec(axis), limit, {"document_status": "active"})
    assert results is not None
    return [r.chunk_id for r in results]


async def test_chunk_added_during_a_build_survives_publication(env) -> None:
    index = env.index

    async def window() -> None:
        await index.add_or_update_chunks([_chunk("new-upload", 3)])

    await _rebuild_with_window(index, window)
    assert "new-upload" in await _top(index, 3)
    assert index.chunk_count == 4


async def test_chunk_removed_during_a_build_stays_removed(env) -> None:
    index = env.index

    async def window() -> None:
        assert await index.remove_chunk_ids({"b"}) == 1

    await _rebuild_with_window(index, window)
    assert "b" not in await _top(index, 1)


async def test_status_change_during_a_build_is_not_reverted(env) -> None:
    index = env.index

    async def window() -> None:
        await index.mark_document_status({"a"}, "superseded")

    await _rebuild_with_window(index, window)
    assert "a" not in await _top(index, 0)  # superseded content must not be retrievable


async def test_metadata_refresh_of_an_existing_chunk_during_a_build_survives(env) -> None:
    index = env.index

    async def window() -> None:
        refreshed = _chunk("c", 2)
        refreshed.metadata = {**ACTIVE, "owner_session_id": "session-X"}
        await index.add_or_update_chunks([refreshed])

    await _rebuild_with_window(index, window)
    results = await index.search(
        _vec(2), 3, {"document_status": "active", "owner_session_id": "session-X"}
    )
    assert results is not None and [r.chunk_id for r in results] == ["c"]


async def test_operations_replay_in_order(env) -> None:
    """add -> remove -> re-add of the same id nets out to present, exactly once."""
    index = env.index

    async def window() -> None:
        await index.add_or_update_chunks([_chunk("flip", 4)])
        await index.remove_chunk_ids({"flip"})
        await index.add_or_update_chunks(
            [_chunk("flip", 4)]
        )  # id already indexed -> metadata refresh only

    await _rebuild_with_window(index, window)
    ids = [cid for cid in index._chunk_ids]
    assert ids.count("flip") == 1


async def test_chunk_already_in_the_scan_is_not_duplicated_by_replay(env) -> None:
    index = env.index
    env.docs.append(_doc("late", 5))  # present in Mongo before the scan starts

    async def window() -> None:
        await index.add_or_update_chunks(
            [_chunk("late", 5)]
        )  # the incremental hook for the same write

    await _rebuild_with_window(index, window)
    assert index._chunk_ids.count("late") == 1
    assert index._index.ntotal == len(index._chunk_ids)


async def test_failed_build_leaves_the_valid_index_untouched_and_drops_its_journal(
    env, monkeypatch
) -> None:
    index = env.index
    before_ids = list(index._chunk_ids)
    before_total = index._index.ntotal

    async def explode(*_a, **_k):
        raise RuntimeError("mongo down mid-scan")

    class _Broken:
        def find(self, *_a, **_k):
            async def gen():
                yield _doc("a", 0)
                await explode()

            return gen()

    monkeypatch.setattr(ann_module, "mongodb", SimpleNamespace(db={EMBEDDINGS_METADATA: _Broken()}))
    index._kick_off_background_rebuild(b"2")
    await asyncio.wait_for(index._background_rebuild_task, timeout=10.0)

    assert index._chunk_ids == before_ids
    assert index._index.ntotal == before_total
    assert index._kb_generation == b"1"  # not advanced: the next request retries
    assert not index._journals  # no leaked journal after the failure
    # Incremental hooks keep working afterwards.
    await index.add_or_update_chunks([_chunk("after-failure", 6)])
    assert "after-failure" in await _top(index, 6)


async def test_journal_overflow_abandons_the_build_and_keeps_the_complete_old_index(
    env, monkeypatch
) -> None:
    index = env.index
    monkeypatch.setattr(ann_module, "_JOURNAL_MAX_VECTORS", 2)

    async def window() -> None:
        await index.add_or_update_chunks([_chunk(f"burst-{i}", 3) for i in range(5)])

    old_index_object = index._index
    await _rebuild_with_window(index, window)
    # The old index already holds every incremental change, so keeping it is
    # correct; the published label must not claim the abandoned build.
    assert index._index is old_index_object
    assert index._kb_generation == b"1"
    assert all(f"burst-{i}" in index._chunk_ids for i in range(5))


async def test_concurrent_builds_each_get_their_own_journal(env) -> None:
    index = env.index
    first = index._begin_journal()
    second = index._begin_journal()
    await index.add_or_update_chunks([_chunk("both", 3)])
    assert len(index._journals[first].ops) == 1 and len(index._journals[second].ops) == 1
    index._discard_journal(first)
    assert second in index._journals and first not in index._journals
    index._discard_journal(second)
    assert not index._journals


async def test_cold_start_build_also_captures_changes_made_during_its_scan(
    monkeypatch, tmp_path
) -> None:
    """First build in a process (no index yet): the early-return path in
    `add_or_update_chunks` used to rely on the scan to pick the chunk up, which
    is wrong for a chunk written after the scan passed that point."""
    monkeypatch.setattr(ann_module.settings, "embedding_dimensions", DIM)
    docs = [_doc("a", 0), _doc("b", 1)]
    monkeypatch.setattr(
        ann_module, "mongodb", SimpleNamespace(db={EMBEDDINGS_METADATA: _FakeCollection(docs)})
    )
    index = ann_module.LocalAnnIndex(cache_dir=tmp_path / "cold")
    monkeypatch.setattr(index, "_save_to_disk", lambda: None)

    real_fetch = index._fetch_and_build
    gate = asyncio.Event()

    async def slow_fetch():
        built = await real_fetch()
        gate.set()
        await asyncio.sleep(0.05)  # window: scan done, swap not yet done
        return built

    index._fetch_and_build = slow_fetch  # type: ignore[method-assign]

    async def late_upload() -> None:
        await gate.wait()
        await index.add_or_update_chunks([_chunk("late-upload", 3)])

    ensure = asyncio.ensure_future(index.ensure_current_generation())
    await asyncio.gather(ensure, late_upload())
    assert "late-upload" in index._chunk_ids
    assert np.isclose(index._index.ntotal, len(index._chunk_ids))
