"""Per-leg retrieval timing fields in `stage_timings_ms` (latency work 2026-10-13).

Earlier `vector_search_ms` was read as "the vector leg", but it is the wall time
of the dense + BM25 fan-out, and a blocking BM25 generation rebuild (~18s) hid
inside it. These tests pin the semantics documented in
`app.rag.retrieval_timing`: legs are max-merged (they run in parallel), refresh
blocking is a subset of refresh, and no legal text or query ever reaches the
sink.
"""

from __future__ import annotations

import asyncio
import contextlib
import pathlib
import time
from typing import Any

import pytest

from app.rag import retrieval_timing
from app.rag.bm25_index import BM25Index
from app.rag.retriever import RETRIEVAL_LEG_TIMING_KEYS, LegalRetriever
from app.rag.vector_store import MongoVectorStore
from app.schemas.common import RetrievedChunk

DENSE_S = 0.05
BM25_SEARCH_S = 0.03
REFRESH_S = 0.12


class _Embeddings:
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1, 0.2] for _ in texts]


def _chunk(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="statutory text long enough to survive the stub filter " * 3,
        score=0.9,
        metadata={"source_document": "x.pdf", "document_status": "active"},
    )


def _patch_store(
    monkeypatch: pytest.MonkeyPatch, store: MongoVectorStore, *, refresh: bool
) -> None:
    async def dense(*_a: Any, **_k: Any) -> list[RetrievedChunk]:
        await asyncio.sleep(DENSE_S)
        return [_chunk("dense")]

    async def ensure_generation() -> None:
        # Mirrors what the real method records, without needing Redis/Mongo.
        started = time.perf_counter()
        if refresh:
            await asyncio.sleep(REFRESH_S)
        elapsed = (time.perf_counter() - started) * 1000
        retrieval_timing.record_max("bm25_generation_refresh_blocking_ms", elapsed)
        retrieval_timing.record_max("bm25_generation_refresh_ms", elapsed + 1.0)

    def bm25_search(*_a: Any, **_k: Any) -> list[RetrievedChunk]:
        time.sleep(BM25_SEARCH_S)
        return [_chunk("sparse")]

    monkeypatch.setattr(store, "_local_cosine_leg", dense)
    monkeypatch.setattr("app.rag.vector_store.settings.vector_search_backend", "local")
    monkeypatch.setattr(
        "app.rag.vector_store.bm25_index.ensure_current_generation", ensure_generation
    )
    monkeypatch.setattr("app.rag.vector_store.bm25_index.search", bm25_search)


def _pin_rewrite(retriever: LegalRetriever) -> None:
    """These tests are about timing semantics, not query rewriting: pin the
    rewrite to identity so act hints the rewriter may append (and the
    Mongo-backed section lookups they trigger) cannot change what is measured."""

    async def identity(query: str, *_args, **_kwargs) -> str:
        return query

    retriever.rewrite_query = identity  # type: ignore[method-assign]


async def test_legs_are_recorded_separately_and_not_summed(monkeypatch) -> None:
    store = MongoVectorStore()
    _patch_store(monkeypatch, store, refresh=True)
    sink, token = retrieval_timing.start()
    try:
        # Two query variants, like `expand_queries`, running concurrently.
        await asyncio.gather(
            store.search([0.1], "variant one", 3, {}),
            store.search([0.1], "variant two", 3, {}),
        )
    finally:
        retrieval_timing.stop(token)

    dense_ms = sink["embedding_retrieval_ms"]
    bm25_ms = sink["bm25_retrieval_ms"]
    assert dense_ms >= DENSE_S * 1000 * 0.9
    assert dense_ms < (DENSE_S + REFRESH_S) * 1000  # not dense + bm25
    assert bm25_ms >= (REFRESH_S + BM25_SEARCH_S) * 1000 * 0.9  # refresh is part of the leg
    # Two parallel variants must not double the figure (max-merge, not sum).
    assert bm25_ms < 2 * (REFRESH_S + BM25_SEARCH_S) * 1000 * 0.95
    assert sink["bm25_generation_refresh_blocking_ms"] <= sink["bm25_generation_refresh_ms"]


async def test_retriever_exposes_all_fields_without_double_counting(monkeypatch) -> None:
    store = MongoVectorStore()
    _patch_store(monkeypatch, store, refresh=True)
    timings: dict[str, float] = {}
    retriever = LegalRetriever(embeddings=_Embeddings(), vector_store=store)
    _pin_rewrite(retriever)

    await retriever.retrieve(
        "zebra filing cabinet quarterly xylophone inventory",
        top_k=3,
        filters={},
        stage_timings=timings,
    )

    for key in ("embedding_ms", "vector_search_ms", *RETRIEVAL_LEG_TIMING_KEYS):
        assert key in timings, key
    # vector_search_ms wraps both legs (and so the refresh), so it bounds each.
    assert timings["vector_search_ms"] >= timings["bm25_retrieval_ms"] * 0.95
    assert timings["vector_search_ms"] >= timings["embedding_retrieval_ms"] * 0.95
    assert timings["bm25_retrieval_ms"] >= timings["bm25_generation_refresh_blocking_ms"] * 0.95
    # retrieval_total_ms contains the fan-out; it is not an additional stage.
    assert timings["retrieval_total_ms"] >= timings["vector_search_ms"]
    assert timings["retrieval_total_ms"] < timings["vector_search_ms"] + 250


async def test_no_refresh_reports_negligible_blocking(monkeypatch) -> None:
    store = MongoVectorStore()
    _patch_store(monkeypatch, store, refresh=False)
    timings: dict[str, float] = {}
    retriever = LegalRetriever(embeddings=_Embeddings(), vector_store=store)
    _pin_rewrite(retriever)

    await retriever.retrieve(
        "zebra filing cabinet quarterly xylophone inventory",
        top_k=3,
        filters={},
        stage_timings=timings,
    )

    assert timings["bm25_generation_refresh_blocking_ms"] < REFRESH_S * 1000 / 2


async def test_fields_present_and_zero_when_retrieval_cache_serves(monkeypatch) -> None:
    """A cache hit skips the fan-out; consumers still get a stable shape."""
    from app.rag import retriever as retriever_module

    async def cached(*_a: Any, **_k: Any) -> dict[str, Any]:
        return {"chunks": []}

    monkeypatch.setattr(retriever_module.retrieval_cache, "get", cached)
    timings: dict[str, float] = {}
    retriever = LegalRetriever(embeddings=_Embeddings(), vector_store=MongoVectorStore())
    with contextlib.suppress(
        Exception
    ):  # payload shape is irrelevant; only the pre-set fields matter
        await retriever.retrieve("anything about FIR", top_k=3, filters={}, stage_timings=timings)
    for key in RETRIEVAL_LEG_TIMING_KEYS:
        assert timings.get(key) == 0.0, key


async def test_sink_records_numbers_only(monkeypatch) -> None:
    store = MongoVectorStore()
    _patch_store(monkeypatch, store, refresh=False)
    sink, token = retrieval_timing.start()
    try:
        await store.search([0.1], "my client Ramesh Kumar's confidential matter", 3, {})
    finally:
        retrieval_timing.stop(token)
    assert all(isinstance(v, float) for v in sink.values())
    assert not any("ramesh" in k.lower() for k in sink)


async def test_real_refresh_records_blocking_subset_and_rebuild_failure_is_not_stale(
    monkeypatch,
) -> None:
    """Real `ensure_current_generation`: blocking <= refresh; a failed rebuild
    raises (lexical leg returns nothing) and does not mark the generation
    current, so stale metadata is never served as fresh."""

    class _Redis:
        value = b"1"

        async def get(self, _key: str) -> bytes:
            return self.value

    class _Holder:
        client = _Redis()

    import app.cache.redis_client as redis_module

    holder = _Holder()
    monkeypatch.setattr(redis_module, "redis_client", holder)
    index = BM25Index(cache_path=pathlib.Path("storage") / "_test_bm25_timing.pkl")
    outcome = {"fail": False, "calls": 0}

    async def rebuild(persist_in_background: bool = False) -> int:
        outcome["calls"] += 1
        await asyncio.sleep(0.05)
        if outcome["fail"]:
            raise RuntimeError("mongo down")
        index._set_corpus(["a"], ["alpha text"], [{"document_status": "active"}])
        return 1

    monkeypatch.setattr(index, "_rebuild_from_mongo", rebuild)

    sink, token = retrieval_timing.start()
    try:
        await index.ensure_current_generation()
        assert (
            45 <= sink["bm25_generation_refresh_blocking_ms"] <= sink["bm25_generation_refresh_ms"]
        )
        await index.ensure_current_generation()  # unchanged generation: no rebuild
        assert outcome["calls"] == 1

        holder.client.value = b"2"
        outcome["fail"] = True
        with pytest.raises(RuntimeError):
            await index.ensure_current_generation()
        # Still not marked current -> the next call retries the rebuild.
        with pytest.raises(RuntimeError):
            await index.ensure_current_generation()
        assert outcome["calls"] == 3
    finally:
        retrieval_timing.stop(token)


async def test_concurrent_refreshes_rebuild_once_and_never_expose_partial_index(
    monkeypatch,
) -> None:
    class _Redis:
        async def get(self, _key: str) -> bytes:
            return b"9"

    class _Holder:
        client = _Redis()

    import app.cache.redis_client as redis_module

    monkeypatch.setattr(redis_module, "redis_client", _Holder())
    index = BM25Index(cache_path=pathlib.Path("storage") / "_test_bm25_concurrency.pkl")
    calls = 0
    observed_partial = False

    async def rebuild(persist_in_background: bool = False) -> int:
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        index._set_corpus(
            ["a", "b"], ["alpha text", "beta text"], [{"document_status": "active"}] * 2
        )
        return 2

    monkeypatch.setattr(index, "_rebuild_from_mongo", rebuild)

    async def reader() -> None:
        nonlocal observed_partial
        await index.ensure_current_generation()
        bm25, ids, texts, metas = index._snapshot
        if bm25 is None or not (len(ids) == len(texts) == len(metas) == 2):
            observed_partial = True

    await asyncio.gather(*(reader() for _ in range(8)))
    assert calls == 1
    assert not observed_partial


async def test_concurrent_snapshot_writes_leave_a_complete_file_and_flush_waits() -> None:
    cache = pathlib.Path("storage") / "_test_bm25_atomic.pkl"
    index = BM25Index(cache_path=cache)
    try:
        ids = [f"c{i}" for i in range(2000)]
        texts = ["statutory provision text " * 20] * len(ids)
        metas = [{"document_status": "active"}] * len(ids)
        index._set_corpus(ids, texts, metas)
        for _ in range(4):
            index._persist_tasks.add(
                asyncio.ensure_future(asyncio.to_thread(index._save_to_disk, (ids, texts, metas)))
            )
        await index.flush_persistence()
        assert not any(not t.done() for t in index._persist_tasks)
        reloaded = BM25Index(cache_path=cache)
        assert reloaded._load_from_disk() is True
        assert reloaded.chunk_count == len(ids)
        assert not list(cache.parent.glob("_test_bm25_atomic.pkl.*.tmp"))
    finally:
        cache.unlink(missing_ok=True)


async def test_redis_unavailable_refresh_raises_and_snapshot_fallback_still_loads(
    monkeypatch,
) -> None:
    """`main.lifespan` catches the refresh failure and calls `ensure_loaded()`;
    both halves of that contract are pinned here."""

    class _DeadRedis:
        async def get(self, _key: str) -> bytes:
            raise ConnectionError("redis down")

    class _Holder:
        client = _DeadRedis()

    import app.cache.redis_client as redis_module

    monkeypatch.setattr(redis_module, "redis_client", _Holder())
    cache = pathlib.Path("storage") / "_test_bm25_redis_down.pkl"
    try:
        seeded = BM25Index(cache_path=cache)
        seeded._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
        seeded._save_to_disk()

        index = BM25Index(cache_path=cache)
        with pytest.raises(ConnectionError):
            await index.ensure_current_generation()
        assert not index.is_loaded
        await index.ensure_loaded()
        assert index.is_loaded
    finally:
        cache.unlink(missing_ok=True)


# --- generation-refresh sequencing (2026-10-13 stall investigation) ------------------


async def test_wait_until_current_returns_immediately_when_bm25_not_loaded() -> None:
    index = BM25Index(cache_path=pathlib.Path("storage") / "_test_bm25_wait_unloaded.pkl")
    started = time.perf_counter()
    assert await index.wait_until_current(b"5", timeout_s=5.0) is True
    assert time.perf_counter() - started < 0.2


async def test_wait_until_current_blocks_until_refresh_then_releases_and_times_out() -> None:
    index = BM25Index(cache_path=pathlib.Path("storage") / "_test_bm25_wait.pkl")
    index._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
    index._kb_generation = b"3"

    waiter = asyncio.ensure_future(index.wait_until_current(b"4", timeout_s=3.0))
    await asyncio.sleep(0.4)
    assert not waiter.done()  # BM25 still on generation 3: ANN rebuild must wait
    index._kb_generation = b"4"
    assert await asyncio.wait_for(waiter, timeout=2.0) is True

    # A newer generation also satisfies an older target; a stuck BM25 times out.
    index._kb_generation = b"9"
    assert await index.wait_until_current(b"4", timeout_s=1.0) is True
    index._kb_generation = b"3"
    assert await index.wait_until_current(b"4", timeout_s=0.3) is False


async def test_ann_background_rebuild_starts_only_after_bm25_is_current(monkeypatch) -> None:
    """The measured stall: ANN rebuild (GIL/CPU heavy) ran concurrently with the
    blocking BM25 refresh and inflated it ~3-5x. Order: BM25 first, ANN second;
    and a second kick for the same generation is a no-op (single flight)."""
    from app.rag import bm25_index as bm25_module
    from app.rag import local_ann_index as ann_module
    from app.rag.local_ann_index import LocalAnnIndex

    events: list[str] = []
    bm25 = BM25Index(cache_path=pathlib.Path("storage") / "_test_bm25_order.pkl")
    bm25._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
    bm25._kb_generation = b"1"
    monkeypatch.setattr(bm25_module, "bm25_index", bm25)

    monkeypatch.setattr(ann_module.settings, "local_ann_rebuild_quiet_seconds", 0.0)
    ann = LocalAnnIndex(cache_dir=pathlib.Path("storage") / "_test_ann_order")
    fetches = 0

    async def fake_fetch_and_build():
        nonlocal fetches
        fetches += 1
        events.append("ann_fetch")

    monkeypatch.setattr(ann, "_fetch_and_build", fake_fetch_and_build)

    ann._kick_off_background_rebuild(b"2")
    ann._kick_off_background_rebuild(b"2")  # duplicate kick while pending
    await asyncio.sleep(0.6)
    assert events == []  # BM25 not yet on generation 2

    events.append("bm25_refreshed")
    bm25._kb_generation = b"2"
    await asyncio.wait_for(ann._background_rebuild_task, timeout=3.0)
    assert events == ["bm25_refreshed", "ann_fetch"]
    assert fetches == 1


def test_answer_cache_hit_keeps_retrieval_timing_fields_on_chat_and_stream() -> None:
    """Measured regression: on an answer-cache hit the streaming response
    dropped the retrieval timing keys (stage_timings_ms had only the old
    ones), so the fields silently disappeared on the hottest path."""
    from unittest.mock import AsyncMock

    from app.schemas.chat import ChatRequest, ChatResponse
    from tests.test_streaming_parity import _collect, _service

    def cached_service():
        service = _service()
        service.response_cache.lookup = AsyncMock(return_value=({"response": {}}, "exact"))
        service._respond_from_cache = AsyncMock(
            return_value=ChatResponse(
                answer="cached answer",
                sources=[],
                confidence=1.0,
                lawyer_recommendation={"category": "none", "confidence": 0.0, "reason": "test"},
                detected_language="english",
                detected_intent="General Legal Query",
                latency_ms=1.0,
            )
        )
        return service

    request = ChatRequest(question="What is the punishment for cheque bounce?")
    chat_done = asyncio.run(cached_service().answer(request))
    events = asyncio.run(_collect(cached_service().answer_stream(request)))
    stream_done = next(e for e in events if e["event"] == "done")["data"]

    for timings in (chat_done.stage_timings_ms, stream_done["stage_timings_ms"]):
        for key in RETRIEVAL_LEG_TIMING_KEYS:
            assert timings.get(key) == 0.0, key


async def test_ann_rebuild_caps_and_restores_openmp_threads_in_the_worker(monkeypatch) -> None:
    """OpenMP thread count is per calling thread: the cap must be set inside
    the worker that runs `index.add`, and restored so reused pool threads are
    not left throttled."""
    import numpy as np

    from app.rag import local_ann_index as ann_module

    faiss = ann_module.faiss
    if faiss is None:
        pytest.skip("faiss not installed")
    calls: list[int] = []
    real_set = faiss.omp_set_num_threads
    monkeypatch.setattr(
        faiss, "omp_set_num_threads", lambda n: (calls.append(n), real_set(n))[1], raising=True
    )
    monkeypatch.setattr(ann_module.settings, "local_ann_rebuild_threads", 2)

    vectors = np.random.default_rng(0).random((64, 8), dtype=np.float32).tolist()
    phase: dict[str, float] = {}
    previous = faiss.omp_get_max_threads()
    await asyncio.to_thread(ann_module.LocalAnnIndex._build_index_sync, vectors, 8, phase)

    assert calls == [2, previous]
    assert phase["omp_threads"] == 2.0

    calls.clear()
    monkeypatch.setattr(ann_module.settings, "local_ann_rebuild_threads", -1)
    await asyncio.to_thread(ann_module.LocalAnnIndex._build_index_sync, vectors, 8, {})
    assert calls == [previous]  # -1 leaves FAISS's own default untouched


class _FakeCollection:
    def __init__(self, docs: list[dict]) -> None:
        self.docs = docs

    def find(self, *_a, **_k):
        async def gen():
            for doc in self.docs:
                await asyncio.sleep(0)
                yield doc

        return gen()


async def test_chunked_ann_conversion_matches_single_shot_and_keeps_id_order(monkeypatch) -> None:
    from types import SimpleNamespace

    import numpy as np

    from app.models.collections import EMBEDDINGS_METADATA
    from app.rag import local_ann_index as ann_module

    if ann_module.faiss is None:
        pytest.skip("faiss not installed")
    dim = 8
    rng = np.random.default_rng(1)
    docs = []
    for i in range(23):
        vec = rng.normal(size=dim).tolist()
        if i == 5:
            vec = vec[:-1]  # wrong dimension -> skipped, with its id
        if i == 9:
            vec = [0.0] * dim  # zero vector: norm guard
        docs.append({"_id": f"c{i}", "metadata": {"n": i}, "embedding": vec})
    docs.append({"_id": "no-embedding", "metadata": {}, "embedding": None})

    monkeypatch.setattr(
        ann_module, "mongodb", SimpleNamespace(db={EMBEDDINGS_METADATA: _FakeCollection(docs)})
    )
    monkeypatch.setattr(ann_module.settings, "embedding_dimensions", dim)
    monkeypatch.setattr(ann_module, "_CONVERT_CHUNK_ROWS", 4)  # 5 full chunks + remainder

    built = await ann_module.LocalAnnIndex(
        cache_dir=pathlib.Path("storage") / "_test_ann_chunk"
    )._fetch_and_build()

    kept = [d for d in docs if d["embedding"] and len(d["embedding"]) == dim]
    assert built.chunk_ids == [d["_id"] for d in kept]
    assert [m["n"] for m in built.metadatas] == [d["metadata"]["n"] for d in kept]
    assert "c5" not in built.chunk_ids and "no-embedding" not in built.chunk_ids
    assert built.index.ntotal == len(kept)

    legacy = ann_module.LocalAnnIndex._build_index_sync([d["embedding"] for d in kept], dim)
    query = np.asarray(kept[3]["embedding"], dtype=np.float32)[None, :]
    query /= np.linalg.norm(query)
    new_d, new_i = built.index.search(query, 5)
    old_d, old_i = legacy.search(query, 5)
    assert new_i.tolist() == old_i.tolist()
    assert np.allclose(new_d, old_d, atol=1e-6)
    assert built.chunk_ids[new_i[0][0]] == kept[3]["_id"]
