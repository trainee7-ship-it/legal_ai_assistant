"""In-process approximate-nearest-neighbor index for the local (non-Atlas)
retrieval fallback.

QA pass 2026-09-24 ("60,000-chunk local vector scan latency/timeout"):
`MongoVectorStore._local_cosine_leg` fetched up to `settings.
local_vector_scan_limit` full documents (id + text + metadata + the full
1024-dim embedding vector) from MongoDB on EVERY query, then brute-force
scored every one of them against the query vector -- an O(corpus size) cost
paid per query, not a one-time cost. Raising that limit to keep the whole
corpus reachable (see `local_vector_scan_limit_must_track_corpus_size`) fixed
correctness but made the cost worse: a live `/chat` call measured exceeding
the 150s request budget under concurrent KB-automation contention at 60,000.

This module trades that O(n)-per-query brute-force scan for an O(log n)
approximate one, using an in-memory FAISS HNSW graph (cosine similarity via
L2-normalized vectors + inner product) built once and kept warm across
requests -- mirroring `app.rag.bm25_index.BM25Index`'s own pattern exactly
(disk-cached, refreshed on the same Redis `kb-generation` counter
`ResponseCache.bump_generation()` already exists to invalidate, incrementally
updated on ordinary ingestion writes). Real MongoDB Atlas Vector Search
(`MongoVectorStore._atlas_vector_leg`) remains the preferred backend when
configured (`settings.vector_search_backend="atlas"`) -- this index only
exists for the `"local"` fallback this dev environment actually runs
(community MongoDB, no `mongot`/Atlas Search engine available; confirmed via
`.env`'s `VECTOR_SEARCH_BACKEND=local` and the running `mongo:7` container,
not `mongodb/mongodb-atlas-local`).

FAISS is not authoritative for `document_status`/ownership/jurisdiction
filtering -- an ANN graph has no query-time filter awareness. Every search
over-fetches (asks the graph for more neighbors than `limit`) and applies
`app.rag.metadata_filter.matches_filters` in Python afterward, the exact same
predicate `BM25Index` already uses, so a narrow filter (a specific session's
own private uploads) still gets a fair shot at enough true candidates rather
than being starved by an over-fetch window sized for the unfiltered case.
`search()` returns `None` (not `[]`) when the index cannot be used at all
(FAISS unavailable, never built, embedding-dimension mismatch) so the caller
can fall back to the exact, slower `_local_cosine_leg` brute-force scan --
this index is an optimization of the local fallback, never a silent
correctness downgrade from it.
"""

import asyncio
import contextlib
import importlib
import json
import os
import pickle
import shutil
import threading
import time
import uuid
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import structlog
from pymongo.errors import PyMongoError

from app.core.config import settings
from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA
from app.observability.metrics import metrics
from app.rag.metadata_filter import matches_filters
from app.rag.types import DocumentChunk
from app.schemas.common import RetrievedChunk

log = structlog.get_logger(__name__)

faiss: Any  # the faiss module, or None on a host without faiss-cpu installed
try:
    faiss = importlib.import_module("faiss")
except ImportError:  # pragma: no cover - exercised only on a host without faiss-cpu installed
    faiss = None

# Incremental changes (uploads, removals, status flips) that arrive while a
# rebuild is scanning Mongo are journaled by chunk id and replayed onto the new
# index before it is published. Past this many journaled vectors the build is
# abandoned instead (the live index already holds every change; see
# `_Journal`), bounding the journal's memory (4 KB per float32 row).
_JOURNAL_MAX_VECTORS = 20_000
# Replay this many journal ops off the lock; only the remainder is applied
# inside the (event-loop-blocking) swap.
_JOURNAL_CATCHUP_OPS = 200
_SNAPSHOT_FORMAT = 2
_CRC_CHUNK_BYTES = 8 * 1024 * 1024
# Rows converted per GIL-holding numpy call during a rebuild (~40ms each).
_CONVERT_CHUNK_ROWS = 1024
_HNSW_M = 32
_HNSW_EF_CONSTRUCTION = 80
_HNSW_EF_SEARCH_FLOOR = 64
# How many extra candidates the ANN graph is asked for beyond `limit`, before
# `matches_filters` narrows them down -- widened progressively (see `search`)
# only if the first, cheaper attempt starves under a narrow filter.
_OVER_FETCH_MULTIPLIER = 6


class _JournalOverflow(RuntimeError):
    """Too many incremental changes arrived during one build to replay."""


@dataclass
class _Journal:
    """Incremental changes made to the LIVE index while one build was running.

    A build streams Mongo with no lock held and swaps in a fresh index. The
    incremental hooks keep mutating the old index meanwhile, and for changes
    that bump no ``kb-generation`` (private uploads) they are the ONLY way the
    ANN index ever learns of them -- so a plain swap silently dropped new
    chunks, resurrected removed ones and re-activated superseded ones. Ops are
    keyed by chunk id (positions differ between the old and new index):

    - ``("upsert", chunk_id, normalised_float32_vector_or_None, metadata)``
    - ``("remove", frozenset(chunk_ids))``
    - ``("status", frozenset(chunk_ids), status)``
    """

    ops: list[tuple[Any, ...]] = field(default_factory=list)
    vectors: int = 0
    overflow: bool = False


@dataclass
class _ReplayState:
    applied: int = 0  # journal ops already applied to the built index
    positions: dict[str, int] | None = None  # chunk id -> position in the built index
    removed: set[int] = field(default_factory=set)
    pending_vectors: list[Any] = field(default_factory=list)


@dataclass(frozen=True)
class _BuiltIndex:
    """A freshly built FAISS index plus its parallel id/metadata arrays,
    not yet installed as `LocalAnnIndex`'s live state -- see `_fetch_and_
    build`/`_swap_in`'s own docstrings for why construction and installation
    are two separate steps."""

    index: Any
    chunk_ids: list[str]
    metadatas: list[dict[str, Any]]
    dim: int
    journal_id: int | None = None
    replay: _ReplayState = field(default_factory=_ReplayState, compare=False)


@dataclass
class _Snapshot:
    """A consistent copy of the live index taken under the lock, so the slow
    disk write can happen without it."""

    index_bytes: Any  # uint8 ndarray from faiss.serialize_index
    chunk_ids: list[str]
    metadatas: list[dict[str, Any]]
    removed_positions: set[int]
    dim: int
    ntotal: int
    generation: str | None


class LocalAnnIndex:
    """Disk-cached, incrementally-updated FAISS HNSW index over
    `embeddings_metadata`'s embedding vectors. See module docstring."""

    def __init__(self, cache_dir: Path | None = None) -> None:
        # Resolved from settings (`LOCAL_ANN_CACHE_DIR`) so a second instance
        # or a test run can never share -- and overwrite -- the production
        # cache directory by accident.
        self.cache_dir = cache_dir if cache_dir is not None else settings.local_ann_cache_dir
        self._index: Any = None
        self._chunk_ids: list[str] = []
        self._metadatas: list[dict[str, Any]] = []
        self._removed_positions: set[int] = set()
        self._dim: int = 0
        self._lock = asyncio.Lock()
        self._kb_generation: bytes | None = None
        self._background_rebuild_task: asyncio.Task[None] | None = None
        # Journals of in-flight builds (see `_Journal`), keyed by build id.
        self._journals: dict[int, _Journal] = {}
        self._journal_seq = 0
        # Persistence: coalesced background writer + serialised file writes.
        self._persist_task: asyncio.Task[None] | None = None
        self._mutation_seq = 0  # bumped by every change that should reach disk
        self._persisted_seq = 0  # highest seq known to be durably written
        self._deferred_dirty = False  # a fire-and-forget persist is wanted again
        self._write_lock = threading.Lock()
        # Source generation stamped on the snapshot that `_load_from_disk` loaded.
        self._disk_generation: bytes | None = None

    @property
    def is_loaded(self) -> bool:
        return self._index is not None

    @property
    def chunk_count(self) -> int:
        return len(self._chunk_ids) - len(self._removed_positions)

    async def ensure_current_generation(self) -> bool:
        """Idempotent per-generation refresh, mirroring `BM25Index.
        ensure_current_generation`'s trigger (the same Redis `kb-generation`
        counter, so an operator who already knows to call `ResponseCache.
        bump_generation()` after a retrieval-affecting change invalidates
        this index too) but deliberately NOT its blocking rebuild -- see
        `_kick_off_background_rebuild`'s own comment for why. Returns
        whether the index is usable after this call; `False` (FAISS
        missing, Mongo unreachable, empty corpus, first build still running)
        tells the caller to fall back to the brute-force scan for this
        request rather than blocking it on a retry loop.
        """
        if faiss is None:
            return False
        generation: bytes | None
        try:
            from app.cache.redis_client import redis_client
            from app.cache.response_cache import CACHE_KEY_PREFIX

            raw_generation = await redis_client.client.get(f"{CACHE_KEY_PREFIX}:kb-generation")
            generation = (
                raw_generation.encode()
                if isinstance(raw_generation, str)
                else (raw_generation or b"0")
            )
        except Exception as exc:  # noqa: BLE001 - Redis unavailable must not block retrieval; keep serving whatever generation is already loaded
            log.warning("local_ann_generation_check_failed", error=str(exc))
            generation = self._kb_generation
        if self._index is not None and generation == self._kb_generation:
            return True
        if self._index is not None:
            # QA pass 2026-09-24: confirmed live -- a background KB-
            # automation job bumps `kb-generation` while this dev machine's
            # ingestion runs continuously (see [[local-vector-scan-limit-
            # must-track-corpus-size]]), and a synchronous rebuild here (the
            # original design, mirroring BM25's own blocking behavior)
            # measured a live `/chat` request's OWN retrieval leg stalling
            # for ~90s waiting on a full 56,000-vector HNSW rebuild it
            # happened to trigger -- reintroducing, via a different
            # mechanism, exactly the multi-second retrieval-latency problem
            # this index exists to fix. An index that is already built and
            # merely stale is still correct enough to serve immediately
            # (new chunks since the last rebuild are ALSO individually
            # reachable already via `add_or_update_chunks`'s incremental
            # `index.add` -- a full rebuild here only additionally cleans up
            # `remove_chunk_ids`/`mark_document_status` staleness, not
            # reachability of new content) -- so a stale-but-loaded index is
            # served as-is, and a fresh rebuild is kicked off in the
            # background rather than blocking this or any other in-flight
            # request on it.
            if generation is not None:
                self._kick_off_background_rebuild(generation)
            return True
        # Cold start (`self._index` still `None` for this process): unlike
        # the already-loaded case above, there is nothing to serve yet, so
        # blocking IS correct here -- but ONLY the first caller should pay
        # for it. Confirmed live (2026-09-24): a single `/chat` request's
        # OWN several concurrent query-expansion legs (`LegalRetriever.
        # _search_legs` runs each variant's `vector_store.search()`
        # concurrently), each independently reaching this method before the
        # first had finished, each started ITS OWN full Mongo fetch + FAISS
        # build with no coordination at all -- multiple simultaneous ~75s
        # rebuilds racing each other. A non-blocking `locked()` check
        # (rather than every concurrent caller queuing behind the lock)
        # sends every caller but the first straight to the brute-force
        # fallback for just this one request instead -- self-healing the
        # moment the first build finishes and swaps `self._index` in.
        if self._lock.locked():
            return False
        async with self._lock:
            if self._index is not None:
                self._kb_generation = generation
                return True
            if await asyncio.to_thread(self._load_from_disk):
                # A snapshot records the generation it was built from. If that
                # is older than Redis's, label it so, and the normal stale-index
                # path rebuilds it in the background; a legacy snapshot has no
                # recorded generation and is trusted as before.
                self._kb_generation = (
                    self._disk_generation if self._disk_generation is not None else generation
                )
                if (
                    self._disk_generation is not None
                    and generation is not None
                    and self._disk_generation != generation
                ):
                    self._kick_off_background_rebuild(generation)
                return True
            built = await self._fetch_and_build()
            try:
                self._swap_in(built)
            except _JournalOverflow:
                # No old index to fall back on, so the brute-force scan serves
                # this request; the next request retries the cold build.
                log.warning("local_ann_cold_build_abandoned_journal_overflow")
                return False
            self._kb_generation = generation
        if built is not None:
            self._schedule_persist()
        return self._index is not None

    async def rebuild(self) -> int:
        """Explicit full rebuild, bypassing any disk cache -- for an
        admin-triggered resync if incremental adds and the real corpus ever
        drift (mirrors `BM25Index.rebuild`). Same no-lock-during-the-
        expensive-part shape as the background path below."""
        built = await self._fetch_and_build()
        try:
            await self._publish(built)
        except _JournalOverflow:
            log.warning("local_ann_explicit_rebuild_abandoned_journal_overflow")
            return self.chunk_count
        if built is not None:
            self._schedule_persist()
        return self.chunk_count

    async def cancel_background_rebuild(self) -> None:
        """Shutdown hook: stop awaiting an in-flight background rebuild so it
        cannot swap in or persist after the databases are closed. A FAISS
        build already running in a worker thread cannot be interrupted; only
        the awaiting coroutine (and everything after it) is cancelled."""
        task, self._background_rebuild_task = self._background_rebuild_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _read_generation(self) -> bytes | None:
        """Current Redis ``kb-generation`` or None when it cannot be read."""
        try:
            from app.cache.redis_client import redis_client
            from app.cache.response_cache import CACHE_KEY_PREFIX

            raw = await redis_client.client.get(f"{CACHE_KEY_PREFIX}:kb-generation")
        except Exception as exc:  # noqa: BLE001 - debounce is best-effort; never block a rebuild on Redis
            log.warning("local_ann_generation_read_failed", error=str(exc))
            return None
        if isinstance(raw, str):
            return raw.encode()
        return raw or b"0"

    async def _wait_for_quiet_generation(self, observed: bytes) -> tuple[bytes, int, float]:
        """Defer the rebuild while ``kb-generation`` is still changing.

        Returns ``(generation_to_build, bumps_seen_while_waiting, deferred_ms)``.
        The returned generation is the newest one seen, so the finished index
        is labelled with it; a bump that lands after this point simply makes
        the next request schedule another rebuild (conservative). Bounded by
        ``local_ann_rebuild_max_defer_seconds`` so a never-ending stream of
        bumps cannot starve the rebuild.
        """
        quiet = settings.local_ann_rebuild_quiet_seconds
        started = time.monotonic()
        if quiet <= 0:
            return observed, 0, 0.0
        max_defer = max(quiet, settings.local_ann_rebuild_max_defer_seconds)
        current, bumps, last_change = observed, 0, started
        while True:
            await asyncio.sleep(min(0.5, quiet))
            latest = await self._read_generation()
            now = time.monotonic()
            if latest is not None and latest != current:
                current, bumps, last_change = latest, bumps + 1, now
            if now - last_change >= quiet or now - started >= max_defer:
                return current, bumps, (now - started) * 1000

    def _kick_off_background_rebuild(self, generation: bytes) -> None:
        """Fire-and-forget rebuild, de-duplicated so a burst of concurrent
        requests observing the same stale generation starts at most ONE
        rebuild rather than one per request. The expensive Mongo fetch +
        FAISS build (`_fetch_and_build`, seconds to ~90s on this corpus)
        runs with NO lock held at all -- `search()`/`add_or_update_chunks()`
        keep reading/writing the OLD `self._index` throughout, completely
        unaffected. Only the final swap (`_swap_in`, plain attribute
        assignment, effectively instant) briefly holds `self._lock`.
        """
        if self._background_rebuild_task is not None and not self._background_rebuild_task.done():
            return

        async def _run() -> None:
            run_started = time.perf_counter()
            previous_generation = self._kb_generation
            log.info(
                "local_ann_background_rebuild_started",
                from_generation=previous_generation.decode() if previous_generation else None,
                to_generation=generation.decode(),
            )
            try:
                from app.rag.bm25_index import bm25_index

                quiet_generation, bumps_seen, deferred_ms = await self._wait_for_quiet_generation(
                    generation
                )
                if bumps_seen or deferred_ms:
                    log.info(
                        "local_ann_rebuild_debounced",
                        from_generation=generation.decode(),
                        to_generation=quiet_generation.decode(),
                        bumps_during_wait=bumps_seen,
                        deferred_ms=round(deferred_ms, 2),
                    )
                target = quiet_generation
                wait_started = time.perf_counter()
                bm25_current = await bm25_index.wait_until_current(
                    target, settings.local_ann_rebuild_wait_for_bm25_seconds
                )
                log.info(
                    "local_ann_rebuild_waited_for_bm25",
                    waited_ms=round((time.perf_counter() - wait_started) * 1000, 2),
                    bm25_current=bm25_current,
                    to_generation=target.decode(),
                )
                built = await self._fetch_and_build()
                build_done = time.perf_counter()
                # Replays journaled changes, then swaps and relabels atomically
                # under the lock. Raises (publishing nothing) on journal overflow.
                await self._publish(built, label=target)
                if built is not None:
                    self._schedule_persist()
                log.info(
                    "local_ann_background_rebuild_finished",
                    to_generation=target.decode(),
                    build_ms=round((build_done - run_started) * 1000, 2),
                    total_ms=round((time.perf_counter() - run_started) * 1000, 2),
                )
            except Exception as exc:  # noqa: BLE001 - a failed background rebuild must not crash the process; the stale index keeps serving until the next attempt
                log.warning("local_ann_background_rebuild_failed", error=str(exc))

        self._background_rebuild_task = asyncio.ensure_future(_run())

    # ----- journal of changes made while a build is in flight -------------------

    def _begin_journal(self) -> int:
        self._journal_seq += 1
        self._journals[self._journal_seq] = _Journal()
        return self._journal_seq

    def _discard_journal(self, journal_id: int | None) -> None:
        if journal_id is not None:
            self._journals.pop(journal_id, None)

    def _record(self, op: tuple[Any, ...], vectors: int = 0) -> None:
        """Append ``op`` to every in-flight build's journal. Past
        ``_JOURNAL_MAX_VECTORS`` a journal is marked overflowed and emptied;
        its build is then abandoned at publication (the live index already has
        every change, so keeping it is correct)."""
        for journal in self._journals.values():
            if journal.overflow:
                continue
            journal.ops.append(op)
            journal.vectors += vectors
            if journal.vectors > _JOURNAL_MAX_VECTORS:
                journal.overflow = True
                journal.ops.clear()
                metrics.increment("local_ann_journal_overflow")
                log.warning("local_ann_journal_overflow", limit=_JOURNAL_MAX_VECTORS)

    def _record_upserts(self, chunks: list[DocumentChunk]) -> None:
        dim = self._dim or settings.embedding_dimensions
        for chunk in chunks:
            vector = None
            if chunk.embedding and len(chunk.embedding) == dim:
                array = np.asarray(chunk.embedding, dtype=np.float32)
                norm = float(np.linalg.norm(array))
                vector = array / (norm if norm != 0.0 else 1.0)
            self._record(
                ("upsert", chunk.chunk_id, vector, chunk.metadata), 1 if vector is not None else 0
            )

    @staticmethod
    def _apply_ops(built: "_BuiltIndex", ops: list[tuple[Any, ...]]) -> None:
        """Replay journaled ops onto a build that is NOT yet published, with the
        same semantics the live hooks have: an upsert of an id already indexed
        only refreshes its metadata (a removed id stays removed); an unknown id
        is appended; removals hide a position; status flips patch metadata.
        New vectors are batched into one ``index.add`` per call, appended in the
        same order as their ids so positions stay aligned."""
        state = built.replay
        if state.positions is None:
            state.positions = {cid: i for i, cid in enumerate(built.chunk_ids)}
        positions = state.positions
        for op in ops:
            kind = op[0]
            if kind == "upsert":
                _, chunk_id, vector, metadata = op
                position = positions.get(chunk_id)
                if position is not None:
                    built.metadatas[position] = metadata
                elif vector is not None:
                    built.chunk_ids.append(chunk_id)
                    built.metadatas.append(metadata)
                    positions[chunk_id] = len(built.chunk_ids) - 1
                    state.pending_vectors.append(vector)
            elif kind == "remove":
                for chunk_id in op[1]:
                    position = positions.get(chunk_id)
                    if position is not None:
                        state.removed.add(position)
            elif kind == "status":
                for chunk_id in op[1]:
                    position = positions.get(chunk_id)
                    if position is not None:
                        built.metadatas[position] = {
                            **built.metadatas[position],
                            "document_status": op[2],
                        }
        if state.pending_vectors:
            built.index.add(np.vstack(state.pending_vectors).astype(np.float32, copy=False))
            state.pending_vectors.clear()

    def _apply_journal(self, built: "_BuiltIndex") -> None:
        journal = self._journals.get(built.journal_id) if built.journal_id is not None else None
        if journal is None or journal.overflow:
            return
        ops = journal.ops[built.replay.applied :]
        self._apply_ops(built, ops)
        built.replay.applied += len(ops)

    async def _publish(self, built: "_BuiltIndex | None", label: bytes | None = None) -> None:
        """Replay what changed during the build, then atomically swap it in.

        Most of the replay runs in a worker thread against the unpublished
        build; only the small remainder runs inside the lock, in the swap itself,
        so searches and ingestion are not stalled by a large journal. Raises
        ``_JournalOverflow`` (state untouched) when too much changed to replay.
        """
        if built is not None and built.journal_id is not None:
            journal = self._journals.get(built.journal_id)
            while (
                journal is not None
                and not journal.overflow
                and len(journal.ops) - built.replay.applied > _JOURNAL_CATCHUP_OPS
            ):
                await asyncio.to_thread(self._apply_journal, built)
        async with self._lock:
            self._swap_in(built)
            if label is not None:
                self._kb_generation = label

    async def add_or_update_chunks(self, chunks: list[DocumentChunk]) -> None:
        """Incremental hook, called from `MongoVectorStore.upsert_chunks`
        alongside the BM25 hook -- so newly-ingested content is searchable
        immediately rather than waiting for the next `kb-generation` bump.

        A chunk id the index has never seen is appended (new HNSW node); a
        chunk id already indexed only has its cached metadata refreshed in
        place (the embedding itself essentially never changes for an
        existing id in this pipeline -- `BM25Index.add_or_update_chunks`'s
        own comment notes a re-index mints fresh `uuid4` ids rather than
        reusing one). HNSW has no cheap in-place vector update; a genuine
        embedding change for an existing id is picked up at the next full
        rebuild (`kb-generation` bump or `rebuild()`), same as BM25's own
        documented limitation for `remove_chunk_ids` in between rebuilds.
        """
        if faiss is None or not chunks:
            return
        if self._journals:
            self._record_upserts(chunks)
        if self._index is None and self._lock.locked():
            # Another caller (e.g. a concurrent `/chat` request's own
            # cold-start build, see `ensure_current_generation`) is already
            # doing the one-time first build, which fetches fresh from
            # Mongo -- these chunks (already written to Mongo by the caller
            # before this hook runs) will be picked up by it. Starting a
            # SECOND redundant full rebuild here would only add contention.
            return
        if self._index is None and not await asyncio.to_thread(self._load_from_disk):
            # Nothing loaded yet -- a fresh rebuild from Mongo already picks
            # these chunks up (upsert_chunks writes to Mongo first). Runs
            # the expensive fetch+build unlocked, same reasoning as
            # `ensure_current_generation`/`_kick_off_background_rebuild`.
            built = await self._fetch_and_build()
            try:
                await self._publish(built)
            except _JournalOverflow:
                log.warning("local_ann_cold_build_abandoned_journal_overflow")
                return
            if built is not None:
                self._schedule_persist()
            return
        changed = False
        async with self._lock:
            existing = {chunk_id: pos for pos, chunk_id in enumerate(self._chunk_ids)}
            new_vectors: list[list[float]] = []
            new_ids: list[str] = []
            new_metadatas: list[dict[str, Any]] = []
            for chunk in chunks:
                pos = existing.get(chunk.chunk_id)
                if pos is not None:
                    self._metadatas[pos] = chunk.metadata
                    continue
                if not chunk.embedding or len(chunk.embedding) != self._dim:
                    continue
                new_vectors.append(chunk.embedding)
                new_ids.append(chunk.chunk_id)
                new_metadatas.append(chunk.metadata)
            if new_vectors:
                self._add_vectors(new_vectors, new_ids, new_metadatas)
                changed = True
        # `index.add()` on an HNSW graph of this size is a few milliseconds
        # for a handful of new vectors (unlike a full rebuild) -- held
        # inside the lock above as plain sync code, no `asyncio.to_thread`,
        # since the point of moving work off-lock is avoiding SECONDS-long
        # holds, not eliminating single-digit-millisecond ones. Only the
        # slower disk persist happens outside the lock.
        if changed:
            await self._persist_after_mutation()

    async def remove_chunk_ids(self, chunk_ids: set[str]) -> int:
        """Marks ids invisible to future searches (see module docstring's
        note on HNSW having no cheap removal) -- their vectors stay in the
        graph, wasting a little memory/search time until the next full
        rebuild, exactly like an over-fetch-and-filter miss rather than a
        correctness gap."""
        if not chunk_ids:
            return 0
        if self._journals:
            self._record(("remove", frozenset(chunk_ids)))
        async with self._lock:
            if self._index is None:
                return 0
            removed = 0
            for pos, chunk_id in enumerate(self._chunk_ids):
                if chunk_id in chunk_ids and pos not in self._removed_positions:
                    self._removed_positions.add(pos)
                    removed += 1
        if removed:
            await self._persist_after_mutation()
        return removed

    async def mark_document_status(self, chunk_ids: set[str], status: str) -> int:
        """Mirrors `BM25Index.mark_document_status` -- patches the cached
        `document_status` in place (called from `MongoVectorStore.
        activate_version`) without touching the FAISS graph itself."""
        if not chunk_ids:
            return 0
        if self._journals:
            self._record(("status", frozenset(chunk_ids), status))
        async with self._lock:
            if self._index is None:
                return 0
            updated = 0
            for pos, chunk_id in enumerate(self._chunk_ids):
                if chunk_id in chunk_ids:
                    self._metadatas[pos] = {**self._metadatas[pos], "document_status": status}
                    updated += 1
        if updated:
            await self._persist_after_mutation()
        return updated

    async def search(
        self, query_embedding: list[float], limit: int, filters: dict[str, Any]
    ) -> list[RetrievedChunk] | None:
        """Approximate cosine search over the HNSW graph. Returns `None`
        (never `[]` for "unusable") when the index cannot answer this query
        at all, so `MongoVectorStore._local_cosine_leg` can fall back to its
        exact brute-force scan rather than silently treating "ANN
        unavailable" as "zero real matches" for the user.
        """
        dim = self._dim
        if self._index is None or dim == 0 or len(query_embedding) != dim:
            return None
        query = np.asarray([query_embedding], dtype=np.float32)
        norm = float(np.linalg.norm(query))
        if norm == 0.0:
            return []
        query = query / norm
        search_started = time.perf_counter()
        # Holds `self._lock` for the actual FAISS calls below (not just a
        # snapshot read): `index.search()` is not guaranteed safe to run
        # concurrently with `index.add()` (`add_or_update_chunks`/a
        # rebuild's `_swap_in`) on the same underlying FAISS object.
        # Concurrent SEARCHES do serialize against each other too as a
        # result, but each one is single-digit-to-low-double-digit
        # milliseconds on this corpus (confirmed live via `local_ann_search_
        # timing`) -- negligible next to the seconds-to-90s rebuild cost
        # this lock is NOT held for (see `_fetch_and_build`/`_swap_in`).
        # Progressive over-fetch: the cheap common case (broad/no filter)
        # succeeds on the first, narrow attempt; a genuinely narrow filter
        # (e.g. one session's own private uploads among a 60k-chunk shared
        # corpus) widens up to the full graph rather than returning a
        # false-empty result the way a single fixed over-fetch window would.
        results: list[RetrievedChunk] = []
        async with self._lock:
            index = self._index
            chunk_ids = self._chunk_ids
            metadatas = self._metadatas
            removed = self._removed_positions
            if index is None or not chunk_ids:
                return None
            total = len(chunk_ids)
            for attempt_k in (
                min(total, max(limit * _OVER_FETCH_MULTIPLIER, limit)),
                min(total, limit * _OVER_FETCH_MULTIPLIER * 4),
                total,
            ):
                scores, ids = await asyncio.to_thread(self._search_sync, index, query, attempt_k)
                results = []
                for score, position in zip(scores[0], ids[0]):
                    if position < 0 or position in removed:
                        continue
                    metadata = metadatas[position]
                    if not matches_filters(metadata, filters):
                        continue
                    results.append(
                        RetrievedChunk(
                            chunk_id=chunk_ids[position],
                            text="",
                            score=float(max(0.0, score)),
                            metadata=metadata,
                        )
                    )
                if len(results) >= limit or attempt_k >= total:
                    break
        search_ms = (time.perf_counter() - search_started) * 1000
        winners = results[:limit]
        hydrate_started = time.perf_counter()
        await self._hydrate_text(winners)
        log.info(
            "local_ann_search_timing",
            corpus_size=total,
            winner_count=len(winners),
            search_ms=round(search_ms, 2),
            hydrate_ms=round((time.perf_counter() - hydrate_started) * 1000, 2),
        )
        metrics.increment("local_ann_search_used")
        return winners

    @staticmethod
    def _search_sync(index: Any, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        # Progressive over-fetch can reach the whole corpus under narrow
        # ownership/review/jurisdiction filters. HNSW's very large efSearch
        # then spends seconds traversing a graph whose EVERY row is wanted.
        # The backing flat index contains the same normalized vectors and
        # row ids: an exact scan is faster here, without starving filters or
        # weakening recall. Keep approximate search for smaller windows.
        if k >= index.ntotal:
            exact_results: tuple[np.ndarray, np.ndarray] = index.storage.search(query, k)
            return exact_results
        index.hnsw.efSearch = max(_HNSW_EF_SEARCH_FLOOR, k * 2)
        scores_and_ids: tuple[np.ndarray, np.ndarray] = index.search(query, k)
        return scores_and_ids

    async def _hydrate_text(self, chunks: list[RetrievedChunk]) -> None:
        """The FAISS graph and its metadata cache never hold chunk `text`
        (only the embedding + metadata, to keep the resident index small) --
        fetched here, once, only for the handful of winning ids a query
        actually needs, via an indexed `_id`-`$in` lookup. This is the whole
        reason this index is cheaper than the brute-force scan it replaces:
        that leg fetched full text + metadata + embedding for every one of
        up to `local_vector_scan_limit` candidates on every query; this leg
        fetches full documents for only the (typically tens of) winners.
        """
        if not chunks:
            return
        ids = [chunk.chunk_id for chunk in chunks]
        texts: dict[str, str] = {}
        try:
            collection = mongodb.db[EMBEDDINGS_METADATA]
            async for item in collection.find({"_id": {"$in": ids}}, {"text": 1}):
                texts[str(item["_id"])] = item.get("text", "")
        # defensive: a Mongo hiccup during hydration must not crash retrieval
        # -- the caller already committed to these `chunk_id`s/scores/
        # metadata from the ANN search itself; losing only the display text
        # degrades the answer, it does not make it wrong. RuntimeError also
        # covers `mongodb.db` raising "MongoDB client is not connected." in a
        # unit test that seeds this index directly without a live connection.
        except (PyMongoError, RuntimeError) as exc:  # see comment above
            log.warning("local_ann_hydrate_text_failed", error=str(exc))
        for chunk in chunks:
            chunk.text = texts.get(chunk.chunk_id, "")

    def _add_vectors(
        self, vectors: list[list[float]], ids: list[str], metadatas: list[dict[str, Any]]
    ) -> None:
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        matrix = matrix / norms
        self._index.add(matrix)
        self._chunk_ids.extend(ids)
        self._metadatas.extend(metadatas)

    async def _fetch_and_build(self) -> "_BuiltIndex | None":
        """Scan Mongo and build a fresh index off to the side, journaling every
        incremental change made to the live index in the meantime.

        The journal opens BEFORE the scan starts and is consumed by the swap
        (``_publish``/``_swap_in``), so a change is either already in the scan
        or in the journal (or both; replay is idempotent by chunk id). On any
        failure -- including cancellation -- the journal is dropped and nothing
        was published: the existing index is untouched. Source generation: the
        caller labels the published index with the ``kb-generation`` it read
        BEFORE calling this, which is conservative -- anything bumped later
        leaves the label older than Redis and triggers another rebuild.
        """
        if faiss is None:
            return None
        journal_id = self._begin_journal()
        try:
            return await self._scan_and_build(journal_id)
        except BaseException:
            self._discard_journal(journal_id)
            raise

    async def _scan_and_build(self, journal_id: int) -> "_BuiltIndex | None":
        """No lock held at all -- both the Mongo fetch (network I/O) and the
        FAISS build (`asyncio.to_thread`, CPU-bound, ~30-90s on this corpus)
        operate on entirely local variables, never touching `self._index`.
        Concurrent `search()`/`add_or_update_chunks()` calls keep reading/
        writing the OLD index throughout, completely unaffected -- see
        `_swap_in` for the only step that actually touches shared state.
        Streams id + embedding only (never `text`, see `_hydrate_text`) --
        for a 55,000-chunk corpus at 1024 dims this is ~220MB of vector data
        over the wire once, versus the same payload PLUS full chunk text on
        every single query the brute-force leg it replaces used to pay.
        Returns `None` (not a `_BuiltIndex` with an empty index) when the
        corpus itself is empty, so `_swap_in` can tell "rebuild found
        nothing" apart from "rebuild wasn't attempted" in its own caller.
        """
        collection = mongodb.db[EMBEDDINGS_METADATA]
        chunk_ids: list[str] = []
        metadatas: list[dict[str, Any]] = []
        dim = settings.embedding_dimensions
        started = time.perf_counter()
        fetch_started = started
        # Convert to normalised float32 in small chunks WHILE fetching. One
        # `np.asarray` over all ~63k python lists was a single C call holding
        # the GIL for ~2.2s (measured: isolated max event-loop lag 2204ms,
        # versus 190ms for the whole fetch) and kept ~65M python floats alive
        # until the end. Each chunk below holds the GIL for tens of ms and its
        # lists are freed immediately. Row order == `chunk_ids` order.
        pending: list[list[float]] = []
        matrix_chunks: list[Any] = []
        convert_ms = 0.0

        async def _flush() -> None:
            nonlocal pending, convert_ms
            if not pending:
                return
            batch, pending = pending, []
            convert_started = time.perf_counter()
            matrix_chunks.append(await asyncio.to_thread(self._normalised_float32, batch))
            convert_ms += (time.perf_counter() - convert_started) * 1000

        async for item in collection.find({}, {"metadata": 1, "embedding": 1}):
            embedding = item.get("embedding") or []
            if len(embedding) != dim:
                continue
            chunk_ids.append(str(item["_id"]))
            metadatas.append(item.get("metadata", {}))
            pending.append(embedding)
            if len(pending) >= _CONVERT_CHUNK_ROWS:
                await _flush()
        await _flush()
        if not matrix_chunks:
            journal = self._journals.get(journal_id)
            if journal is not None and any(
                op[0] == "upsert" and op[2] is not None for op in journal.ops
            ):
                # The scan saw nothing, but a chunk was added while it ran: build
                # an empty index and let the journal replay put it in, rather
                # than returning None (which would clear the index).
                log.warning("local_ann_index_rebuild_found_no_vectors_but_journal_has_adds")
                empty = faiss.IndexHNSWFlat(dim, _HNSW_M, faiss.METRIC_INNER_PRODUCT)
                return _BuiltIndex(
                    index=empty, chunk_ids=[], metadatas=[], dim=dim, journal_id=journal_id
                )
            log.warning("local_ann_index_rebuild_found_no_vectors")
            self._discard_journal(journal_id)
            return None
        matrix = matrix_chunks[0] if len(matrix_chunks) == 1 else np.vstack(matrix_chunks)
        matrix_chunks.clear()  # drop the per-chunk copies before the index build
        fetch_ms = (time.perf_counter() - fetch_started) * 1000 - convert_ms
        phase_ms: dict[str, float] = {"convert_ms": convert_ms}
        index = await asyncio.to_thread(self._build_index_sync, matrix, dim, phase_ms)
        log.info(
            "local_ann_index_built",
            chunk_count=len(chunk_ids),
            build_ms=round((time.perf_counter() - started) * 1000, 2),
            fetch_ms=round(fetch_ms, 2),
            convert_ms=round(phase_ms.get("convert_ms", 0.0), 2),
            hnsw_add_ms=round(phase_ms.get("hnsw_add_ms", 0.0), 2),
            omp_threads=int(phase_ms.get("omp_threads", 0)),
        )
        return _BuiltIndex(
            index=index, chunk_ids=chunk_ids, metadatas=metadatas, dim=dim, journal_id=journal_id
        )

    def _swap_in(self, built: "_BuiltIndex | None") -> None:
        """Caller must already hold `self._lock`. Plain attribute
        assignment only -- no `await` anywhere in this method -- so it is
        atomic with respect to every other coroutine on this event loop:
        nothing can observe a torn mix of old/new `self._index`/`self.
        _chunk_ids`/`self._metadatas`. `built=None` means `_fetch_and_build`
        found an empty corpus; clears the index rather than leaving a stale
        one silently answering queries against a corpus that no longer
        exists (matches the pre-split behavior for this case).
        """
        if built is None:
            self._index = None
            self._chunk_ids, self._metadatas, self._removed_positions = [], [], set()
            return
        if built.journal_id is not None:
            journal = self._journals.get(built.journal_id)
            if journal is not None and journal.overflow:
                # Too many changes to replay: keep the live index (it already
                # holds all of them) and drop this build. Nothing was published.
                self._discard_journal(built.journal_id)
                raise _JournalOverflow("ANN build abandoned: journal overflow")
            # Replay whatever the off-lock catch-up has not applied yet (small).
            # Raises before any attribute below is assigned, so a failure here
            # can never publish a half-replayed index.
            self._apply_journal(built)
            self._discard_journal(built.journal_id)
        self._index = built.index
        self._chunk_ids = built.chunk_ids
        self._metadatas = built.metadatas
        self._removed_positions = built.replay.removed
        self._dim = built.dim
        metrics.increment("local_ann_index_rebuilt")

    @staticmethod
    def _normalised_float32(vectors: list[list[float]]) -> Any:
        matrix = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return matrix / norms

    @staticmethod
    def _build_index_sync(
        vectors: "list[list[float]] | Any", dim: int, phase_ms: dict[str, float] | None = None
    ) -> Any:
        """``vectors`` is either a list of python lists (converted and
        normalised here, as before) or an already-normalised float32 matrix
        produced chunk-wise by ``_fetch_and_build``."""
        convert_started = time.perf_counter()
        if isinstance(vectors, np.ndarray):
            matrix = vectors
        else:
            matrix = LocalAnnIndex._normalised_float32(vectors)
        add_started = time.perf_counter()
        index = faiss.IndexHNSWFlat(dim, _HNSW_M, faiss.METRIC_INNER_PRODUCT)
        index.hnsw.efConstruction = _HNSW_EF_CONSTRUCTION
        # OpenMP's thread-count setting is per calling thread, so it has to be
        # applied here, in the worker that runs `add`, not on the event loop.
        previous_threads = faiss.omp_get_max_threads()
        wanted = settings.local_ann_rebuild_threads
        if wanted == 0:
            wanted = max(1, (os.cpu_count() or 1) // 3)
        if wanted > 0:
            faiss.omp_set_num_threads(wanted)
        try:
            index.add(matrix)
        finally:
            faiss.omp_set_num_threads(previous_threads)
        if phase_ms is not None:
            if not isinstance(vectors, np.ndarray):
                phase_ms["convert_ms"] = (add_started - convert_started) * 1000
            phase_ms["omp_threads"] = float(wanted)
            phase_ms["hnsw_add_ms"] = (time.perf_counter() - add_started) * 1000
        return index

    # ----- persistence: snapshot, verify, atomically publish ----------------------
    #
    # Layout under ``cache_dir`` (format 2)::
    #
    #     CURRENT                      {"snapshot": "snap-<epoch>"}   (atomic pointer)
    #     snap-<epoch>/index.faiss     FAISS index bytes
    #     snap-<epoch>/meta.pkl        ids, metadata, removed positions, dim
    #     snap-<epoch>/manifest.json   sizes, CRC32s, ntotal, dim, source generation
    #
    # A snapshot is written into ``snap-<epoch>.tmp``, fsynced, verified by
    # re-reading (size + CRC32), renamed into place, and only then does CURRENT
    # flip. The previous snapshot is kept (``local_ann_keep_snapshots``), so an
    # interrupted or failed write can never leave the cache without a valid
    # index. The pre-2026-10 layout (``index.faiss`` + ``meta.pkl`` at the top
    # level) is still readable and is removed only after a new snapshot has
    # been verified and published.

    def _capture_snapshot(self) -> "_Snapshot | None":
        """Copy the live state into a `_Snapshot`. The caller must have
        exclusive access (the async lock, or a single-threaded context): FAISS
        indexes are not safe to serialise while another thread adds to them."""
        if self._index is None or faiss is None:
            return None
        return _Snapshot(
            index_bytes=faiss.serialize_index(self._index),
            chunk_ids=list(self._chunk_ids),
            metadatas=list(self._metadatas),
            removed_positions=set(self._removed_positions),
            dim=self._dim,
            ntotal=int(self._index.ntotal),
            generation=self._kb_generation.decode() if self._kb_generation else None,
        )

    @staticmethod
    def _file_size_and_crc(path: Path) -> tuple[int, int]:
        crc = 0
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(_CRC_CHUNK_BYTES):
                crc = zlib.crc32(chunk, crc)
                size += len(chunk)
        return size, crc

    @staticmethod
    def _fsync_dir(path: Path) -> None:
        # Directory fsync is a POSIX durability nicety; Windows cannot open a
        # directory this way, and os.replace is atomic there regardless.
        if os.name == "nt":
            return
        with contextlib.suppress(OSError):
            fd = os.open(str(path), os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)

    def _write_snapshot(self, snap: "_Snapshot") -> Path | None:
        """Write, verify and atomically publish ``snap``. Returns the published
        snapshot directory, or None if anything failed -- in which case the
        previously published snapshot is untouched and the temp files are gone."""
        with self._write_lock:
            phase: dict[str, float] = {}
            clock = time.perf_counter()

            def lap(label: str) -> None:
                nonlocal clock
                now = time.perf_counter()
                phase[label] = round((now - clock) * 1000, 1)
                clock = now

            epoch = f"{time.time_ns():020d}-{uuid.uuid4().hex[:8]}"
            name = f"snap-{epoch}"
            final = self.cache_dir / name
            tmp = self.cache_dir / f"{name}.tmp"
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp.mkdir()
                view = memoryview(snap.index_bytes).cast("B")
                expected_index_crc = zlib.crc32(view)
                index_path = tmp / "index.faiss"
                with index_path.open("wb") as handle:
                    step = 64 * 1024 * 1024
                    for offset in range(0, len(view), step):
                        handle.write(view[offset : offset + step])
                    handle.flush()
                    lap("index_write_ms")
                    os.fsync(handle.fileno())
                lap("index_fsync_ms")
                meta_path = tmp / "meta.pkl"
                with meta_path.open("wb") as handle:
                    pickle.dump(
                        {
                            "chunk_ids": snap.chunk_ids,
                            "metadatas": snap.metadatas,
                            "removed_positions": snap.removed_positions,
                            "dim": snap.dim,
                        },
                        handle,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
                    lap("meta_pickle_ms")
                    handle.flush()
                    os.fsync(handle.fileno())
                lap("meta_fsync_ms")
                # Verify what actually reached the file before publishing it.
                index_size, index_crc = self._file_size_and_crc(index_path)
                if index_size != len(view) or index_crc != expected_index_crc:
                    raise OSError(
                        f"index.faiss verification failed (size {index_size}/{len(view)}, "
                        f"crc {index_crc}/{expected_index_crc})"
                    )
                meta_size, meta_crc = self._file_size_and_crc(meta_path)
                lap("verify_crc_ms")
                manifest = {
                    "format": _SNAPSHOT_FORMAT,
                    "snapshot": name,
                    "created_at": time.time(),
                    "generation": snap.generation,
                    "dim": snap.dim,
                    "ntotal": snap.ntotal,
                    "n_ids": len(snap.chunk_ids),
                    "index": {"size": index_size, "crc32": index_crc},
                    "meta": {"size": meta_size, "crc32": meta_crc},
                }
                with (tmp / "manifest.json").open("w", encoding="utf-8") as manifest_handle:
                    json.dump(manifest, manifest_handle)
                    manifest_handle.flush()
                    os.fsync(manifest_handle.fileno())
                self._fsync_dir(tmp)
                os.replace(tmp, final)  # atomic: the snapshot appears complete or not at all
                pointer_tmp = self.cache_dir / "CURRENT.tmp"
                with pointer_tmp.open("w", encoding="utf-8") as pointer_handle:
                    json.dump({"snapshot": name}, pointer_handle)
                    pointer_handle.flush()
                    os.fsync(pointer_handle.fileno())
                os.replace(pointer_tmp, self.cache_dir / "CURRENT")  # atomic pointer flip
                self._fsync_dir(self.cache_dir)
                lap("publish_ms")
            except Exception as exc:  # noqa: BLE001 - any failure must leave the previous snapshot intact
                log.warning("local_ann_index_persist_failed", error=str(exc))
                metrics.increment("local_ann_persist_failed")
                shutil.rmtree(tmp, ignore_errors=True)
                with contextlib.suppress(OSError):
                    (self.cache_dir / "CURRENT.tmp").unlink(missing_ok=True)
                return None
            self._prune_cache_dir(keep_name=name)
            lap("prune_ms")
            log.info(
                "local_ann_snapshot_written",
                ntotal=snap.ntotal,
                index_mb=round(len(view) / 2**20, 1),
                **phase,
            )
            return final

    def _prune_cache_dir(self, keep_name: str) -> None:
        """After a successful publish: drop abandoned temp files/dirs (the
        write lock is held, so none can be in flight in this process), snapshots
        beyond ``local_ann_keep_snapshots``, and the superseded legacy layout."""
        try:
            keep = max(1, settings.local_ann_keep_snapshots)
            snapshots = sorted(
                (d for d in self.cache_dir.glob("snap-*") if d.is_dir() and d.suffix != ".tmp"),
                key=lambda d: d.name,
            )
            for stale in snapshots[:-keep]:
                if stale.name != keep_name:
                    shutil.rmtree(stale, ignore_errors=True)
            for leftover in self.cache_dir.glob("*.tmp"):
                if leftover.is_dir():
                    shutil.rmtree(leftover, ignore_errors=True)
                else:
                    with contextlib.suppress(OSError):
                        leftover.unlink()
            for legacy in ("index.faiss", "meta.pkl"):
                with contextlib.suppress(OSError):
                    (self.cache_dir / legacy).unlink(missing_ok=True)
        except OSError as exc:  # pruning is housekeeping; never fail a publish over it
            log.warning("local_ann_index_prune_failed", error=str(exc))

    def _save_to_disk(self) -> None:
        """Synchronous capture + publish, for scripts and tests that own the
        index exclusively. Live code uses ``_persist_barrier``/``_schedule_
        persist``, which capture under the async lock."""
        snapshot = self._capture_snapshot()
        if snapshot is not None:
            self._write_snapshot(snapshot)

    async def _persist_once(self) -> int:
        async with self._lock:
            seq = self._mutation_seq
            snapshot = await asyncio.to_thread(self._capture_snapshot)
        if snapshot is None:
            self._persisted_seq = max(self._persisted_seq, seq)
            return seq
        published = await asyncio.to_thread(self._write_snapshot, snapshot)
        if published is not None:
            self._persisted_seq = max(self._persisted_seq, seq)
        return seq

    async def _persist_loop(self) -> None:
        while True:
            try:
                await self._persist_once()
            except Exception as exc:  # noqa: BLE001 - persistence must never take the process down
                log.warning("local_ann_persist_loop_failed", error=str(exc))
            if not self._deferred_dirty:
                return
            self._deferred_dirty = False
            await asyncio.sleep(settings.local_ann_persist_min_interval_seconds)

    def _ensure_persist_task(self) -> "asyncio.Task[None]":
        if self._persist_task is None or self._persist_task.done():
            self._persist_task = asyncio.ensure_future(self._persist_loop())
        return self._persist_task

    def _schedule_persist(self) -> None:
        """Fire-and-forget: persist soon, coalescing bursts (at most one write
        per ``local_ann_persist_min_interval_seconds`` while changes keep
        arriving)."""
        self._mutation_seq += 1
        if self._persist_task is not None and not self._persist_task.done():
            self._deferred_dirty = True
        else:
            self._ensure_persist_task()

    async def _persist_after_mutation(self) -> None:
        """Default: wait until the change is durable (the pre-existing contract:
        once the hook returns, a crash cannot lose it). With
        ``local_ann_persist_wait=False`` the write is deferred and coalesced
        instead -- faster ingestion, but a crash can lose up to one write
        interval of incremental changes (an orderly shutdown flushes them)."""
        if settings.local_ann_persist_wait:
            await self._persist_barrier()
        else:
            self._schedule_persist()

    async def _persist_barrier(self) -> None:
        """Return once a snapshot that includes the caller's change is on disk.
        Concurrent callers share one write; a failed write is not retried in a
        loop (the previous snapshot stays valid and the failure is logged)."""
        self._mutation_seq += 1
        target = self._mutation_seq
        for _ in range(2):
            if self._persisted_seq >= target:
                return
            await asyncio.shield(self._ensure_persist_task())

    async def flush_persistence(self, timeout_s: float = 60.0) -> None:
        """Shutdown hook: finish an in-flight write and persist anything still
        pending. Bounded so a stuck disk cannot hang shutdown."""
        try:
            async with asyncio.timeout(timeout_s):
                if self._persist_task is not None and not self._persist_task.done():
                    await asyncio.shield(self._persist_task)
                if self._persisted_seq < self._mutation_seq:
                    await self._persist_barrier()
        except TimeoutError:
            log.warning("local_ann_flush_timed_out", timeout_s=timeout_s)

    def _load_from_disk(self) -> bool:
        """Load the newest snapshot that verifies, falling back to older
        snapshots and then the legacy layout. Any problem (missing, truncated,
        CRC mismatch, ids/vectors out of sync) skips to the next candidate; if
        none is usable the caller rebuilds from Mongo."""
        if faiss is None:
            return False
        for kind, location in self._load_candidates():
            try:
                loaded = (
                    self._read_snapshot_dir(location)
                    if kind == "snapshot"
                    else self._read_legacy_layout()
                )
            except Exception as exc:  # noqa: BLE001 - a bad candidate is skipped, never fatal
                log.warning("local_ann_index_load_failed", candidate=str(location), error=str(exc))
                metrics.increment("local_ann_load_candidate_rejected")
                continue
            if loaded is None:
                continue
            index, payload, generation = loaded
            self._index = index
            self._chunk_ids = payload["chunk_ids"]
            self._metadatas = payload["metadatas"]
            self._removed_positions = payload.get("removed_positions", set())
            self._dim = payload.get("dim", settings.embedding_dimensions)
            self._disk_generation = generation.encode() if generation else None
            return True
        return False

    def _load_candidates(self) -> list[tuple[str, Path]]:
        candidates: list[tuple[str, Path]] = []
        seen: set[str] = set()
        pointer = self.cache_dir / "CURRENT"
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            name = json.loads(pointer.read_text(encoding="utf-8"))["snapshot"]
            candidates.append(("snapshot", self.cache_dir / name))
            seen.add(name)
        if self.cache_dir.is_dir():
            for directory in sorted(
                self.cache_dir.glob("snap-*"), key=lambda d: d.name, reverse=True
            ):
                if directory.is_dir() and directory.suffix != ".tmp" and directory.name not in seen:
                    candidates.append(("snapshot", directory))
        if (self.cache_dir / "index.faiss").exists() and (self.cache_dir / "meta.pkl").exists():
            candidates.append(("legacy", self.cache_dir))
        return candidates

    def _read_snapshot_dir(self, directory: Path) -> tuple[Any, dict[str, Any], str | None] | None:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format") != _SNAPSHOT_FORMAT:
            raise ValueError(f"unsupported snapshot format {manifest.get('format')!r}")
        index_path, meta_path = directory / "index.faiss", directory / "meta.pkl"
        for path, key in ((index_path, "index"), (meta_path, "meta")):
            if path.stat().st_size != manifest[key]["size"]:
                raise ValueError(f"{path.name} size does not match its manifest (truncated?)")
            if settings.local_ann_verify_crc_on_load:
                _, crc = self._file_size_and_crc(path)
                if crc != manifest[key]["crc32"]:
                    raise ValueError(f"{path.name} CRC32 does not match its manifest")
        index = faiss.read_index(str(index_path))
        with meta_path.open("rb") as handle:
            payload = pickle.load(handle)
        self._validate_pair(index, payload, expected_ntotal=manifest["ntotal"])
        return index, payload, manifest.get("generation")

    def _read_legacy_layout(self) -> tuple[Any, dict[str, Any], str | None] | None:
        index = faiss.read_index(str(self.cache_dir / "index.faiss"))
        with (self.cache_dir / "meta.pkl").open("rb") as handle:
            payload = pickle.load(handle)
        self._validate_pair(index, payload, expected_ntotal=None)
        return index, payload, None  # the legacy format never recorded a generation

    @staticmethod
    def _validate_pair(index: Any, payload: dict[str, Any], expected_ntotal: int | None) -> None:
        """Vectors, ids and metadata must line up one-to-one, or a search would
        index past the arrays (or attribute a vector to the wrong chunk)."""
        n_ids, n_meta = len(payload["chunk_ids"]), len(payload["metadatas"])
        if not (index.ntotal == n_ids == n_meta):
            raise ValueError(
                f"index/metadata out of sync: ntotal={index.ntotal} ids={n_ids} metadatas={n_meta}"
            )
        if expected_ntotal is not None and index.ntotal != expected_ntotal:
            raise ValueError("index ntotal does not match its manifest")
        dim = payload.get("dim", index.d)
        if int(index.d) != int(dim):
            raise ValueError(f"index dimension {index.d} does not match recorded dimension {dim}")


local_ann_index = LocalAnnIndex()
