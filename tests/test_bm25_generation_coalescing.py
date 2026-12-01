"""BM25 generation refresh under a burst of `kb-generation` bumps.

Batch ingestion bumps once per document. Queued requests each held the
generation they saw BEFORE waiting on the refresh lock and compared it with
`!=`, so every follower rebuilt again (a 4-24s blocking rebuild each, 5-6 in a
row in the measured burst) and could relabel the index with an OLDER value.
Now a follower skips when the published index already covers its generation,
and a rebuild is labelled with the newest generation read under the lock.
Consistency is unchanged: the label is read before the fetch starts.
"""

from __future__ import annotations

import asyncio
import pathlib
from types import SimpleNamespace

import pytest

from app.rag.bm25_index import BM25Index


class _Redis:
    def __init__(self, generation: int = 1) -> None:
        self.generation = generation
        self.fail_after: int | None = None
        self.reads = 0

    async def get(self, _key: str) -> bytes:
        self.reads += 1
        if self.fail_after is not None and self.reads > self.fail_after:
            raise ConnectionError("redis down")
        return str(self.generation).encode()


@pytest.fixture
def harness(monkeypatch):
    import app.cache.redis_client as redis_module

    redis = _Redis()
    monkeypatch.setattr(redis_module, "redis_client", SimpleNamespace(client=redis))
    index = BM25Index(cache_path=pathlib.Path("storage") / "_test_bm25_coalesce.pkl")
    index.rebuild_labels: list[bytes] = []
    state = {"rebuilds": 0, "seconds": 0.3}

    async def fake_rebuild(persist_in_background: bool = False) -> int:
        state["rebuilds"] += 1
        await asyncio.sleep(state["seconds"])
        index._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
        return 1

    monkeypatch.setattr(index, "_rebuild_from_mongo", fake_rebuild)
    return SimpleNamespace(index=index, redis=redis, state=state)


async def test_queued_callers_with_rising_generations_coalesce_into_one_rebuild(
    harness, monkeypatch
) -> None:
    """Deterministic (no timing): 8 callers each observe a DIFFERENT, rising
    generation before any of them holds the lock. The old `!=` logic rebuilt
    once per caller (8); the leader now re-reads the newest generation under
    the lock, publishes it, and every follower is covered."""
    import app.cache.redis_client as redis_module

    index = harness.index
    counter = {"n": 0}
    first_reads_done = asyncio.Event()
    pending_first_reads = {"n": 8}

    class _RisingRedis:
        async def get(self, _key: str) -> bytes:
            counter["n"] += 1
            value = counter["n"]  # every read sees a newer generation
            await asyncio.sleep(0)  # let all callers finish their first read first
            if value <= 8:
                pending_first_reads["n"] -= 1
                if pending_first_reads["n"] == 0:
                    first_reads_done.set()
                await first_reads_done.wait()
            return str(value).encode()

    monkeypatch.setattr(redis_module, "redis_client", SimpleNamespace(client=_RisingRedis()))
    await asyncio.gather(*(index.ensure_current_generation() for _ in range(8)))

    assert harness.state["rebuilds"] == 1
    # The leader's under-lock re-read (the 9th read) covers every observed value.
    assert index._kb_generation == b"9"


async def test_published_label_never_moves_backwards_across_overlapping_refreshes(harness) -> None:
    index, redis = harness.index, harness.redis
    seen: list[int] = []

    async def caller(delay: float) -> None:
        await asyncio.sleep(delay)
        await index.ensure_current_generation()
        seen.append(int(index._kb_generation))

    async def bumps() -> None:
        for _ in range(6):
            await asyncio.sleep(0.1)
            redis.generation += 1

    await asyncio.gather(bumps(), *(caller(0.08 * i) for i in range(1, 8)))
    assert seen == sorted(seen)
    assert harness.state["rebuilds"] < 7  # strictly fewer than one per caller


async def test_follower_with_an_older_generation_does_not_rebuild_or_relabel(harness) -> None:
    index, redis = harness.index, harness.redis
    index._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
    index._kb_generation = b"7"
    redis.generation = 5  # a follower that read 5 before a leader published 7
    await index.ensure_current_generation()
    assert harness.state["rebuilds"] == 0
    assert index._kb_generation == b"7"


async def test_newer_generation_still_forces_a_rebuild(harness) -> None:
    index, redis = harness.index, harness.redis
    index._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
    index._kb_generation = b"3"
    redis.generation = 4
    await index.ensure_current_generation()
    assert harness.state["rebuilds"] == 1
    assert index._kb_generation == b"4"


async def test_rebuild_is_labelled_with_the_generation_read_under_the_lock(harness) -> None:
    index, redis = harness.index, harness.redis
    index._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
    index._kb_generation = b"1"
    redis.generation = 2

    leader_started = asyncio.Event()
    original = index._rebuild_from_mongo

    async def slow(persist_in_background: bool = False) -> int:
        leader_started.set()
        return await original(persist_in_background)

    index._rebuild_from_mongo = slow  # type: ignore[method-assign]
    hold = asyncio.ensure_future(index._lock.acquire())  # simulate someone else rebuilding
    await hold
    follower = asyncio.ensure_future(index.ensure_current_generation())
    await asyncio.sleep(0.1)  # follower has observed generation 2 and is queued
    redis.generation = 6  # more bumps while it waits
    index._lock.release()
    await asyncio.wait_for(follower, timeout=3.0)
    assert index._kb_generation == b"6"  # labelled with the newest, read before the fetch


async def test_redis_failure_under_the_lock_falls_back_to_the_observed_generation(harness) -> None:
    index, redis = harness.index, harness.redis
    index._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
    index._kb_generation = b"1"
    redis.generation = 3
    redis.fail_after = 1  # the first read (before the lock) succeeds, the re-read fails
    await index.ensure_current_generation()
    assert index._kb_generation == b"3"
    assert harness.state["rebuilds"] == 1


async def test_failed_rebuild_does_not_advance_the_label(harness, monkeypatch) -> None:
    index, redis = harness.index, harness.redis
    index._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
    index._kb_generation = b"1"
    redis.generation = 2

    async def broken(persist_in_background: bool = False) -> int:
        raise RuntimeError("mongo down")

    monkeypatch.setattr(index, "_rebuild_from_mongo", broken)
    with pytest.raises(RuntimeError):
        await index.ensure_current_generation()
    assert (
        index._kb_generation == b"1"
    )  # not marked current: stale metadata is never served as fresh


def test_non_integer_generation_falls_back_to_equality() -> None:
    index = BM25Index(cache_path=pathlib.Path("storage") / "_test_bm25_nonint.pkl")
    index._kb_generation = b"abc"
    assert index._published_covers(b"abc") is True
    assert index._published_covers(b"abd") is False


async def test_burst_during_a_rebuild_costs_exactly_one_more_rebuild_which_is_the_minimum(
    harness,
) -> None:
    """Why an 8-bump ingestion burst shows 3 BM25 rebuilds in the logs: one is
    the process's cold-start build, and the burst itself costs exactly TWO.

    A rebuild that began before the last bump cannot contain it, and serving a
    snapshot older than the newest bump is exactly the stale-metadata hazard
    (approval status, effective dates) this index must never create. So with
    bumps landing while a rebuild is running, one follow-up rebuild after the
    final bump is unavoidable and sufficient: every request queued behind the
    first rebuild is covered by it.
    """
    index, redis = harness.index, harness.redis
    harness.state["seconds"] = 0.0

    # Cold start: generation 1.
    await index.ensure_current_generation()
    assert harness.state["rebuilds"] == 1 and index._kb_generation == b"1"

    gate = asyncio.Event()
    started = asyncio.Event()
    original = index._rebuild_from_mongo

    async def gated_rebuild(persist_in_background: bool = False) -> int:
        if harness.state["rebuilds"] >= 1:  # gate every rebuild after the cold start
            harness.state["rebuilds"] += 1
            started.set()
            await gate.wait()
            index._set_corpus(["a"], ["alpha"], [{"document_status": "active"}])
            return 1
        return await original(persist_in_background)

    index._rebuild_from_mongo = gated_rebuild  # type: ignore[method-assign]

    redis.generation = 2
    leader = asyncio.ensure_future(index.ensure_current_generation())
    await asyncio.wait_for(started.wait(), timeout=3.0)

    followers = []
    for new_generation in range(3, 10):  # seven more bumps while the leader rebuilds
        redis.generation = new_generation
        followers.append(asyncio.ensure_future(index.ensure_current_generation()))
        await asyncio.sleep(0)
    await asyncio.sleep(0.05)  # every follower has read its generation and queued on the lock

    gate.set()
    await asyncio.wait_for(asyncio.gather(leader, *followers), timeout=5.0)

    # cold start (1) + leader (2) + ONE follow-up that covers generations 3..9.
    assert harness.state["rebuilds"] == 3
    assert index._kb_generation == b"9"
