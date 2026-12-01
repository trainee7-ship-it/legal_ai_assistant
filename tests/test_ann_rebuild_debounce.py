"""ANN background-rebuild scheduling under bursts of `kb-generation` bumps.

Batch ingestion bumps the generation once per document. The scheduler was
single-flight but restarted a full 50-100s rebuild as soon as the previous one
ended, so a long burst kept one running continuously. These tests pin the
quiet-period debounce: one rebuild per burst, labelled with the newest
generation, bounded deferral, no partial publication, clean failure/shutdown.
"""

from __future__ import annotations

import asyncio
import pathlib
import time

import pytest

from app.rag import bm25_index as bm25_module
from app.rag.bm25_index import BM25Index
from app.rag.local_ann_index import LocalAnnIndex


@pytest.fixture
def ann(monkeypatch, tmp_path):
    # An unloaded BM25 singleton: nothing to wait for (isolates the ANN scheduler).
    monkeypatch.setattr(
        bm25_module,
        "bm25_index",
        BM25Index(cache_path=pathlib.Path("storage") / "_test_deb_bm25.pkl"),
    )
    index = LocalAnnIndex(cache_dir=tmp_path / "ann")
    index.builds: list[tuple[float, bytes | None]] = []  # (monotonic start, label at start)
    state = {"generation": 2, "fail": False}
    index._state = state

    async def read_generation() -> bytes | None:
        return str(state["generation"]).encode()

    async def fake_fetch_and_build():
        index.builds.append((time.monotonic(), index._kb_generation))
        await asyncio.sleep(0.05)
        if state["fail"]:
            raise RuntimeError("mongo down")

    monkeypatch.setattr(index, "_read_generation", read_generation)
    monkeypatch.setattr(index, "_fetch_and_build", fake_fetch_and_build)
    return index


def _settings(monkeypatch, quiet: float, max_defer: float) -> None:
    from app.rag import local_ann_index as module

    monkeypatch.setattr(module.settings, "local_ann_rebuild_quiet_seconds", quiet)
    monkeypatch.setattr(module.settings, "local_ann_rebuild_max_defer_seconds", max_defer)


async def _bump_over_time(state: dict, schedule: list[tuple[float, int]]) -> None:
    start = time.monotonic()
    for at, generation in schedule:
        await asyncio.sleep(max(0.0, at - (time.monotonic() - start)))
        state["generation"] = generation


async def test_burst_of_bumps_produces_one_rebuild_labelled_with_the_newest_generation(
    ann, monkeypatch
) -> None:
    _settings(monkeypatch, quiet=0.6, max_defer=5.0)
    started = time.monotonic()
    ann._kick_off_background_rebuild(b"2")
    ann._kick_off_background_rebuild(b"2")  # duplicate kick: single flight
    await _bump_over_time(ann._state, [(0.2, 3), (0.5, 4), (0.8, 5)])
    await asyncio.wait_for(ann._background_rebuild_task, timeout=5.0)

    assert len(ann.builds) == 1
    assert ann._kb_generation == b"5"
    # Build began only after the generation had been quiet for >= 0.6s.
    assert ann.builds[0][0] - started >= 0.8 + 0.6 - 0.15


async def test_deferral_is_bounded_when_bumps_never_stop(ann, monkeypatch) -> None:
    _settings(monkeypatch, quiet=1.0, max_defer=1.5)
    started = time.monotonic()
    ann._kick_off_background_rebuild(b"2")
    stream = asyncio.ensure_future(
        _bump_over_time(ann._state, [(0.2 * i, 2 + i) for i in range(1, 30)])
    )
    await asyncio.wait_for(ann._background_rebuild_task, timeout=6.0)
    stream.cancel()
    assert len(ann.builds) == 1
    assert ann.builds[0][0] - started <= 1.5 + 0.8  # starved neither forever nor early
    assert ann._kb_generation != b"2"


async def test_quiet_zero_disables_the_deferral(ann, monkeypatch) -> None:
    _settings(monkeypatch, quiet=0.0, max_defer=90.0)
    started = time.monotonic()
    ann._kick_off_background_rebuild(b"2")
    await asyncio.wait_for(ann._background_rebuild_task, timeout=2.0)
    assert ann.builds[0][0] - started < 0.3


async def test_failed_rebuild_keeps_old_label_and_allows_a_retry(ann, monkeypatch) -> None:
    _settings(monkeypatch, quiet=0.2, max_defer=2.0)
    ann._kb_generation = b"1"
    ann._state["fail"] = True
    ann._kick_off_background_rebuild(b"2")
    await asyncio.wait_for(ann._background_rebuild_task, timeout=3.0)
    assert ann._kb_generation == b"1"  # not advanced: next request re-kicks

    ann._state["fail"] = False
    ann._kick_off_background_rebuild(b"2")
    await asyncio.wait_for(ann._background_rebuild_task, timeout=3.0)
    assert ann._kb_generation == b"2"
    assert len(ann.builds) == 2


async def test_cancel_during_quiet_wait_builds_nothing_and_changes_nothing(
    ann, monkeypatch
) -> None:
    _settings(monkeypatch, quiet=5.0, max_defer=30.0)
    ann._kb_generation = b"1"
    ann._kick_off_background_rebuild(b"2")
    await asyncio.sleep(0.3)
    await ann.cancel_background_rebuild()
    assert ann.builds == []
    assert ann._kb_generation == b"1"
    assert ann._background_rebuild_task is None


async def test_redis_read_failure_does_not_block_the_rebuild(ann, monkeypatch) -> None:
    _settings(monkeypatch, quiet=0.4, max_defer=3.0)

    async def broken() -> None:
        return None

    monkeypatch.setattr(ann, "_read_generation", broken)
    started = time.monotonic()
    ann._kick_off_background_rebuild(b"2")
    await asyncio.wait_for(ann._background_rebuild_task, timeout=3.0)
    assert len(ann.builds) == 1
    assert 0.3 <= ann.builds[0][0] - started < 1.5
    assert ann._kb_generation == b"2"


async def _simulate_burst(monkeypatch, tmp_path, *, quiet: float) -> tuple[LocalAnnIndex, int]:
    """Requests every 0.1s for ~4s while the generation is bumped every 0.3s
    for the first 2.4s (per-document batch ingestion). Each rebuild takes 0.5s."""
    from types import SimpleNamespace

    import app.cache.redis_client as redis_module
    from app.rag import local_ann_index as module

    class _Redis:
        generation = 1

        async def get(self, _key: str) -> bytes:
            return str(self.generation).encode()

    holder = SimpleNamespace(client=_Redis())
    monkeypatch.setattr(redis_module, "redis_client", holder)
    monkeypatch.setattr(
        bm25_module,
        "bm25_index",
        BM25Index(cache_path=pathlib.Path("storage") / "_test_deb_b2.pkl"),
    )
    monkeypatch.setattr(module.settings, "local_ann_rebuild_quiet_seconds", quiet)
    monkeypatch.setattr(module.settings, "local_ann_rebuild_max_defer_seconds", 10.0)

    index = LocalAnnIndex(cache_dir=tmp_path / "ann_burst")
    index._index = object()  # a loaded (soon stale) index, so refreshes are background rebuilds
    index._kb_generation = b"1"
    builds = 0

    async def fake_fetch_and_build():
        nonlocal builds
        builds += 1
        await asyncio.sleep(0.5)
        return module._BuiltIndex(index=object(), chunk_ids=[], metadatas=[], dim=8)

    monkeypatch.setattr(index, "_fetch_and_build", fake_fetch_and_build)
    monkeypatch.setattr(index, "_save_to_disk", lambda: None)
    monkeypatch.setattr(index, "_schedule_persist", lambda: None)

    async def bumps() -> None:
        for _ in range(8):
            await asyncio.sleep(0.3)
            holder.client.generation += 1

    bump_task = asyncio.ensure_future(bumps())
    for _ in range(40):
        await index.ensure_current_generation()
        await asyncio.sleep(0.1)
    await bump_task
    task = index._background_rebuild_task
    if task is not None:
        await asyncio.wait_for(task, timeout=8.0)
    return index, builds


async def test_burst_without_quiet_period_rebuilds_back_to_back(monkeypatch, tmp_path) -> None:
    _, builds = await _simulate_burst(monkeypatch, tmp_path, quiet=0.0)
    assert builds >= 3  # the measured problem: one rebuild chasing the next


async def test_burst_with_quiet_period_rebuilds_once_with_the_final_generation(
    monkeypatch, tmp_path
) -> None:
    index, builds = await _simulate_burst(monkeypatch, tmp_path, quiet=0.8)
    assert builds <= 2
    assert index._kb_generation == b"9"  # 1 + 8 bumps: the final published index matches
