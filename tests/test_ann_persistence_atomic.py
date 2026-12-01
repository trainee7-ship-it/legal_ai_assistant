"""Atomic, verified, recoverable persistence of the ANN index.

The old writer called ``faiss.write_index`` on ``index.faiss`` and then
pickled ``meta.pkl`` IN PLACE, from a worker thread, with no lock against the
event loop mutating the index and no coordination between concurrent writers.
An interrupted or overlapping write left a truncated/mismatched pair that the
loader accepted silently (ids shorter than the vectors -> IndexError at query
time), and metadata-only changes (superseded status) could be lost or half
saved. These tests pin the replacement protocol.
"""

from __future__ import annotations

import asyncio
import json
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

from app.rag import local_ann_index as ann_module
from app.rag.local_ann_index import LocalAnnIndex
from app.rag.types import DocumentChunk

faiss = pytest.importorskip("faiss")

DIM = 8


def _vec(axis: int) -> list[float]:
    v = [0.0] * DIM
    v[axis % DIM] = 1.0
    return v


META = {"document_status": "active", "owner_session_id": None}


def _index(cache_dir: Path, n: int = 4, generation: bytes | None = b"5") -> LocalAnnIndex:
    index = LocalAnnIndex(cache_dir=cache_dir)
    matrix = np.asarray([_vec(i) for i in range(n)], dtype=np.float32)
    built = faiss.IndexHNSWFlat(DIM, 16, faiss.METRIC_INNER_PRODUCT)
    built.add(matrix)
    index._index = built
    index._chunk_ids = [f"c{i}" for i in range(n)]
    index._metadatas = [dict(META) for _ in range(n)]
    index._dim = DIM
    index._kb_generation = generation
    return index


def _chunk(chunk_id: str, axis: int) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id, document_id="d", text="t", embedding=_vec(axis), metadata=dict(META)
    )


def _current(cache_dir: Path) -> str:
    return json.loads((cache_dir / "CURRENT").read_text(encoding="utf-8"))["snapshot"]


def _snapshots(cache_dir: Path) -> list[Path]:
    return sorted(d for d in cache_dir.glob("snap-*") if d.suffix != ".tmp")


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(ann_module.settings, "embedding_dimensions", DIM)
    monkeypatch.setattr(ann_module.settings, "local_ann_keep_snapshots", 2)
    monkeypatch.setattr(ann_module.settings, "local_ann_persist_min_interval_seconds", 0.05)
    monkeypatch.setattr(ann_module.settings, "local_ann_verify_crc_on_load", True)


def test_round_trip_restores_ids_vectors_removals_and_source_generation(tmp_path: Path) -> None:
    index = _index(tmp_path)
    index._removed_positions = {2}
    index._save_to_disk()

    manifest = json.loads((tmp_path / _current(tmp_path) / "manifest.json").read_text())
    assert manifest["generation"] == "5" and manifest["ntotal"] == 4 and manifest["dim"] == DIM

    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk() is True
    assert restored._chunk_ids == ["c0", "c1", "c2", "c3"]
    assert restored._removed_positions == {2}
    assert restored._index.ntotal == 4 and restored._dim == DIM
    assert restored._disk_generation == b"5"
    results = asyncio.run(restored.search(_vec(1), 2, {}))
    assert results and results[0].chunk_id == "c1"


def test_interrupted_write_leaves_the_previous_snapshot_valid_and_no_temp_files(
    tmp_path: Path, monkeypatch
) -> None:
    index = _index(tmp_path, generation=b"1")
    index._save_to_disk()
    first = _current(tmp_path)

    index._kb_generation = b"2"
    real_replace = os.replace

    def crash_publishing_the_snapshot(src, dst, *a, **k):
        if str(dst).endswith(("CURRENT",)) or Path(dst).name.startswith("snap-"):
            raise OSError("disk pulled")
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(ann_module.os, "replace", crash_publishing_the_snapshot)
    index._save_to_disk()  # must swallow the failure and keep the old snapshot
    monkeypatch.undo()

    assert _current(tmp_path) == first
    assert not list(tmp_path.glob("*.tmp"))
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk() and restored._disk_generation == b"1"


def test_failure_after_publishing_the_directory_but_before_the_pointer_keeps_old_current(
    tmp_path: Path, monkeypatch
) -> None:
    index = _index(tmp_path, generation=b"1")
    index._save_to_disk()
    first = _current(tmp_path)

    index._kb_generation = b"2"
    real_replace = os.replace

    def crash_on_pointer(src, dst, *a, **k):
        if Path(dst).name == "CURRENT":
            raise OSError("crash between rename and pointer flip")
        return real_replace(src, dst, *a, **k)

    monkeypatch.setattr(ann_module.os, "replace", crash_on_pointer)
    index._save_to_disk()
    monkeypatch.undo()

    assert _current(tmp_path) == first  # readers keep the verified snapshot
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk() and restored._disk_generation == b"1"


def test_exception_while_pickling_metadata_publishes_nothing_and_cleans_up(
    tmp_path: Path, monkeypatch
) -> None:
    index = _index(tmp_path, generation=b"1")
    index._save_to_disk()
    first = _current(tmp_path)

    def exploding_pickle(*_a, **_k):
        raise MemoryError("out of memory while pickling metadata")

    monkeypatch.setattr(ann_module.pickle, "dump", exploding_pickle)
    assert index._write_snapshot(index._capture_snapshot()) is None
    monkeypatch.undo()

    assert _current(tmp_path) == first  # still the verified snapshot
    assert not list(tmp_path.glob("*.tmp"))  # half-written temp dir removed
    index._save_to_disk()  # a later healthy save publishes normally
    assert _current(tmp_path) != first


def test_verification_catches_a_short_write_before_publication(tmp_path: Path, monkeypatch) -> None:
    index = _index(tmp_path, generation=b"1")
    index._save_to_disk()
    first = _current(tmp_path)

    real = LocalAnnIndex._file_size_and_crc

    def short_read(path: Path):
        size, crc = real(path)
        return (size - 1, crc) if path.name == "index.faiss" else (size, crc)

    monkeypatch.setattr(LocalAnnIndex, "_file_size_and_crc", staticmethod(short_read))
    index._kb_generation = b"2"
    index._save_to_disk()
    monkeypatch.undo()

    assert _current(tmp_path) == first
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize(
    "damage",
    [
        "truncate_index",
        "flip_byte_in_index",
        "truncate_meta",
        "delete_manifest",
        "bad_manifest_json",
        "zero_byte_index",
    ],
)
def test_a_damaged_current_snapshot_falls_back_to_the_previous_one(
    tmp_path: Path, damage: str
) -> None:
    index = _index(tmp_path, generation=b"1")
    index._save_to_disk()
    index._kb_generation = b"2"
    index._save_to_disk()
    newest = tmp_path / _current(tmp_path)
    assert len(_snapshots(tmp_path)) == 2

    index_file, meta_file = newest / "index.faiss", newest / "meta.pkl"
    if damage == "truncate_index":
        index_file.write_bytes(index_file.read_bytes()[:-100])
    elif damage == "flip_byte_in_index":
        data = bytearray(index_file.read_bytes())
        data[len(data) // 2] ^= 0xFF
        index_file.write_bytes(bytes(data))
    elif damage == "truncate_meta":
        meta_file.write_bytes(meta_file.read_bytes()[:10])
    elif damage == "delete_manifest":
        (newest / "manifest.json").unlink()
    elif damage == "bad_manifest_json":
        (newest / "manifest.json").write_text("{not json", encoding="utf-8")
    elif damage == "zero_byte_index":
        index_file.write_bytes(b"")

    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk() is True
    assert restored._disk_generation == b"1"  # the older, verified snapshot
    assert restored._index.ntotal == len(restored._chunk_ids) == 4


def test_garbage_pointer_is_ignored_and_the_newest_valid_snapshot_is_used(tmp_path: Path) -> None:
    index = _index(tmp_path)
    index._save_to_disk()
    (tmp_path / "CURRENT").write_text("\x00garbage", encoding="utf-8")
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk() is True


def test_no_usable_candidate_means_no_index_so_the_caller_rebuilds(tmp_path: Path) -> None:
    index = _index(tmp_path)
    index._save_to_disk()
    for snap in _snapshots(tmp_path):
        (snap / "index.faiss").write_bytes(b"junk")
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk() is False
    assert restored._index is None and restored._chunk_ids == []


def test_a_pair_whose_ids_do_not_match_the_vectors_is_rejected(tmp_path: Path) -> None:
    """Legacy layout written by an interrupted old-style save: ids shorter than the vectors."""
    index = _index(tmp_path, n=4)
    faiss.write_index(index._index, str(tmp_path / "index.faiss"))
    with (tmp_path / "meta.pkl").open("wb") as handle:
        pickle.dump(
            {
                "chunk_ids": ["c0", "c1"],
                "metadatas": [dict(META)] * 2,
                "removed_positions": set(),
                "dim": DIM,
            },
            handle,
        )
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk() is False


def test_legacy_layout_still_loads_and_is_replaced_only_after_a_verified_publish(
    tmp_path: Path,
) -> None:
    index = _index(tmp_path, n=4)
    faiss.write_index(index._index, str(tmp_path / "index.faiss"))
    with (tmp_path / "meta.pkl").open("wb") as handle:
        pickle.dump(
            {
                "chunk_ids": index._chunk_ids,
                "metadatas": index._metadatas,
                "removed_positions": set(),
                "dim": DIM,
            },
            handle,
        )
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk() is True and restored._disk_generation is None
    assert (tmp_path / "index.faiss").exists()  # nothing deleted by merely loading

    restored._save_to_disk()
    assert (tmp_path / _current(tmp_path) / "manifest.json").exists()
    assert not (tmp_path / "index.faiss").exists() and not (tmp_path / "meta.pkl").exists()
    again = LocalAnnIndex(cache_dir=tmp_path)
    assert again._load_from_disk() is True


def test_failed_publish_never_deletes_the_legacy_index(tmp_path: Path, monkeypatch) -> None:
    index = _index(tmp_path, n=3)
    faiss.write_index(index._index, str(tmp_path / "index.faiss"))
    with (tmp_path / "meta.pkl").open("wb") as handle:
        pickle.dump(
            {
                "chunk_ids": index._chunk_ids,
                "metadatas": index._metadatas,
                "removed_positions": set(),
                "dim": DIM,
            },
            handle,
        )

    def boom(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(ann_module.os, "replace", boom)
    index._save_to_disk()
    monkeypatch.undo()
    assert (tmp_path / "index.faiss").exists() and (tmp_path / "meta.pkl").exists()
    assert LocalAnnIndex(cache_dir=tmp_path)._load_from_disk() is True


def test_abandoned_temp_files_are_cleaned_and_old_snapshots_pruned(tmp_path: Path) -> None:
    index = _index(tmp_path)
    (tmp_path / "snap-00000000000000000001-deadbeef.tmp").mkdir()
    (tmp_path / "snap-00000000000000000001-deadbeef.tmp" / "index.faiss").write_bytes(b"half")
    (tmp_path / "CURRENT.tmp").write_text("{}", encoding="utf-8")
    for generation in (b"1", b"2", b"3", b"4"):
        index._kb_generation = generation
        index._save_to_disk()
    assert not list(tmp_path.glob("*.tmp"))
    assert len(_snapshots(tmp_path)) == 2
    assert LocalAnnIndex(cache_dir=tmp_path)._load_from_disk()


async def test_concurrent_mutators_coalesce_writes_and_the_final_snapshot_has_every_change(
    tmp_path: Path, monkeypatch
) -> None:
    index = _index(tmp_path)
    writes = {"n": 0}
    real_write = LocalAnnIndex._write_snapshot

    def counting_write(self, snap):
        writes["n"] += 1
        return real_write(self, snap)

    monkeypatch.setattr(LocalAnnIndex, "_write_snapshot", counting_write)
    await asyncio.gather(*(index.add_or_update_chunks([_chunk(f"u{i}", i + 4)]) for i in range(8)))
    await index.flush_persistence()

    assert writes["n"] < 8  # concurrent callers shared writes
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk()
    assert {f"u{i}" for i in range(8)} <= set(restored._chunk_ids)
    assert restored._index.ntotal == len(restored._chunk_ids)


async def test_a_mutator_returns_only_after_its_change_is_durable(tmp_path: Path) -> None:
    index = _index(tmp_path)
    await index.mark_document_status({"c1"}, "superseded")
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk()
    assert restored._metadatas[1]["document_status"] == "superseded"


async def test_flush_persistence_finishes_a_scheduled_write(tmp_path: Path) -> None:
    index = _index(tmp_path)
    index._schedule_persist()
    await index.flush_persistence()
    assert (tmp_path / "CURRENT").exists()
    assert LocalAnnIndex(cache_dir=tmp_path)._load_from_disk()


async def test_snapshot_is_captured_consistently_while_changes_keep_arriving(
    tmp_path: Path,
) -> None:
    index = _index(tmp_path)

    async def adder() -> None:
        for i in range(20):
            await index.add_or_update_chunks([_chunk(f"x{i}", i)])

    async def persister() -> None:
        for _ in range(5):
            await index._persist_once()

    await asyncio.gather(adder(), persister())
    await index.flush_persistence()
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk()  # _validate_pair would reject any ids/vectors skew
    assert restored._index.ntotal == len(restored._chunk_ids) == len(restored._metadatas)


async def test_stale_snapshot_generation_triggers_a_background_rebuild_on_cold_start(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    import app.cache.redis_client as redis_module

    index = _index(tmp_path, generation=b"3")
    index._save_to_disk()

    class _Redis:
        async def get(self, _key: str) -> bytes:
            return b"9"

    monkeypatch.setattr(redis_module, "redis_client", SimpleNamespace(client=_Redis()))
    restored = LocalAnnIndex(cache_dir=tmp_path)
    kicked: list[bytes] = []
    monkeypatch.setattr(restored, "_kick_off_background_rebuild", lambda g: kicked.append(g))

    assert await restored.ensure_current_generation() is True
    assert restored._kb_generation == b"3"  # labelled with what it really is
    assert kicked == [b"9"]  # and refreshed in the background


async def test_deferred_mode_returns_immediately_and_flush_makes_it_durable(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(ann_module.settings, "local_ann_persist_wait", False)
    index = _index(tmp_path)
    await index.add_or_update_chunks([_chunk("deferred-1", 5)])
    # Deferred mode: the hook returned without waiting for a durable write.
    assert index._persisted_seq < index._mutation_seq
    await index.flush_persistence()  # the shutdown hook makes it durable
    assert index._persisted_seq == index._mutation_seq
    restored = LocalAnnIndex(cache_dir=tmp_path)
    assert restored._load_from_disk()
    assert "deferred-1" in restored._chunk_ids
