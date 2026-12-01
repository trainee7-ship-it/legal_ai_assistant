"""The Mongo restore tool must be unable to clobber live data by accident."""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, ClassVar

import bson
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import restore_mongo_backup as restore

from app.core.config import settings


class FakeCollection:
    def __init__(self, existing: int = 0) -> None:
        self.docs: list[dict[str, Any]] = [{"_id": f"old{i}"} for i in range(existing)]
        self.dropped = False

    def count_documents(self, _filter: dict[str, Any]) -> int:
        return len(self.docs)

    def drop(self) -> None:
        self.dropped = True
        self.docs = []

    def insert_many(self, batch: list[dict[str, Any]], ordered: bool = True) -> None:
        self.docs.extend(batch)


class FakeDb:
    def __init__(self, existing: dict[str, int] | None = None) -> None:
        self.cols: dict[str, FakeCollection] = {
            name: FakeCollection(n) for name, n in (existing or {}).items()
        }

    def __getitem__(self, name: str) -> FakeCollection:
        return self.cols.setdefault(name, FakeCollection())


class FakeClient:
    instances: ClassVar[list["FakeClient"]] = []

    def __init__(self, *_a: Any, **_k: Any) -> None:
        self.dbs: dict[str, FakeDb] = {}
        self.admin = self
        FakeClient.instances.append(self)

    def command(self, _name: str) -> dict[str, int]:
        return {"ok": 1}

    def __getitem__(self, name: str) -> FakeDb:
        return self.dbs.setdefault(name, FakeDb())


def make_backup(root: Path, docs: dict[str, int]) -> Path:
    database = "legal_ai_assistant"
    (root / database).mkdir(parents=True)
    records = []
    for name, count in docs.items():
        path = root / database / f"{name}.bson"
        path.write_bytes(b"".join(bson.encode({"_id": f"{name}{i}", "n": i}) for i in range(count)))
        records.append(
            {
                "name": name,
                "documents": count,
                "file": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    (root / "manifest.json").write_text(
        json.dumps({"database": database, "collections": records}), encoding="utf-8"
    )
    return root


@pytest.fixture(autouse=True)
def fake_mongo(monkeypatch: pytest.MonkeyPatch) -> None:
    FakeClient.instances.clear()
    monkeypatch.setattr(restore, "MongoClient", FakeClient)


def run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    monkeypatch.setattr(sys, "argv", ["restore", *argv])
    return restore.main()


def test_restoring_into_the_live_database_is_refused_without_the_explicit_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backup = make_backup(tmp_path / "b", {"users": 3})
    code = run(
        monkeypatch,
        "--backup",
        str(backup),
        "--target-database",
        settings.mongodb_database,
        "--drop",
    )
    assert code == 3
    assert not FakeClient.instances  # refused before even connecting


def test_target_database_is_mandatory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backup = make_backup(tmp_path / "b", {"users": 1})
    with pytest.raises(SystemExit):
        run(monkeypatch, "--backup", str(backup))


def test_a_corrupt_backup_restores_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backup = make_backup(tmp_path / "b", {"users": 3, "chats": 2})
    (backup / "legal_ai_assistant" / "chats.bson").write_bytes(b"tampered")
    code = run(monkeypatch, "--backup", str(backup), "--target-database", "scratch")
    assert code == 4
    assert not FakeClient.instances  # verification happens before any connection/write


def test_restore_into_scratch_database_inserts_everything_and_matches_the_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backup = make_backup(tmp_path / "b", {"users": 3, "embeddings_metadata": 1203})
    assert run(monkeypatch, "--backup", str(backup), "--target-database", "scratch") == 0
    scratch = FakeClient.instances[0].dbs["scratch"]
    assert len(scratch["users"].docs) == 3
    assert len(scratch["embeddings_metadata"].docs) == 1203  # batched (500/batch)
    assert settings.mongodb_database not in FakeClient.instances[0].dbs  # live DB untouched


def test_non_empty_target_collections_are_skipped_not_merged_unless_drop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backup = make_backup(tmp_path / "b", {"users": 3})
    original = FakeClient.__init__

    def seeded(self: FakeClient, *a: Any, **k: Any) -> None:
        original(self, *a, **k)
        self.dbs["scratch"] = FakeDb({"users": 7})

    monkeypatch.setattr(FakeClient, "__init__", seeded)
    assert run(monkeypatch, "--backup", str(backup), "--target-database", "scratch") == 0
    assert len(FakeClient.instances[0].dbs["scratch"]["users"].docs) == 7  # untouched
    assert run(monkeypatch, "--backup", str(backup), "--target-database", "scratch", "--drop") == 0
    replaced = FakeClient.instances[1].dbs["scratch"]["users"]
    assert replaced.dropped is True and len(replaced.docs) == 3


def test_dry_run_writes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    backup = make_backup(tmp_path / "b", {"users": 3})
    assert (
        run(monkeypatch, "--backup", str(backup), "--target-database", "scratch", "--dry-run") == 0
    )
    assert FakeClient.instances[0].dbs["scratch"]["users"].docs == []


def test_count_mismatch_after_restore_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backup = make_backup(tmp_path / "b", {"users": 3})
    monkeypatch.setattr(
        FakeCollection,
        "insert_many",
        lambda self, batch, ordered=True: self.docs.extend(batch[:-1]),
    )
    assert run(monkeypatch, "--backup", str(backup), "--target-database", "scratch") == 2
