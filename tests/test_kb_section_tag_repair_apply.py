"""Safety properties of the one script that mutates the KB
(`scripts/kb_section_tag_repair_apply.py`), exercised against an in-memory fake
collection -- no database is touched."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "kb_section_tag_repair_apply.py"
_spec = importlib.util.spec_from_file_location("kb_section_tag_repair_apply", SCRIPT)
assert _spec and _spec.loader
apply_script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(apply_script)


class FakeCollection:
    def __init__(self, docs: dict[str, dict[str, Any]], fail_on: str | None = None) -> None:
        self.docs = docs
        self.fail_on = fail_on
        self.updates: list[tuple[dict[str, Any], dict[str, Any]]] = []

    def find_one(self, query: dict[str, Any], _projection: Any = None) -> dict[str, Any] | None:
        return self.docs.get(query["_id"])

    def update_one(self, query: dict[str, Any], update: dict[str, Any]) -> Any:
        self.updates.append((query, update))
        if query["_id"] == self.fail_on:
            raise RuntimeError("connection lost")
        doc = self.docs.get(query["_id"])
        expected = query["metadata.section_number"]
        if doc is None or doc["metadata"].get("section_number") != expected:
            return SimpleNamespace(modified_count=0)
        doc["metadata"]["section_number"] = update["$set"]["metadata.section_number"]
        return SimpleNamespace(modified_count=1)


def _docs() -> dict[str, dict[str, Any]]:
    return {
        cid: {
            "_id": cid,
            "metadata": {"section_number": old, "act_name": "A", "review_status": "approved"},
        }
        for cid, old in {"c1": "326", "c2": "103", "c3": "491"}.items()
    }


def _entries() -> list[dict[str, Any]]:
    return [
        {"chunk_id": "c1", "current_section": "326", "proposed_section": "35"},
        {"chunk_id": "c2", "current_section": "103", "proposed_section": "187"},
        {"chunk_id": "c3", "current_section": "491", "proposed_section": "481"},
    ]


class TestApplyUpdates:
    def test_each_update_sets_only_metadata_section_number_guarded_by_the_old_value(self) -> None:
        collection = FakeCollection(_docs())
        log = apply_script.apply_updates(collection, _entries())
        assert [row["status"] for row in log] == ["UPDATED"] * 3
        for query, update in collection.updates:
            assert set(query) == {"_id", "metadata.section_number"}  # compare-and-set
            assert list(update) == ["$set"] and list(update["$set"]) == ["metadata.section_number"]
        assert collection.docs["c1"]["metadata"] == {
            "section_number": "35",
            "act_name": "A",
            "review_status": "approved",
        }

    def test_a_record_changed_since_the_plan_is_a_conflict_and_not_overwritten(self) -> None:
        docs = _docs()
        docs["c2"]["metadata"]["section_number"] = "187"  # someone else already fixed it
        log = apply_script.apply_updates(FakeCollection(docs), _entries())
        assert [row["status"] for row in log] == ["UPDATED", "SKIPPED_CONFLICT", "UPDATED"]
        assert docs["c2"]["metadata"]["section_number"] == "187"

    def test_an_unexpected_database_error_stops_the_run(self) -> None:
        collection = FakeCollection(_docs(), fail_on="c2")
        log = apply_script.apply_updates(collection, _entries())
        assert [row["status"] for row in log] == ["UPDATED", "FAILED"]
        assert "connection lost" in log[1]["error"]
        assert collection.docs["c3"]["metadata"]["section_number"] == "491"  # never reached


class TestRollback:
    def _backup(self, tmp_path: Path) -> Path:
        rows = [
            {"chunk_id": "c1", "section_number": "326", "proposed_section": "35"},
            {"chunk_id": "c2", "section_number": "103", "proposed_section": "187"},
        ]
        path = tmp_path / "backup.json"
        path.write_text(json.dumps({"records": rows}), encoding="utf-8")
        return path

    def test_restores_only_records_still_holding_the_repaired_value(self, tmp_path: Path) -> None:
        docs = _docs()
        docs["c1"]["metadata"]["section_number"] = "35"
        docs["c2"]["metadata"]["section_number"] = "999"  # changed again by someone else
        report = apply_script.rollback(FakeCollection(docs), self._backup(tmp_path), execute=True)
        assert [r["status"] for r in report["records"]] == [
            "RESTORED",
            "SKIPPED_NOT_REPAIRED_VALUE",
        ]
        assert docs["c1"]["metadata"]["section_number"] == "326"
        assert docs["c2"]["metadata"]["section_number"] == "999"

    def test_without_execute_nothing_is_written(self, tmp_path: Path) -> None:
        docs = _docs()
        docs["c1"]["metadata"]["section_number"] = "35"
        collection = FakeCollection(docs)
        report = apply_script.rollback(collection, self._backup(tmp_path), execute=False)
        assert report["records"][0]["status"] == "WOULD_RESTORE"
        assert collection.updates == []


class TestFingerprints:
    class _Snap:
        def __init__(self, docs: list[dict[str, Any]]) -> None:
            self.docs = docs

        def find(self, _query: dict[str, Any]) -> list[dict[str, Any]]:
            return [dict(d) for d in self.docs]

    def test_snapshot_changes_when_only_metadata_or_text_changes(self) -> None:
        base = {
            "_id": "a",
            "text": "t",
            "embedding": [0.1, 0.2],
            "metadata": {"section_number": "1"},
        }
        same = apply_script.snapshot(self._Snap([base]))
        assert same == apply_script.snapshot(self._Snap([base]))
        changed = [{**base, "metadata": {"section_number": "2"}}]
        assert apply_script.snapshot(self._Snap(changed)) != same
        assert apply_script.snapshot(self._Snap([{**base, "embedding": [0.1, 0.3]}])) != same
        assert apply_script.snapshot(self._Snap([{**base, "text": "u"}])) != same


def test_script_has_no_write_other_than_the_guarded_section_update() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    assert (
        re.search(
            r"\.(insert_one|insert_many|delete_one|delete_many|replace_one|bulk_write|drop)\(",
            source,
        )
        is None
    )
    assert source.count(".update_one(") == 2  # the apply and the rollback, both compare-and-set
    assert "update_many" not in source
    assert "--execute" in source and 'action="store_true"' in source  # check-only by default


@pytest.mark.parametrize("flag", ["--plan", "--source"])
def test_plan_and_source_are_required_to_apply(flag: str) -> None:
    assert flag in SCRIPT.read_text(encoding="utf-8")
