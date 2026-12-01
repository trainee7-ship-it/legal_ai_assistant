"""Orphan/missing/duplicate detection for the ANN cache (pure analysis)."""

import importlib.util
import sys
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "ann_maintenance", Path(__file__).resolve().parents[1] / "scripts" / "ann_maintenance.py"
)
assert _SPEC and _SPEC.loader
am = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = am  # dataclasses resolve annotations via sys.modules
_SPEC.loader.exec_module(am)


def _run(
    ids: list[str], removed: set[int], mongo: set[str], vectors: int | None = None, dim: int = 8
):
    return am.analyze(
        ids,
        removed,
        mongo,
        vector_count=len(ids) if vectors is None else vectors,
        dimension=dim,
        expected_dimension=8,
    )


def test_consistent_index_is_healthy() -> None:
    report = _run(["a", "b", "c"], set(), {"a", "b", "c"})
    assert report.healthy and not report.orphans and not report.missing


def test_orphan_chunk_is_reported_like_the_one_found_at_position_61066() -> None:
    ids = [f"c{i}" for i in range(10)] + ["stray-test-chunk"]
    report = _run(ids, set(), {f"c{i}" for i in range(10)})
    assert report.orphans == ["stray-test-chunk"]
    assert not report.healthy


def test_masked_orphans_are_not_reported_but_are_counted() -> None:
    report = _run(["a", "b", "stray"], {2}, {"a", "b"})
    assert report.healthy and report.masked == 1


def test_missing_duplicate_and_structural_problems() -> None:
    report = _run(["a", "a", "b"], set(), {"a", "b", "z"}, vectors=2, dim=4)
    assert report.missing == ["z"]
    assert report.duplicates == ["a"]
    assert len(report.problems) == 2
