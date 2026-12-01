"""The benchmark pre-flight guard is read-only and its decision logic is pure."""

import importlib.util
import sys
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "benchmark_preflight",
    Path(__file__).resolve().parents[1] / "scripts" / "benchmark_preflight.py",
)
preflight = importlib.util.module_from_spec(_spec)
sys.modules["benchmark_preflight"] = preflight  # dataclasses resolves its module by name
_spec.loader.exec_module(preflight)


def _reading(available: float, used: float, limit: float = 60.0) -> "preflight.MemoryReading":
    return preflight.MemoryReading(
        total_gb=16.0, available_gb=available, commit_used_gb=used, commit_limit_gb=limit
    )


def test_ready_when_there_is_headroom() -> None:
    ok, problems = preflight.evaluate(_reading(10.0, 20.0), 6.0, 80.0)
    assert ok and problems == []


def test_not_ready_when_available_ram_is_low_even_if_commit_is_fine() -> None:
    ok, problems = preflight.evaluate(_reading(1.7, 20.0), 6.0, 80.0)
    assert not ok and any("RAM available" in p for p in problems)


def test_not_ready_when_commit_is_nearly_exhausted() -> None:
    ok, problems = preflight.evaluate(_reading(12.0, 53.4, 63.2), 6.0, 80.0)
    assert not ok and any("commit limit" in p for p in problems)


def test_this_machines_reading_is_reported_not_raised() -> None:
    reading = preflight.read_memory()
    assert reading.total_gb > 0 and reading.available_gb > 0
