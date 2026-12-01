"""Read-only pre-flight check before running a latency/memory benchmark.

Benchmarks on this project need about 7 GB of committed memory per full serving
process (embedding model ~3.2 GB, BM25 ~1.2 GB, ANN ~0.7 GB, imports ~1.8 GB).
On a machine that is already paging, identical code produces wildly different
latency run to run (observed: the same cold BM25 build took 17 s, 24 s, then
71 s), so a benchmark taken in that state measures the machine, not the code.

This script only READS system counters. It never stops, restarts or
reconfigures any process. It exits 0 when the machine is in a state where a
benchmark is meaningful and 2 when it is not, and prints the numbers so a
report can state the conditions the run was taken under.

    python scripts/benchmark_preflight.py [--min-available-gb 6] [--max-commit-pct 80]
"""

from __future__ import annotations

import argparse
import ctypes
import json
import sys
from dataclasses import asdict, dataclass


@dataclass
class MemoryReading:
    total_gb: float
    available_gb: float
    commit_used_gb: float
    commit_limit_gb: float

    @property
    def commit_pct(self) -> float:
        return 100.0 * self.commit_used_gb / self.commit_limit_gb if self.commit_limit_gb else 0.0


def read_memory() -> MemoryReading:
    """Windows via GlobalMemoryStatusEx; Linux via /proc/meminfo."""
    if sys.platform == "win32":

        class _Status(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _Status()
        status.dwLength = ctypes.sizeof(_Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))  # type: ignore[attr-defined]
        gb = 2**30
        return MemoryReading(
            total_gb=status.ullTotalPhys / gb,
            available_gb=status.ullAvailPhys / gb,
            commit_used_gb=(status.ullTotalPageFile - status.ullAvailPageFile) / gb,
            commit_limit_gb=status.ullTotalPageFile / gb,
        )
    info: dict[str, float] = {}
    with open("/proc/meminfo", encoding="utf-8") as handle:
        for line in handle:
            key, _, rest = line.partition(":")
            info[key] = float(rest.split()[0]) / 2**20  # kB -> GB
    return MemoryReading(
        total_gb=info["MemTotal"],
        available_gb=info.get("MemAvailable", info["MemFree"]),
        commit_used_gb=info.get("Committed_AS", 0.0),
        commit_limit_gb=info.get("CommitLimit", 0.0),
    )


def evaluate(
    reading: MemoryReading, min_available_gb: float, max_commit_pct: float
) -> tuple[bool, list[str]]:
    """Pure decision logic (unit-tested): returns (ok, reasons it is not)."""
    problems: list[str] = []
    if reading.available_gb < min_available_gb:
        problems.append(
            f"only {reading.available_gb:.1f} GB RAM available (< {min_available_gb:.1f} GB): "
            "the benchmark process would page against everything else on the machine"
        )
    if reading.commit_limit_gb and reading.commit_pct > max_commit_pct:
        problems.append(
            f"{reading.commit_pct:.0f}% of the commit limit is already in use (> {max_commit_pct:.0f}%)"
        )
    return (not problems), problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--min-available-gb", type=float, default=6.0)
    parser.add_argument("--max-commit-pct", type=float, default=80.0)
    parser.add_argument("--json", action="store_true", help="print only the JSON record")
    args = parser.parse_args()

    reading = read_memory()
    ok, problems = evaluate(reading, args.min_available_gb, args.max_commit_pct)
    record = {
        **asdict(reading),
        "commit_pct": round(reading.commit_pct, 1),
        "benchmark_ready": ok,
        "problems": problems,
    }
    if args.json:
        print(json.dumps(record))
    else:
        print(
            f"RAM {reading.available_gb:.1f}/{reading.total_gb:.1f} GB available; "
            f"commit {reading.commit_used_gb:.1f}/{reading.commit_limit_gb:.1f} GB ({reading.commit_pct:.0f}%)"
        )
        for problem in problems:
            print(f"NOT READY: {problem}")
        if ok:
            print("READY: memory headroom is sufficient for a meaningful benchmark")
        else:
            print(
                "No process was touched. Free memory (close other applications), use a larger "
                "machine, or run the lean harness and report these numbers with the results."
            )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
