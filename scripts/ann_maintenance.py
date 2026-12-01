"""Integrity check (and explicit rebuild) for the local FAISS/ANN cache.

    python scripts/ann_maintenance.py check               # read-only report
    python scripts/ann_maintenance.py rebuild --yes       # back up, then rebuild from MongoDB

`check` never writes. It loads the cache from `LOCAL_ANN_CACHE_DIR` and compares
it with the chunk ids MongoDB holds, reporting:

  * orphans    - ids in the index that MongoDB no longer has (stale/test/deleted
                 content that could still surface in search),
  * missing    - ids in MongoDB that the index does not contain,
  * duplicates - an id indexed more than once,
  * masked     - positions already marked removed,
  * structural problems (vector count != id count, wrong dimension).

`rebuild` first copies the current cache to `<dir>.bak-<timestamp>`, then uses
the application's own rebuild path. Nothing is ever deleted by hand.
Exit code: 0 healthy, 1 problems found, 2 could not check.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pickle
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class AnnReport:
    indexed: int = 0
    vectors: int = 0
    masked: int = 0
    dimension: int = 0
    orphans: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not (self.orphans or self.missing or self.duplicates or self.problems)


def analyze(
    chunk_ids: list[str],
    removed_positions: set[int],
    mongo_ids: set[str],
    *,
    vector_count: int,
    dimension: int,
    expected_dimension: int,
) -> AnnReport:
    """Pure comparison; `removed_positions` are excluded from orphan/duplicate
    findings because they are already masked from search."""
    report = AnnReport(
        indexed=len(chunk_ids),
        vectors=vector_count,
        masked=len(removed_positions),
        dimension=dimension,
    )
    if vector_count != len(chunk_ids):
        report.problems.append(
            f"index holds {vector_count} vectors but metadata lists {len(chunk_ids)} ids"
        )
    if dimension != expected_dimension:
        report.problems.append(f"index dimension {dimension} != configured {expected_dimension}")
    live = [cid for pos, cid in enumerate(chunk_ids) if pos not in removed_positions]
    live_set = set(live)
    report.orphans = sorted(live_set - mongo_ids)
    report.missing = sorted(mongo_ids - live_set)
    report.duplicates = sorted(cid for cid, n in Counter(live).items() if n > 1)
    return report


def _current_layout(cache_dir: Path) -> Path:
    """The directory holding the live index: the snapshot `CURRENT` points to,
    or the cache directory itself for the older single-file layout."""
    pointer = cache_dir / "CURRENT"
    if pointer.exists():
        return cache_dir / json.loads(pointer.read_text(encoding="utf-8"))["snapshot"]
    return cache_dir


def _load_cache(cache_dir: Path) -> tuple[Any, dict[str, Any]]:
    import faiss

    cache_dir = _current_layout(cache_dir)
    index = faiss.read_index(str(cache_dir / "index.faiss"))
    with (cache_dir / "meta.pkl").open("rb") as handle:
        return index, pickle.load(handle)


async def _mongo_ids() -> set[str]:
    from app.database.mongodb import mongodb
    from app.models.collections import EMBEDDINGS_METADATA

    await mongodb.connect()
    try:
        return {
            str(doc["_id"]) async for doc in mongodb.db[EMBEDDINGS_METADATA].find({}, {"_id": 1})
        }
    finally:
        await mongodb.close()


def cmd_check() -> int:
    from app.core.config import settings

    cache_dir = Path(settings.local_ann_cache_dir)
    if not (_current_layout(cache_dir) / "index.faiss").exists():
        print(f"No ANN cache at {cache_dir} - nothing to check.")
        return 2
    index, meta = _load_cache(cache_dir)
    report = analyze(
        list(meta.get("chunk_ids", [])),
        set(meta.get("removed_positions", set())),
        asyncio.run(_mongo_ids()),
        vector_count=int(index.ntotal),
        dimension=int(meta.get("dim", 0)),
        expected_dimension=settings.embedding_dimensions,
    )
    print(
        f"indexed={report.indexed} vectors={report.vectors} masked={report.masked} "
        f"dim={report.dimension} orphans={len(report.orphans)} missing={len(report.missing)} "
        f"duplicates={len(report.duplicates)}"
    )
    for label, items in (
        ("orphan", report.orphans),
        ("missing", report.missing),
        ("duplicate", report.duplicates),
    ):
        for chunk_id in items[:20]:
            print(f"  {label}: {chunk_id}")
        if len(items) > 20:
            print(f"  ... {len(items) - 20} more {label} ids")
    for problem in report.problems:
        print(f"  PROBLEM: {problem}")
    if not report.healthy:
        print("Unhealthy. Fix with: python scripts/ann_maintenance.py rebuild --yes")
    return 0 if report.healthy else 1


def cmd_rebuild() -> int:
    from app.core.config import settings
    from app.database.mongodb import mongodb
    from app.rag.local_ann_index import LocalAnnIndex

    cache_dir = Path(settings.local_ann_cache_dir)
    if cache_dir.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        backup = cache_dir.with_name(f"{cache_dir.name}.bak-{stamp}")
        shutil.copytree(cache_dir, backup)
        print(f"Backed up current cache to {backup}")

    async def run() -> int:
        await mongodb.connect()
        try:
            return await LocalAnnIndex(cache_dir).rebuild()
        finally:
            await mongodb.close()

    count = asyncio.run(run())
    print(f"Rebuilt index with {count} chunks.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    rebuild = sub.add_parser("rebuild")
    rebuild.add_argument("--yes", action="store_true", help="confirm the rebuild")
    args = parser.parse_args()
    try:
        if args.command == "check":
            return cmd_check()
        if not args.yes:
            print("Refusing to rebuild without --yes (the current cache is backed up first).")
            return 2
        return cmd_rebuild()
    except (OSError, RuntimeError) as exc:
        print(f"ERROR: {type(exc).__name__}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
