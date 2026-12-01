"""Correct `metadata.act_name` on already-indexed chunks of documents whose name was
mislabelled by the first-Act-shaped-phrase heuristic (see `_ACT_NAME_OVERRIDES` in
`app/rag/metadata.py` for the table and the reason).

Metadata only: no text, embedding, section tag or governance field is touched, so no
re-embedding is needed. A running server must be restarted afterwards because the
BM25/ANN indexes cache chunk metadata in memory.

    python scripts/kb_fix_act_names.py            # dry run: prints before/after, writes a backup file only
    python scripts/kb_fix_act_names.py --apply    # updates MongoDB
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.metadata import _ACT_NAME_OVERRIDES

ROOT = Path(__file__).resolve().parent.parent


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    await mongodb.connect()
    try:
        collection = mongodb.db[EMBEDDINGS_METADATA]
        plan = []
        for source_document, act_name in _ACT_NAME_OVERRIDES.items():
            before = [
                {"act_name": row["_id"], "chunks": row["n"]}
                async for row in collection.aggregate(
                    [
                        {"$match": {"metadata.source_document": source_document}},
                        {"$group": {"_id": "$metadata.act_name", "n": {"$sum": 1}}},
                    ]
                )
            ]
            plan.append({"source_document": source_document, "before": before, "after": act_name})
            print(f"{source_document}\n    {before} -> {act_name!r}")

        backup = (
            ROOT / "storage" / "kb_audit" / f"act_name_fix_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
        )
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nbefore-state saved to {backup}")

        if not args.apply:
            print("Dry run only (pass --apply to update). Nothing was changed.")
            return
        updated = 0
        for source_document, act_name in _ACT_NAME_OVERRIDES.items():
            result = await collection.update_many(
                {"metadata.source_document": source_document},
                {"$set": {"metadata.act_name": act_name}},
            )
            updated += result.modified_count
        print(f"updated {updated} chunks")
    finally:
        await mongodb.close()


if __name__ == "__main__":
    asyncio.run(main())
