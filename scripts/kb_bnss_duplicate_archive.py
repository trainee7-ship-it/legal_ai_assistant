"""Archive the redundant consolidated BNSS copy (reversible; nothing is deleted).

The project has no "archived" status; its existing way to take a document out of
retrieval without removing anything is `metadata.document_status = "superseded"` on the
chunks (what `MongoVectorStore.activate_version` does to an old version). Vectors,
text, metadata, provenance and the `document_versions` / `uploaded_documents` records
all stay; the `document_versions` record is deliberately left `active` so the source
hash stays "known" and a sync does not re-ingest the file.

    python scripts/kb_bnss_duplicate_archive.py                          # preflight only
    python scripts/kb_bnss_duplicate_archive.py --execute                # archive
    python scripts/kb_bnss_duplicate_archive.py --rollback BACKUP.json --execute

Stop the API server first: it keeps its own copy of the BM25/ANN metadata and would
write it back over the patched disk caches. Restart it afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.cache.redis_client import redis_client
from app.cache.response_cache import response_cache
from app.core.windows_runtime import repair_windows_host_env
from app.database.mongodb import mongodb
from app.models.collections import DOCUMENT_VERSIONS, EMBEDDINGS_METADATA
from app.rag.bm25_index import bm25_index
from app.rag.local_ann_index import local_ann_index

DUPLICATE = "Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf"
DUPLICATE_DOCUMENT_ID = "742f2344-79ef-4e8f-b8e9-f0a3a21427b6"
DUPLICATE_KEY = "bharatiya-nagarik-suraksha-sanhita-2023-dup"
EXPECTED_CHUNKS = 374
GAZETTE = "BNSS_2023_Official_Gazette.pdf"
NOTIFICATION_KEY = "bnss-commencement-notification-so-848e-2024"

ACTIVE_STATE = {
    "metadata.document_status": "active",
    "metadata.review_status": "approved",
    "metadata.verification_status": "verified",
}


def _text(value: Any) -> str | None:
    return value.decode() if isinstance(value, bytes) else value


async def preflight(collection: Any) -> list[str]:
    """Every reason NOT to archive; empty means safe to proceed."""
    problems: list[str] = []
    ids = await collection.distinct("document_id", {"metadata.source_document": DUPLICATE})
    if ids != [DUPLICATE_DOCUMENT_ID]:
        problems.append(f"duplicate source maps to document ids {ids}, expected exactly one")
    keys = await collection.distinct(
        "metadata.document_key", {"document_id": DUPLICATE_DOCUMENT_ID}
    )
    if keys != [DUPLICATE_KEY]:
        problems.append(f"duplicate document_key(s) {keys}, expected [{DUPLICATE_KEY!r}]")
    total = await collection.count_documents({"document_id": DUPLICATE_DOCUMENT_ID})
    active = await collection.count_documents(
        {"document_id": DUPLICATE_DOCUMENT_ID, **ACTIVE_STATE}
    )
    if total != EXPECTED_CHUNKS or active != EXPECTED_CHUNKS:
        problems.append(
            f"duplicate chunks total={total} active/approved/verified={active}, expected {EXPECTED_CHUNKS}"
        )
    gaz = {"metadata.source_document": GAZETTE, **ACTIVE_STATE}
    gaz_total = await collection.count_documents({"metadata.source_document": GAZETTE})
    if gaz_total == 0 or await collection.count_documents(gaz) != gaz_total:
        problems.append("canonical Gazette is not fully active/approved/verified")
    note = await collection.find({"metadata.document_key": NOTIFICATION_KEY}).to_list(5)
    if len(note) != 1 or any(
        c["metadata"].get(k.split(".")[1]) != v for c in note for k, v in ACTIVE_STATE.items()
    ):
        problems.append(
            "official commencement notification is missing or not active/approved/verified"
        )
    elif "section_number" in note[0]["metadata"]:
        problems.append("notification chunk has regained a section_number tag")
    version = await mongodb.db[DOCUMENT_VERSIONS].find_one(
        {"document_id": DUPLICATE_DOCUMENT_ID, "document_status": "active"}
    )
    if version is None:
        problems.append("duplicate's active document_versions record not found")
    return problems


async def patch_index_caches(chunk_ids: set[str], status: str) -> dict[str, int]:
    """Patch the persisted BM25 and ANN metadata copies (server must be stopped)."""
    await asyncio.to_thread(local_ann_index._load_from_disk)
    return {
        "bm25": await bm25_index.mark_document_status(chunk_ids, status),
        "ann": await local_ann_index.mark_document_status(chunk_ids, status),
    }


async def main(execute: bool, rollback: str | None) -> int:
    repair_windows_host_env()
    await mongodb.connect()
    await redis_client.connect()
    collection = mongodb.db[EMBEDDINGS_METADATA]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    try:
        if rollback:
            backup = json.loads(Path(rollback).read_text(encoding="utf-8"))
            ids = [row["_id"] for row in backup["chunks"]]
            print(f"rollback: {len(ids)} chunks -> document_status 'active'")
            if not execute:
                return 0
            result = await collection.update_many(
                {"_id": {"$in": ids}, "metadata.document_status": "superseded"},
                {"$set": {"metadata.document_status": "active"}},
            )
            patched = await patch_index_caches(set(ids), "active")
            await response_cache.bump_generation(strict=True)
            print(
                json.dumps(
                    {"matched": result.matched_count, "modified": result.modified_count, **patched}
                )
            )
            return 0 if result.modified_count == len(ids) else 2

        problems = await preflight(collection)
        if problems:
            print("CONFLICT / PRECONDITION FAILED - nothing changed:")
            for problem in problems:
                print("  -", problem)
            return 2
        rows = [
            {"_id": str(d["_id"]), "old_document_status": d["metadata"]["document_status"]}
            async for d in collection.find(
                {"document_id": DUPLICATE_DOCUMENT_ID}, {"metadata.document_status": 1}
            )
        ]
        sample = await collection.find_one(
            {"document_id": DUPLICATE_DOCUMENT_ID}, {"embedding": 0, "text": 0}
        )
        print(
            json.dumps(
                {
                    "target": {
                        "document_id": DUPLICATE_DOCUMENT_ID,
                        "document_key": DUPLICATE_KEY,
                        "filename": DUPLICATE,
                        "chunks": len(rows),
                        "status": "active",
                        "approved": True,
                        "verified": True,
                        "version_label": sample["metadata"].get("version_label", "")[:90],
                    }
                },
                indent=1,
            )
        )
        if not execute:
            print("preflight passed; dry run (no backup written, nothing changed)")
            return 0
        generation_before = _text(await redis_client.client.get("legal:kb-generation"))
        backup_path = f".tmp/bnss_duplicate_archive_backup_{stamp}.json"
        Path(backup_path).write_text(
            json.dumps(
                {
                    "created_at": stamp,
                    "document_id": DUPLICATE_DOCUMENT_ID,
                    "document_key": DUPLICATE_KEY,
                    "filename": DUPLICATE,
                    "mechanism": "metadata.document_status active -> superseded on every chunk",
                    "kb_generation_before": generation_before,
                    "chunks": rows,
                },
                indent=1,
            ),
            encoding="utf-8",
        )
        result = await collection.update_many(
            {"document_id": DUPLICATE_DOCUMENT_ID, **ACTIVE_STATE},
            {"$set": {"metadata.document_status": "superseded"}},
        )
        patched = await patch_index_caches({row["_id"] for row in rows}, "superseded")
        await response_cache.bump_generation(strict=True)
        generation_after = _text(await redis_client.client.get("legal:kb-generation"))
        print(
            json.dumps(
                {
                    "backup": backup_path,
                    "matched": result.matched_count,
                    "modified": result.modified_count,
                    "index_caches_patched": patched,
                    "kb_generation_before": generation_before,
                    "kb_generation_after": generation_after,
                    "archived_at": stamp,
                },
                indent=1,
            )
        )
        return 0 if result.modified_count == EXPECTED_CHUNKS else 2
    finally:
        await redis_client.close()
        await mongodb.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--rollback", help="backup JSON written by an earlier --execute")
    args = parser.parse_args()
    raise SystemExit(asyncio.run(main(args.execute, args.rollback)))
