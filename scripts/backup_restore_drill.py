"""Backup -> verify -> restore-into-scratch -> integrity-check drill.

NEVER writes to the live database. It (1) takes a checksummed backup of the
configured database (read-only on the source), (2) verifies it, (3) restores it
into a separate scratch database on the same server, and (4) compares the two:
per-collection document counts, KB document statuses/approvals, the official
BNSS Gazette, the commencement notification, the archived duplicate, and the
Atlas/ANN-independent invariants a recovery must preserve. Exits non-zero on
any discrepancy. The scratch database is KEPT (named in the report) so a human
can inspect it; remove it deliberately with the `drop` command printed at the
end.

    python scripts/backup_restore_drill.py --out-dir .tmp/prod/drill
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from pymongo import MongoClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import settings

GAZETTE = "BNSS_2023_Official_Gazette.pdf"
NOTIFICATION_KEY = "bnss-commencement-notification-so-848e-2024"
DUPLICATE_KEY = "bharatiya-nagarik-suraksha-sanhita-2023-dup"
DUPLICATE_DOC_ID = "742f2344-79ef-4e8f-b8e9-f0a3a21427b6"


def run(command: list[str]) -> str:
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise SystemExit(
            f"command failed ({result.returncode}): {' '.join(command)}\n{result.stderr[-800:]}"
        )
    return result.stdout.strip()


def kb_invariants(db) -> dict[str, object]:
    chunks = db["embeddings_metadata"]
    active = {
        "metadata.document_status": "active",
        "metadata.review_status": "approved",
        "metadata.verification_status": "verified",
    }
    return {
        "gazette_total": chunks.count_documents({"metadata.source_document": GAZETTE}),
        "gazette_active_approved_verified": chunks.count_documents(
            {"metadata.source_document": GAZETTE, **active}
        ),
        "notification_active_approved_verified": chunks.count_documents(
            {"metadata.document_key": NOTIFICATION_KEY, **active}
        ),
        "archived_duplicate_total": chunks.count_documents({"document_id": DUPLICATE_DOC_ID}),
        "archived_duplicate_superseded": chunks.count_documents(
            {"document_id": DUPLICATE_DOC_ID, "metadata.document_status": "superseded"}
        ),
        "archived_duplicate_active": chunks.count_documents(
            {"document_id": DUPLICATE_DOC_ID, "metadata.document_status": "active"}
        ),
        "active_chunks_total": chunks.count_documents({"metadata.document_status": "active"}),
        "chunks_with_embedding": chunks.count_documents({"embedding.0": {"$exists": True}}),
        "document_versions": db["document_versions"].count_documents({}),
        "users": db["users"].count_documents({}),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / ".tmp" / "prod" / "drill")
    parser.add_argument("--scratch-database", default=None)
    args = parser.parse_args()

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    scratch = args.scratch_database or f"legal_ai_restore_drill_{stamp.lower()}"
    if scratch == settings.mongodb_database:
        raise SystemExit("Refusing: the scratch database must differ from the live database.")
    backup_root = args.out_dir / f"mongo-{stamp}"
    python = sys.executable
    report: dict[str, object] = {
        "started": stamp,
        "live_database": settings.mongodb_database,
        "scratch_database": scratch,
    }

    t0 = time.time()
    run([python, "scripts/backup_mongo.py", "--output", str(backup_root)])
    report["backup_seconds"] = round(time.time() - t0, 1)
    manifest = json.loads((backup_root / "manifest.json").read_text(encoding="utf-8"))
    report["backup_collections"] = len(manifest["collections"])
    report["backup_documents"] = sum(c["documents"] for c in manifest["collections"])
    report["backup_bytes"] = sum(p.stat().st_size for p in backup_root.rglob("*.bson"))

    t1 = time.time()
    report["verify"] = run([python, "scripts/verify_mongo_backup.py", str(backup_root)])
    report["verify_seconds"] = round(time.time() - t1, 1)

    t2 = time.time()
    run(
        [
            python,
            "scripts/restore_mongo_backup.py",
            "--backup",
            str(backup_root),
            "--target-database",
            scratch,
            "--dry-run",
        ]
    )
    restore_out = run(
        [
            python,
            "scripts/restore_mongo_backup.py",
            "--backup",
            str(backup_root),
            "--target-database",
            scratch,
        ]
    )
    report["restore_seconds"] = round(time.time() - t2, 1)
    report["restore_tail"] = restore_out.splitlines()[-3:]

    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    live, restored = client[settings.mongodb_database], client[scratch]
    # The live KB may legitimately change by a few documents between backup and
    # comparison (chat logs); KB content collections must match exactly.
    mismatches: dict[str, tuple[int, int]] = {}
    for record in manifest["collections"]:
        restored_count = restored[record["name"]].count_documents({})
        if restored_count != record["documents"]:
            mismatches[record["name"]] = (record["documents"], restored_count)
    report["restore_vs_manifest_mismatches"] = mismatches

    live_inv, restored_inv = kb_invariants(live), kb_invariants(restored)
    report["invariants_live"] = live_inv
    report["invariants_restored"] = restored_inv
    kb_diff = {
        k: (live_inv[k], restored_inv[k]) for k in live_inv if live_inv[k] != restored_inv[k]
    }
    report["kb_invariant_diff"] = kb_diff

    # Spot-check content equality of a sample of chunks (text + metadata + embedding length).
    sample_bad = 0
    for doc in live["embeddings_metadata"].aggregate([{"$sample": {"size": 200}}]):
        twin = restored["embeddings_metadata"].find_one({"_id": doc["_id"]})
        if (
            twin is None
            or twin["text"] != doc["text"]
            or twin["metadata"] != doc["metadata"]
            or len(twin.get("embedding", [])) != len(doc.get("embedding", []))
        ):
            sample_bad += 1
    report["sampled_chunks_checked"] = 200
    report["sampled_chunks_mismatched"] = sample_bad

    expected = {
        "gazette_total": 405,
        "gazette_active_approved_verified": 405,
        "notification_active_approved_verified": 1,
        "archived_duplicate_total": 374,
        "archived_duplicate_superseded": 374,
        "archived_duplicate_active": 0,
    }
    report["expected_kb_state"] = expected
    report["expected_kb_state_ok"] = all(restored_inv[k] == v for k, v in expected.items())
    ok = not mismatches and not kb_diff and sample_bad == 0 and report["expected_kb_state_ok"]
    report["result"] = "PASS" if ok else "FAIL"
    report["scratch_cleanup_command"] = (
        f'python -c "from pymongo import MongoClient; from app.core.config import settings; '
        f"MongoClient(settings.mongodb_uri).drop_database('{scratch}')\""
    )
    out = backup_root.parent / f"drill-report-{stamp}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
