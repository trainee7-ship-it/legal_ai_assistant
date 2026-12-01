"""APPLY an approved section-tag repair plan, safely. Writes ONLY `metadata.section_number`.

This is the one script that mutates the knowledge base, and it is deliberately
narrow:

* it applies only plan records of category A for ONE named source document;
* it refuses to run unless `--execute` is passed (default is a read-only check);
* before touching anything it re-validates every record against the CURRENT
  database and the CURRENT extractor (not just the saved plan), writes a
  timestamped backup of every record it will change, and snapshots a fingerprint
  of the whole collection;
* each update is a compare-and-set on the OLD value, so a record that changed since
  the plan was made is reported as a CONFLICT and never overwritten;
* afterwards it diffs the whole collection against the snapshot and fails loudly
  if anything other than `metadata.section_number` of the planned records moved;
* `--rollback BACKUP` restores exactly those fields (only where the current value is
  still the repaired one).

It never touches text, embeddings, ids, document keys, approval or verification
status, provenance, or any other document.

Usage:
    python scripts/kb_section_tag_repair_apply.py --plan .tmp/bnss_repair_plan.json \
        --source BNSS_2023_Official_Gazette.pdf --expect-updates 91            # check only
    python scripts/kb_section_tag_repair_apply.py ... --execute                # apply
    python scripts/kb_section_tag_repair_apply.py --rollback .tmp/bnss_metadata_backup_<ts>.json --execute
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pymongo import MongoClient

from app.core.config import settings
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.section_tag_audit import (
    ChunkRecord,
    classify_chunk,
    detect_headings,
    link_overlap_neighbours,
    normalize_section,
    propose_repair,
    section_title_index,
)

TMP = Path(".tmp")


def _collection() -> Any:
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    return client[settings.mongodb_database][EMBEDDINGS_METADATA]


def snapshot(collection: Any) -> dict[str, str]:
    """id -> fingerprint of EVERYTHING in the document (metadata, text, embedding,
    top-level fields). Two snapshots differ exactly where a document changed."""
    result: dict[str, str] = {}
    for item in collection.find({}):
        digest = hashlib.sha1()
        embedding = item.pop("embedding", None) or []
        digest.update(struct.pack(f"{len(embedding)}d", *embedding) if embedding else b"")
        digest.update(json.dumps(item, sort_keys=True, default=str, ensure_ascii=False).encode())
        result[str(item["_id"])] = digest.hexdigest()
    return result


def collection_digest(snap: dict[str, str]) -> str:
    return hashlib.sha256("\n".join(f"{k}|{snap[k]}" for k in sorted(snap)).encode()).hexdigest()


def _records(collection: Any, source: str) -> list[ChunkRecord]:
    records = []
    for item in collection.find({"metadata.source_document": source}, {"embedding": 0}):
        metadata = item.get("metadata") or {}
        records.append(
            ChunkRecord(
                chunk_id=str(item["_id"]),
                document=source,
                text=item.get("text", ""),
                stored_section=metadata.get("section_number"),
                stored_provenance=metadata.get("section_number_provenance"),
                act_name=str(metadata.get("act_name") or ""),
                page=metadata.get("page_start") or metadata.get("page_number"),
                top_level_section=(
                    None if item.get("section_number") is None else str(item.get("section_number"))
                ),
                top_level_provenance=item.get("section_number_provenance"),
                metadata={**metadata, "_top_section_number": item.get("section_number")},
            )
        )
    return records


def preflight(
    collection: Any, plan: dict[str, Any], source: str, expect: int | None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
    """Returns (valid A records, conflicts, problems). Any problem = refuse to run."""
    problems: list[str] = []
    planned = [r for r in plan["records"] if r["category"] == "A"]
    excluded = [r for r in plan["records"] if r["category"] != "A"]
    if expect is not None and len(planned) != expect:
        problems.append(f"plan has {len(planned)} A records, expected {expect}")
    records = {r.chunk_id: r for r in _records(collection, source)}
    by_id = records
    neighbours = link_overlap_neighbours(records.values())
    titles = section_title_index(records.values())
    valid: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    seen: set[str] = set()
    for entry in planned:
        cid = entry["chunk_id"]
        label = cid[:8]
        if cid in seen:
            problems.append(f"{label}: duplicated in plan")
            continue
        seen.add(cid)
        if entry["document"] != source:
            problems.append(f"{label}: belongs to {entry['document']}, not {source}")
            continue
        record = records.get(cid)
        if record is None:
            problems.append(f"{label}: not found in the database")
            continue
        if record.metadata.get("document_status") != "active":
            problems.append(f"{label}: chunk is not active")
            continue
        proposed = normalize_section(entry["proposed_section"])
        if not proposed:
            problems.append(f"{label}: no deterministic proposed section")
            continue
        current = None if record.stored_section is None else str(record.stored_section)
        if current != (None if entry["current_section"] is None else str(entry["current_section"])):
            conflicts.append(
                {
                    "chunk_id": cid,
                    "plan_current": entry["current_section"],
                    "database_current": current,
                }
            )
            continue
        # Re-derive the proposal from the CURRENT text and neighbours -- the saved
        # plan is not trusted on its own.
        previous_id, next_id = neighbours.get(cid, (None, None))
        fresh = propose_repair(
            record,
            previous=by_id.get(previous_id) if previous_id else None,
            following=by_id.get(next_id) if next_id else None,
            titles=titles,
        )
        if fresh.category != "A" or fresh.proposed_section != proposed:
            problems.append(
                f"{label}: fresh analysis says {fresh.category}/{fresh.proposed_section}, plan says A/{proposed}"
            )
            continue
        if proposed not in {h.number for h in detect_headings(record.text)}:
            problems.append(f"{label}: proposed heading {proposed} is not in the chunk text")
            continue
        if fresh.pattern == "continuation_of_previous_section":
            problems.append(f"{label}: continuation-only chunk")
            continue
        severity, _ = classify_chunk(record.text, record.stored_section)
        if severity != "critical":
            problems.append(f"{label}: audit severity is {severity}, not critical")
            continue
        valid.append({**entry, "_top_level_section": record.metadata.get("_top_section_number")})
    ids_a = {r["chunk_id"] for r in planned}
    for entry in excluded:
        if entry["chunk_id"] in ids_a:
            problems.append(f"{entry['chunk_id'][:8]}: appears as both A and non-A")
    return valid, conflicts, problems


def backup_records(
    collection: Any, valid: list[dict[str, Any]], stamp: str, plan_path: Path
) -> Path:
    TMP.mkdir(exist_ok=True)
    path = TMP / f"bnss_metadata_backup_{stamp}.json"
    if path.exists():
        raise SystemExit(f"refusing to overwrite existing backup {path}")
    rows = []
    for entry in valid:
        item = collection.find_one({"_id": entry["chunk_id"]}, {"embedding": 0, "text": 0})
        metadata = item.get("metadata") or {}
        rows.append(
            {
                "chunk_id": str(item["_id"]),
                "document_id": item.get("document_id"),
                "document_key": metadata.get("document_key"),
                "section_number": metadata.get("section_number"),
                "section_number_provenance": metadata.get("section_number_provenance"),
                "top_level_section_number": item.get("section_number"),
                "section_title": entry.get("current_title"),
                "section_heading": metadata.get("section_heading"),
                "act_name": metadata.get("act_name"),
                "source": metadata.get("source_document"),
                "page": metadata.get("page_start") or metadata.get("page_number"),
                "verification_status": metadata.get("verification_status"),
                "approval_status": metadata.get("review_status"),
                "document_status": metadata.get("document_status"),
                "proposed_section": entry["proposed_section"],
            }
        )
    payload = {
        "created_at": stamp,
        "plan_file": str(plan_path),
        "plan_sha256": hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        "records": rows,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    verify = json.loads(path.read_text(encoding="utf-8"))
    if len(verify["records"]) != len(valid):
        raise SystemExit("backup verification failed")
    (TMP / f"bnss_repair_plan_used_{stamp}.json").write_text(
        plan_path.read_text(encoding="utf-8"), encoding="utf-8"
    )
    return path


def apply_updates(collection: Any, valid: list[dict[str, Any]]) -> list[dict[str, Any]]:
    log: list[dict[str, Any]] = []
    for entry in valid:
        cid, old, new = entry["chunk_id"], entry["current_section"], entry["proposed_section"]
        row = {"chunk_id": cid, "old_section": old, "new_section": new, "error": None}
        try:
            result = collection.update_one(
                {"_id": cid, "metadata.section_number": old},  # compare-and-set
                {"$set": {"metadata.section_number": new}},
            )
            row["status"] = "UPDATED" if result.modified_count == 1 else "SKIPPED_CONFLICT"
        except Exception as exc:  # noqa: BLE001 - recorded, then we stop
            row["status"] = "FAILED"
            row["error"] = f"{type(exc).__name__}: {exc}"
        row["timestamp"] = datetime.now(UTC).isoformat()
        log.append(row)
        if row["status"] == "FAILED":
            break  # never silently continue after an unexpected database error
    return log


def rollback(collection: Any, backup_path: Path, execute: bool) -> dict[str, Any]:
    backup = json.loads(backup_path.read_text(encoding="utf-8"))
    out = []
    for row in backup["records"]:
        item = collection.find_one({"_id": row["chunk_id"]}, {"metadata.section_number": 1})
        current = (item or {}).get("metadata", {}).get("section_number")
        action = {
            "chunk_id": row["chunk_id"],
            "restore_to": row["section_number"],
            "current": current,
        }
        if current != row["proposed_section"]:
            action["status"] = "SKIPPED_NOT_REPAIRED_VALUE"
        elif execute:
            result = collection.update_one(
                {"_id": row["chunk_id"], "metadata.section_number": row["proposed_section"]},
                {"$set": {"metadata.section_number": row["section_number"]}},
            )
            action["status"] = "RESTORED" if result.modified_count == 1 else "SKIPPED_CONFLICT"
        else:
            action["status"] = "WOULD_RESTORE"
        out.append(action)
    return {"backup": str(backup_path), "execute": execute, "records": out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan")
    parser.add_argument("--source")
    parser.add_argument("--expect-updates", type=int)
    parser.add_argument("--rollback", metavar="BACKUP")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    collection = _collection()
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    if args.rollback:
        report = rollback(collection, Path(args.rollback), args.execute)
        out = TMP / f"bnss_metadata_rollback_result_{stamp}.json"
        out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
        counts: dict[str, int] = {}
        for row in report["records"]:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        print(json.dumps({"rollback": counts, "result_file": str(out)}, indent=2))
        return

    if not args.plan or not args.source:
        parser.error("--plan and --source are required")
    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    valid, conflicts, problems = preflight(collection, plan, args.source, args.expect_updates)
    summary: dict[str, Any] = {
        "planned_A": sum(1 for r in plan["records"] if r["category"] == "A"),
        "excluded_non_A": sum(1 for r in plan["records"] if r["category"] != "A"),
        "preflight_valid": len(valid),
        "conflicts": conflicts,
        "problems": problems,
        "top_level_section_already_equals_proposed": sum(
            1 for r in valid if str(r["_top_level_section"]) == str(r["proposed_section"])
        ),
    }
    if problems or conflicts:
        print(json.dumps(summary, indent=2, default=str))
        sys.exit("PRE-FLIGHT FAILED -- nothing was modified")
    if not args.execute:
        print(
            json.dumps({**summary, "mode": "CHECK ONLY - nothing modified"}, indent=2, default=str)
        )
        return

    before = snapshot(collection)
    backup_path = backup_records(collection, valid, stamp, plan_path)
    summary["backup_path"] = str(backup_path)
    summary["records_backed_up"] = len(valid)
    summary["before_chunk_count"] = len(before)
    summary["before_digest"] = collection_digest(before)
    log = apply_updates(collection, valid)
    after = snapshot(collection)
    changed = sorted(k for k in after if before.get(k) != after[k])
    planned_ids = {r["chunk_id"] for r in valid}
    updated_ids = {r["chunk_id"] for r in log if r["status"] == "UPDATED"}
    summary.update(
        {
            "after_chunk_count": len(after),
            "after_digest": collection_digest(after),
            "records_updated": len(updated_ids),
            "records_failed": sum(1 for r in log if r["status"] == "FAILED"),
            "records_skipped": sum(1 for r in log if r["status"].startswith("SKIPPED")),
            "documents_changed_in_collection": len(changed),
            "unexpected_documents_changed": sorted(set(changed) - planned_ids)[:20],
        }
    )
    result_path = TMP / f"bnss_metadata_repair_result_{stamp}.json"
    result_path.write_text(
        json.dumps({"summary": summary, "log": log}, indent=2, default=str), encoding="utf-8"
    )
    summary["result_file"] = str(result_path)
    print(json.dumps(summary, indent=2, default=str))
    if (
        set(changed) != updated_ids
        or len(after) != len(before)
        or summary["records_failed"]
        or summary["unexpected_documents_changed"]
    ):
        sys.exit("POST-CHECK FAILED -- see result file; use --rollback with the backup")


if __name__ == "__main__":
    main()
