"""Controlled human-review CLI for `needs_review`/ungoverned Knowledge Base
documents -- built for the BNS/BSA review pass but scoped to any document.

Every mutating action names ONE exact (`source_document`, `document_hash`)
pair and requires `--confirm`. There is deliberately no "approve/reject
everything" shortcut anywhere in this file -- an admin who wants to approve
five documents runs this five times, once per document, each with its own
independently-verified hash. `approve`/`reject` both re-verify the live file
on disk against the hash the caller supplied AND against Mongo's current
`document_hash` before writing anything; a mismatch on either side is a hard
refusal (nonzero exit code), never a partial or best-effort action -- an
approval must be for the exact bytes the reviewer actually looked at.

    python scripts/kb_review_cli.py manifest --pattern "nyay|sakshya|sanhita"
    python scripts/kb_review_cli.py inspect "The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf"
    python scripts/kb_review_cli.py approve \\
        --source-document "The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf" \\
        --hash c9da896e7a16c481a46235789f74f545b7a9ed7f3a5c8049d0b1b9252c6731f4 \\
        --reviewer "it1@techvunex.in" --note "Byte-for-byte match against MHA official gazette PDF, spot-checked ss.2/9/19 against source pages." \\
        --confirm
    python scripts/kb_review_cli.py reject \\
        --source-document "delhi_law_dept_centralized_cos_933cff3b96bc4c1f15c77124_english.pdf" \\
        --hash 6ac81a84c66c28f029fb83c5ff74dc5953276b8d1f2f7a88093140937e9e5698 \\
        --reviewer "it1@techvunex.in" --reason "Delhi Gazette notification for an unrelated adjudication Act; chunks were mislabeled BNS at ingestion, confirmed by reading the source PDF." \\
        --confirm

`manifest` and `inspect` are read-only and touch nothing. `approve`/`reject`
are the only two mutating commands, and both write an `AuditService` entry
(actor, action, resource, hash, evidence) alongside the `embeddings_metadata`
update, so every promotion/rejection has a durable, queryable record of who
did it, when, and why.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logger import configure_logging  # noqa: E402
from app.database.mongodb import mongodb  # noqa: E402
from app.models.collections import EMBEDDINGS_METADATA  # noqa: E402
from app.repositories.documents import EmbeddingMetadataRepository  # noqa: E402
from app.services.phase3 import AuditService  # noqa: E402

STORAGE_ROOTS = ("storage/knowledge_base", "storage/uploads", "storage/archive", "storage/kb_staging")
MANIFEST_OUT_DIR = Path("storage") / "kb_review"


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _find_local_file(source_document: str) -> Path | None:
    root = _project_root()
    for rel in STORAGE_ROOTS:
        candidate = root / rel / source_document
        if candidate.exists():
            return candidate
    for rel in STORAGE_ROOTS:
        base = root / rel
        if base.exists():
            for path in base.rglob(source_document):
                return path
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _sample_pdf_text(path: Path, page_index: int) -> str | None:
    try:
        from pypdf import PdfReader
    except ImportError:
        return None
    try:
        reader = PdfReader(str(path))
        if page_index >= len(reader.pages):
            return None
        return reader.pages[page_index].extract_text() or None
    except Exception:  # noqa: BLE001 - a sample comparison must never crash the manifest build
        return None


async def _document_summary(source_document: str) -> dict[str, Any]:
    """Aggregates everything the review manifest needs for ONE document,
    straight from the live `embeddings_metadata` collection -- never from a
    previously-written manifest file, so `inspect` always reflects the
    current DB state."""
    coll = mongodb.db[EMBEDDINGS_METADATA]
    pipeline = [
        {"$match": {"metadata.source_document": source_document}},
        {"$group": {
            "_id": None,
            "chunk_count": {"$sum": 1},
            "act_names": {"$addToSet": "$metadata.act_name"},
            "review_statuses": {"$addToSet": "$metadata.review_status"},
            "verification_statuses": {"$addToSet": "$metadata.verification_status"},
            "review_reasons": {"$addToSet": "$metadata.review_reasons"},
            "sections": {"$addToSet": "$metadata.section_number"},
            "document_hashes": {"$addToSet": "$metadata.document_hash"},
            "version_numbers": {"$addToSet": "$metadata.version_number"},
            "source_urls": {"$addToSet": "$metadata.source_url"},
            "page_counts": {"$addToSet": "$metadata.page_count"},
            "languages": {"$addToSet": "$metadata.language"},
            "extraction_methods": {"$addToSet": "$metadata.extraction_method"},
            "ocr_applied": {"$addToSet": "$metadata.ocr_applied"},
            "document_status": {"$addToSet": "$metadata.document_status"},
            "source_types": {"$addToSet": "$metadata.source_type"},
            "is_toc_values": {"$addToSet": "$metadata.is_toc"},
            "machine_verification_samples": {"$push": "$metadata.machine_verification"},
            "applicable_state_codes": {"$addToSet": "$metadata.applicable_state_codes"},
            "jurisdiction_source_types": {"$addToSet": "$metadata.jurisdiction_source_type"},
        }},
    ]
    result = [doc async for doc in coll.aggregate(pipeline)]
    if not result:
        return {"source_document": source_document, "found": False}
    row = result[0]
    row.pop("_id", None)
    row["found"] = True
    row["source_document"] = source_document
    # Only one representative machine-verification block, not one per chunk.
    mv_samples = [m for m in row.pop("machine_verification_samples", []) if m]
    row["machine_verification"] = mv_samples[0] if mv_samples else None

    local_path = _find_local_file(source_document)
    if local_path is not None:
        live_hash = _sha256(local_path)
        stored_hashes = row.get("document_hashes") or []
        row["local_file"] = {
            "path": str(local_path),
            "size_bytes": local_path.stat().st_size,
            "live_sha256": live_hash,
            "hash_matches_db": live_hash in stored_hashes,
        }
        sample_text = _sample_pdf_text(local_path, 0)
        row["sample_page_1_text_first_300_chars"] = (sample_text or "<no extractable text on page 1>")[:300]
    else:
        row["local_file"] = None
        row["sample_page_1_text_first_300_chars"] = None
    return row


def _print_table(rows: list[dict[str, Any]]) -> None:
    print(f"{'source_document':<62} {'chunks':>6} {'review_status':<14} {'hash_ok':<8} {'sections':>8}")
    print("-" * 104)
    for row in rows:
        if not row.get("found"):
            print(f"{row['source_document']:<62} {'--':>6} {'NOT FOUND':<14}")
            continue
        statuses = ",".join(str(s) for s in (row.get("review_statuses") or [None]))
        local = row.get("local_file")
        hash_ok = "NO FILE" if local is None else ("yes" if local.get("hash_matches_db") else "MISMATCH")
        n_sections = len({s for s in (row.get("sections") or []) if s})
        print(f"{row['source_document']:<62} {row.get('chunk_count', 0):>6} {statuses:<14} {hash_ok:<8} {n_sections:>8}")


async def cmd_correct_identity(args: argparse.Namespace) -> None:
    """Writes an immutable CORRECTION entry pointing at a prior audit_logs
    entry that recorded the wrong reviewer identity (e.g. a literal
    placeholder like "Your Name" left unreplaced). Never edits or deletes the
    original entry, never touches `metadata.verified_by`/`human_review_note`
    on the reviewed chunks -- the historical record of what was actually
    written at the time stays exactly as it was; this only adds a pointer
    saying who it should be attributed to."""
    from app.models.collections import AUDIT_LOGS

    original = await mongodb.db[AUDIT_LOGS].find_one({"_id": args.original_audit_id})
    if original is None:
        print(f"Refusing: no audit_logs entry with _id={args.original_audit_id!r} was found.", file=sys.stderr)
        sys.exit(1)

    await AuditService().record(
        actor_user_id=args.actual_reviewer,
        action="kb_reviewer_identity_correction",
        resource_type=original.get("resource_type", "unknown"),
        resource_id=original.get("resource_id", ""),
        outcome="success",
        details={
            "corrects_audit_id": args.original_audit_id,
            "originally_recorded_actor": original.get("actor_user_id"),
            "corrected_actor": args.actual_reviewer,
            "original_action": original.get("action"),
            "original_created_at": original.get("created_at"),
            "correction_note": args.note,
        },
    )
    print(
        f"Correction recorded: audit_logs entry {args.original_audit_id} "
        f"(action={original.get('action')}, resource_id={original.get('resource_id')}) "
        f"originally attributed to {original.get('actor_user_id')!r} is now corrected to "
        f"{args.actual_reviewer!r}. The original entry was NOT modified."
    )


async def cmd_manifest(args: argparse.Namespace) -> None:
    coll = mongodb.db[EMBEDDINGS_METADATA]
    pattern = args.pattern
    matched_docs: set[str] = set()
    async for doc in coll.aggregate([
        {"$match": {"$or": [
            {"metadata.act_name": {"$regex": pattern, "$options": "i"}},
            {"metadata.source_document": {"$regex": pattern, "$options": "i"}},
        ]}},
        {"$group": {"_id": "$metadata.source_document"}},
    ]):
        matched_docs.add(doc["_id"])

    rows = [await _document_summary(name) for name in sorted(matched_docs)]
    MANIFEST_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MANIFEST_OUT_DIR / f"manifest_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}.json"
    out_path.write_text(json.dumps(rows, indent=2, default=str, ensure_ascii=False), encoding="utf-8")

    print(f"Matched {len(rows)} source document(s) for pattern {pattern!r}.")
    print(f"Full manifest written to: {out_path}\n")
    _print_table(rows)
    print(
        "\nNo review_status was read here in a way that changes anything -- "
        "this command is read-only. Use `inspect <source_document>` for full "
        "detail on one document, then `approve`/`reject` once you've decided."
    )


async def cmd_inspect(args: argparse.Namespace) -> None:
    row = await _document_summary(args.source_document)
    print(json.dumps(row, indent=2, default=str, ensure_ascii=False))


async def cmd_approve(args: argparse.Namespace) -> None:
    await _mutate(args, action="approve")


async def cmd_reject(args: argparse.Namespace) -> None:
    await _mutate(args, action="reject")


async def _mutate(args: argparse.Namespace, *, action: str) -> None:
    if not args.confirm:
        print(f"Refusing: --confirm was not passed. Nothing was changed. ({action})", file=sys.stderr)
        sys.exit(2)

    local_path = _find_local_file(args.source_document)
    if local_path is None:
        print(f"Refusing: no local file found on disk for {args.source_document!r}.", file=sys.stderr)
        sys.exit(1)
    live_hash = _sha256(local_path)
    if live_hash != args.hash:
        print(
            f"Refusing: the hash you supplied ({args.hash}) does not match the CURRENT "
            f"file on disk ({live_hash}). The file changed since you reviewed it -- re-run "
            f"`inspect` and re-review before {action}ing.",
            file=sys.stderr,
        )
        sys.exit(1)

    coll = mongodb.db[EMBEDDINGS_METADATA]
    stored_count = await coll.count_documents(
        {"metadata.source_document": args.source_document, "metadata.document_hash": args.hash}
    )
    if stored_count == 0:
        print(
            f"Refusing: no indexed chunk currently carries BOTH source_document={args.source_document!r} "
            f"AND document_hash={args.hash}. Either the document was re-ingested with different content "
            f"since you reviewed it, or the hash is wrong. Nothing was changed.",
            file=sys.stderr,
        )
        sys.exit(1)

    repo = EmbeddingMetadataRepository()
    if action == "approve":
        modified = await repo.promote_reviewed_document(
            args.source_document, args.hash, reviewer=args.reviewer, note=args.note,
        )
        outcome_word = "approved"
    else:
        modified = await repo.quarantine_document(
            args.source_document, args.hash, reviewer=args.reviewer, reason=args.reason,
        )
        outcome_word = "rejected"

    await AuditService().record(
        actor_user_id=args.reviewer,
        action=f"kb_document_{outcome_word}",
        resource_type="embeddings_metadata_source_document",
        resource_id=args.source_document,
        outcome="success" if modified else "no_op",
        details={
            "document_hash": args.hash,
            "chunks_updated": modified,
            "evidence_or_reason": args.note if action == "approve" else args.reason,
        },
    )
    print(
        f"{outcome_word.upper()}: {modified} chunk(s) of {args.source_document!r} "
        f"(hash {args.hash[:12]}...) updated. Reviewer: {args.reviewer}. Audit entry recorded."
    )
    if modified == 0:
        print("WARNING: 0 chunks were modified -- check the source_document/hash pair.", file=sys.stderr)


def _add_mutation_args(sub: argparse.ArgumentParser, *, reason_flag: str) -> None:
    sub.add_argument("--source-document", required=True, help="Exact metadata.source_document value.")
    sub.add_argument("--hash", required=True, help="Exact metadata.document_hash value (SHA-256).")
    sub.add_argument("--reviewer", required=True, help="Reviewer identity recorded in the audit trail.")
    sub.add_argument(f"--{reason_flag}", required=True, dest=reason_flag.replace("-", "_"),
                      help="Evidence (approve) or reason (reject), recorded in the audit trail.")
    sub.add_argument("--confirm", action="store_true", help="Required to actually perform the action.")


async def main_async() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("manifest", help="Read-only: build/print the review manifest for matching documents.")
    p_manifest.add_argument("--pattern", default="nyay|sakshya|sanhita", help="Case-insensitive regex over act_name/source_document.")
    p_manifest.set_defaults(func=cmd_manifest)

    p_inspect = sub.add_parser("inspect", help="Read-only: full detail on one document.")
    p_inspect.add_argument("source_document")
    p_inspect.set_defaults(func=cmd_inspect)

    p_approve = sub.add_parser("approve", help="Promote ONE exact (source_document, hash) to review_status=approved.")
    _add_mutation_args(p_approve, reason_flag="note")
    p_approve.set_defaults(func=cmd_approve)

    p_reject = sub.add_parser("reject", help="Quarantine ONE exact (source_document, hash) as review_status=rejected.")
    _add_mutation_args(p_reject, reason_flag="reason")
    p_reject.set_defaults(func=cmd_reject)

    p_correct = sub.add_parser(
        "correct-identity",
        help="Add an immutable correction entry for a prior audit_logs entry recorded under the wrong reviewer.",
    )
    p_correct.add_argument("--original-audit-id", required=True, help="The _id of the audit_logs entry to correct.")
    p_correct.add_argument("--actual-reviewer", required=True, help="The real reviewer identity.")
    p_correct.add_argument("--note", default="Reviewer identity correction.", help="Why this correction is being made.")
    p_correct.set_defaults(func=cmd_correct_identity)

    args = parser.parse_args()
    configure_logging()
    await mongodb.connect()
    try:
        await args.func(args)
    finally:
        await mongodb.close()


if __name__ == "__main__":
    asyncio.run(main_async())
