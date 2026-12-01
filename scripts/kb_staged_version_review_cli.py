"""Human review of a staged re-chunk CANDIDATE (`IndexingPipeline.index_file
(..., activate=False)`, Part 29, 2026-09-29) -- e.g. the IT Act ss.65/66/67
chunk-boundary fix.

Unlike `scripts/kb_review_cli.py` (approve/reject by exact `(source_document,
document_hash)`), a re-chunk candidate of an ALREADY-APPROVED source shares
BOTH values with the version it is meant to replace -- that pair cannot
safely disambiguate the two here. This script instead keys on the
candidate's own unique `document_id` (printed by the ingestion run, and
visible via `manifest` below), which only ever identifies the ONE staged
version.

Usage:
    python scripts/kb_staged_version_review_cli.py manifest --document-id <id>   # read-only
    python scripts/kb_staged_version_review_cli.py activate --document-id <id> --reviewer <email> --confirm
    python scripts/kb_staged_version_review_cli.py discard  --document-id <id> --reviewer <email> --reason "..." --confirm
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.exceptions import BadRequestError  # noqa: E402
from app.core.logger import configure_logging  # noqa: E402
from app.database.mongodb import mongodb  # noqa: E402
from app.models.collections import EMBEDDINGS_METADATA  # noqa: E402
from app.rag.pipeline import IndexingPipeline  # noqa: E402
from app.services.phase3 import AuditService  # noqa: E402


async def cmd_manifest(args: argparse.Namespace) -> None:
    coll = mongodb.db[EMBEDDINGS_METADATA]
    rows = [row async for row in coll.find({"document_id": args.document_id})]
    if not rows:
        print(f"No chunks found for document_id={args.document_id!r}.", file=sys.stderr)
        sys.exit(1)
    first = rows[0]["metadata"]
    sections = sorted(
        {r["metadata"].get("section_number") for r in rows if r["metadata"].get("section_number")},
        key=lambda s: (len(s), s),
    )
    print(f"document_id: {args.document_id}")
    print(f"source_document: {first.get('source_document')}")
    print(f"document_hash: {first.get('document_hash')}")
    print(f"document_status (all chunks should match): {sorted({r['metadata'].get('document_status') for r in rows})}")
    print(f"review_status: {sorted({r['metadata'].get('review_status') for r in rows})}")
    print(f"chunk_count: {len(rows)}")
    print(f"distinct section_numbers ({len(sections)}): {sections}")
    print(f"source_url: {first.get('source_url')}")
    print(f"version_label: {first.get('version_label')}")


async def cmd_activate(args: argparse.Namespace) -> None:
    if not args.confirm:
        print("Refusing: --confirm was not passed. Nothing was changed.", file=sys.stderr)
        sys.exit(2)
    pipeline = IndexingPipeline()
    try:
        result = await pipeline.activate_staged_version(args.document_id)
    except BadRequestError as exc:
        print(f"Refusing: {exc}", file=sys.stderr)
        sys.exit(1)
    await AuditService().record(
        actor_user_id=args.reviewer, action="kb_staged_version_activated",
        resource_type="embeddings_metadata_document_id", resource_id=args.document_id,
        outcome="success", details=result,
    )
    print(f"ACTIVATED: {result}. Reviewer: {args.reviewer}. Audit entry recorded.")
    print(
        "NOTE: chunks are now document_status='active' but still review_status='needs_review' -- "
        "still excluded from chat retrieval until a separate `scripts/kb_review_cli.py approve` "
        "(or equivalent) call sets review_status='approved'."
    )


async def cmd_discard(args: argparse.Namespace) -> None:
    if not args.confirm:
        print("Refusing: --confirm was not passed. Nothing was changed.", file=sys.stderr)
        sys.exit(2)
    pipeline = IndexingPipeline()
    try:
        result = await pipeline.discard_staged_version(args.document_id)
    except BadRequestError as exc:
        print(f"Refusing: {exc}", file=sys.stderr)
        sys.exit(1)
    await AuditService().record(
        actor_user_id=args.reviewer, action="kb_staged_version_discarded",
        resource_type="embeddings_metadata_document_id", resource_id=args.document_id,
        outcome="success", details={**result, "reason": args.reason},
    )
    print(f"DISCARDED: {result}. Reviewer: {args.reviewer}. Reason: {args.reason}. Audit entry recorded.")


async def _run(args: argparse.Namespace) -> None:
    configure_logging()
    await mongodb.connect()
    try:
        await args.handler(args)
    finally:
        await mongodb.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_manifest = sub.add_parser("manifest", help="Read-only: chunk/section coverage for one staged document_id.")
    p_manifest.add_argument("--document-id", required=True)
    p_manifest.set_defaults(handler=cmd_manifest)

    p_activate = sub.add_parser("activate", help="Promote ONE staged document_id to document_status='active'.")
    p_activate.add_argument("--document-id", required=True)
    p_activate.add_argument("--reviewer", required=True)
    p_activate.add_argument("--confirm", action="store_true")
    p_activate.set_defaults(handler=cmd_activate)

    p_discard = sub.add_parser("discard", help="Delete ONE staged document_id's chunks/version/document row.")
    p_discard.add_argument("--document-id", required=True)
    p_discard.add_argument("--reviewer", required=True)
    p_discard.add_argument("--reason", required=True)
    p_discard.add_argument("--confirm", action="store_true")
    p_discard.set_defaults(handler=cmd_discard)

    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
