"""Restore a Mongo backup into a NAMED target database, safely.

Works without the MongoDB Database Tools (`mongorestore`): it decodes the .bson
files with the `bson` module that ships with pymongo.

Safety properties (a restore is the most dangerous routine operation on a
legal-records database, so every one of these is enforced, not advisory):

* The source backup is checksum-verified (`verify_mongo_backup`) BEFORE a single
  document is written. A corrupt or truncated backup restores nothing.
* The target database must be named explicitly (`--target-database`). Restoring
  into the application's live database (`MONGODB_DATABASE`) additionally needs
  `--allow-live-database`; restoring INTO it with `--drop` is the "replace live
  data" operation and is refused without that flag.
* A non-empty target collection is skipped, never merged into, unless `--drop`.
* Documents stream in batches (the embeddings collection is ~1 GB).
* After each collection the target count is compared with the manifest count;
  any mismatch fails the run (exit 2).

Two backup layouts are accepted: the checksummed layout written by
`scripts/backup_mongo.py` (`<root>/manifest.json` + `<root>/<db>/<coll>.bson`),
and a raw `mongodump` directory (`--dump-dir`, no checksums).

Usage:
    # rehearse into a scratch database (never touches live data)
    python scripts/restore_mongo_backup.py --backup storage/backups/mongo-2026... \\
        --target-database legal_ai_restore_drill --dry-run
    python scripts/restore_mongo_backup.py --backup ... --target-database legal_ai_restore_drill

    # real recovery into the live database (stop the application first)
    python scripts/restore_mongo_backup.py --backup ... \\
        --target-database legal_ai_assistant --allow-live-database --drop

Afterwards provision indexes for the target:
    MONGODB_DATABASE=<target> python scripts/create_indexes.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import bson
from pymongo import MongoClient

sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_mongo_backup import verify_backup

from app.core.config import settings

BATCH_SIZE = 500


def _batches(path: Path):
    batch: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        for document in bson.decode_file_iter(handle):
            batch.append(document)
            if len(batch) >= BATCH_SIZE:
                yield batch
                batch = []
    if batch:
        yield batch


def restore_collection(
    db: Any, path: Path, *, drop: bool, dry_run: bool, expected: int | None
) -> tuple[str, int, str, bool]:
    """Returns (name, inserted, note, ok)."""
    name = path.stem
    collection = db[name]
    existing = collection.count_documents({})
    if existing and not drop:
        return name, 0, f"SKIPPED -- target already holds {existing} documents (use --drop)", True
    if dry_run:
        return (
            name,
            0,
            f"would restore {expected if expected is not None else '?'} (existing {existing})",
            True,
        )
    if drop and existing:
        collection.drop()
    inserted = 0
    for batch in _batches(path):
        collection.insert_many(batch, ordered=False)
        inserted += len(batch)
    final = collection.count_documents({})
    ok = expected is None or final == expected
    note = f"restored {inserted}" + (
        "" if ok else f" -- COUNT MISMATCH target={final} manifest={expected}"
    )
    return name, inserted, note, ok


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--backup", type=Path, help="backup root written by scripts/backup_mongo.py"
    )
    parser.add_argument("--dump-dir", type=Path, help="raw mongodump <db> directory (no checksums)")
    parser.add_argument("--target-database", required=True)
    parser.add_argument("--allow-live-database", action="store_true")
    parser.add_argument("--drop", action="store_true", help="replace non-empty target collections")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    live = settings.mongodb_database
    if args.target_database == live and not args.allow_live_database:
        print(
            f"REFUSED: target {args.target_database!r} is the application's live database. "
            "Restore into a scratch database first, or pass --allow-live-database after stopping the app.",
            file=sys.stderr,
        )
        return 3
    if bool(args.backup) == bool(args.dump_dir):
        print("Give exactly one of --backup or --dump-dir.", file=sys.stderr)
        return 1

    expected_counts: dict[str, int] = {}
    if args.backup:
        try:
            summary = verify_backup(args.backup)
        except (ValueError, OSError, KeyError) as exc:
            print(
                f"REFUSED: backup failed verification ({exc}); nothing was written.",
                file=sys.stderr,
            )
            return 4
        manifest = json.loads((args.backup / "manifest.json").read_text(encoding="utf-8"))
        dump_dir = args.backup / manifest["database"]
        expected_counts = {c["name"]: c["documents"] for c in manifest["collections"]}
        print(
            f"Backup verified: {summary['collections']} collections, {summary['documents']} documents."
        )
    else:
        dump_dir = args.dump_dir
        if not dump_dir.is_dir():
            print(f"No dump directory at {dump_dir}", file=sys.stderr)
            return 1
        print("WARNING: raw dump without checksums; integrity is not verified.")

    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    client.admin.command("ping")
    db = client[args.target_database]
    print(f"Target: database {args.target_database!r}  (live database is {live!r})")
    print(f"Source: {dump_dir}\n")

    total = 0
    failed = False
    for path in sorted(dump_dir.glob("*.bson")):
        name, inserted, note, ok = restore_collection(
            db, path, drop=args.drop, dry_run=args.dry_run, expected=expected_counts.get(path.stem)
        )
        total += inserted
        failed |= not ok
        print(f"  {name:<30} {note}")
    print(f"\n{'Dry run complete' if args.dry_run else f'Restored {total} documents'}.")
    if failed:
        print("FAILED: one or more collections did not match the manifest.", file=sys.stderr)
        return 2
    if not args.dry_run:
        print(f"Next: MONGODB_DATABASE={args.target_database} python scripts/create_indexes.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
