"""Copy the knowledge-base collections from one MongoDB to another.

Why this exists (audit finding AUD-001): the Docker API container is wired to
the compose `mongo` service, whose `legal_ai_assistant` database has NO legal
chunks, while the populated KB lives in the host's native MongoDB. The API
therefore answers every legal question "out of KB" even though the code is
fine. This copies exactly the retrieval collections, never user/chat data.

Safety:
  * the SOURCE is only ever read;
  * the default is a DRY RUN that prints what would be copied;
  * a target collection that already holds documents is refused unless
    --allow-nonempty (and then only missing `_id`s are inserted, nothing is
    overwritten or deleted);
  * indexes are recreated from the source's own definitions.

    # inspect
    python scripts/copy_kb_to_mongo.py \
        --source-uri mongodb://127.0.0.1:27017 --target-uri mongodb://127.0.0.1:27018
    # copy (~1.1 GB)
    python scripts/copy_kb_to_mongo.py --source-uri ... --target-uri ... --execute

After copying, restart the API container so its in-memory BM25/ANN indexes load
the chunks, then check `GET /health` reports `bm25_chunks` > 0.
"""

from __future__ import annotations

import argparse
import sys

from pymongo import MongoClient
from pymongo.errors import BulkWriteError

DEFAULT_COLLECTIONS = ("embeddings_metadata", "document_versions", "legal_sources")
BATCH = 500


def _index_specs(collection) -> list[dict]:
    specs = []
    for name, info in collection.index_information().items():
        if name == "_id_":
            continue
        keys = [tuple(k) for k in info["key"]]
        spec: dict = {"name": name, "keys": keys}
        if any(field == "_fts" for field, _ in keys):
            # A text index is stored as (_fts, _ftsx); it can only be recreated
            # from the indexed fields (the `weights` keys) plus its options.
            keys = [(field, "text") for field in info["weights"]] + [
                (field, direction) for field, direction in keys if field not in ("_fts", "_ftsx")
            ]
            spec["keys"] = keys
            for option in ("weights", "default_language", "language_override"):
                if option in info:
                    spec[option] = info[option]
        for option in ("unique", "partialFilterExpression", "sparse", "expireAfterSeconds"):
            if option in info:
                spec[option] = info[option]
        specs.append(spec)
    return specs


def copy_collection(
    source_db, target_db, name: str, *, execute: bool, allow_nonempty: bool
) -> dict:
    src, dst = source_db[name], target_db[name]
    total = src.estimated_document_count()
    existing = dst.estimated_document_count()
    report = {
        "collection": name,
        "source_docs": total,
        "target_docs_before": existing,
        "inserted": 0,
    }
    if existing and not allow_nonempty:
        report["skipped"] = "target not empty (use --allow-nonempty to add missing _ids only)"
        return report
    if not execute:
        report["dry_run"] = True
        return report
    batch: list[dict] = []
    present = set(dst.distinct("_id")) if existing else set()
    for document in src.find(no_cursor_timeout=False).batch_size(BATCH):
        if document["_id"] in present:
            continue
        batch.append(document)
        if len(batch) >= BATCH:
            report["inserted"] += _flush(dst, batch)
            batch = []
    if batch:
        report["inserted"] += _flush(dst, batch)
    for spec in _index_specs(src):
        keys = spec.pop("keys")
        name_ = spec.pop("name")
        dst.create_index([tuple(k) for k in keys], name=name_, **spec)
    report["target_docs_after"] = dst.estimated_document_count()
    return report


def print_identity(label: str, client: MongoClient, database: str, collections: list[str]) -> None:
    """Server + database identity and the size of each collection. Never prints
    the connection string, so credentials cannot leak into logs."""
    host, port = client.address or ("?", "?")
    version = client.server_info().get("version", "?")
    db = client[database]
    print(f"{label}: {host}:{port}  mongod {version}  database {database!r}")
    for name in collections:
        if name in db.list_collection_names():
            stats = db.command("collstats", name)
            print(
                f"    {name}: {stats['count']} docs, {stats['size'] / 1e6:.1f} MB data, "
                f"{stats['storageSize'] / 1e6:.1f} MB on disk"
            )
        else:
            print(f"    {name}: (absent)")


def verify_collection(src, dst, sample: int = 200) -> dict:
    """Counts must match and a random sample of source documents must be
    byte-for-byte equal on the target."""
    src_count, dst_count = src.count_documents({}), dst.count_documents({})
    mismatched = 0
    checked = 0
    for document in src.aggregate([{"$sample": {"size": sample}}]):
        checked += 1
        if dst.find_one({"_id": document["_id"]}) != document:
            mismatched += 1
    return {
        "source_count": src_count,
        "target_count": dst_count,
        "sample_checked": checked,
        "sample_mismatched": mismatched,
        "ok": src_count == dst_count and mismatched == 0,
    }


def _flush(collection, batch: list[dict]) -> int:
    try:
        return len(collection.insert_many(batch, ordered=False).inserted_ids)
    except BulkWriteError as exc:  # duplicates from a concurrent writer are fine
        return int(exc.details.get("nInserted", 0))


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source-uri", required=True)
    parser.add_argument("--target-uri", required=True)
    parser.add_argument("--database", default="legal_ai_assistant")
    parser.add_argument("--collections", nargs="+", default=list(DEFAULT_COLLECTIONS))
    parser.add_argument("--execute", action="store_true", help="actually copy (default: dry run)")
    parser.add_argument("--allow-nonempty", action="store_true")
    args = parser.parse_args()
    if args.source_uri.rstrip("/") == args.target_uri.rstrip("/"):
        print("source and target are the same server; refusing", file=sys.stderr)
        return 2
    source = MongoClient(args.source_uri, serverSelectionTimeoutMS=5000)
    target = MongoClient(args.target_uri, serverSelectionTimeoutMS=5000)
    print_identity("SOURCE (read only)", source, args.database, args.collections)
    print_identity("TARGET (written only with --execute)", target, args.database, args.collections)
    failed = False
    for name in args.collections:
        report = copy_collection(
            source[args.database],
            target[args.database],
            name,
            execute=args.execute,
            allow_nonempty=args.allow_nonempty,
        )
        if args.execute and "skipped" not in report:
            report["verification"] = verify_collection(
                source[args.database][name], target[args.database][name]
            )
            failed = failed or not report["verification"]["ok"]
        print(report, flush=True)
    if not args.execute:
        print("dry run only; re-run with --execute to copy")
    else:
        print(
            "rollback (target collections were empty before the copy): "
            f"drop only {', '.join(args.collections)} in database {args.database!r} on the target"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
