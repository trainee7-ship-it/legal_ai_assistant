"""Encrypted, verifiable backup and restore of MongoDB + PostgreSQL.

    python scripts/backup_encrypted.py backup  --out storage/backups/app-YYYYmmdd.laibk
    python scripts/backup_encrypted.py restore --bundle storage/backups/app-YYYYmmdd.laibk
    python scripts/backup_encrypted.py verify  --bundle storage/backups/app-YYYYmmdd.laibk
    python scripts/backup_encrypted.py keygen          # prints a new BACKUP_ENCRYPTION_KEY

Connection settings come from the normal environment (MONGODB_URI,
MONGODB_DATABASE, POSTGRESQL_URL) and the key from BACKUP_ENCRYPTION_KEY, so
restoring into a fresh environment is "export the target's env vars, run
restore". Nothing secret is ever printed.

Bundle format: a gzip tar (manifest.json, mongo/*.bson + *.indexes.json,
pg/*.jsonl) encrypted in 1 MiB authenticated chunks (Fernet). Each chunk
carries its sequence number and a final-chunk flag, so truncation, reordering
and tampering are all detected. `restore` refuses a non-empty target unless
--drop is given, and verifies per-collection/table document counts afterwards.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import struct
import sys
import tarfile
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import asyncpg
import bson
from cryptography.fernet import Fernet, InvalidToken
from pymongo import MongoClient

from app.core.config import settings

MAGIC = b"LAIBK1\n"
CHUNK = 1024 * 1024
PG_BATCH = 500


class BackupError(Exception):
    """A backup/restore problem that is safe to show to an operator."""


# --------------------------------------------------------------------------
# Encryption container
# --------------------------------------------------------------------------


def _fernet() -> Fernet:
    key = os.environ.get("BACKUP_ENCRYPTION_KEY", "")
    if not key:
        raise BackupError("BACKUP_ENCRYPTION_KEY is not set (generate one with `keygen`).")
    try:
        return Fernet(key.encode())
    except (ValueError, TypeError):
        raise BackupError("BACKUP_ENCRYPTION_KEY is not a valid Fernet key.") from None


def encrypt_file(source: Path, target: Path, fernet: Fernet) -> str:
    """Encrypts `source` into `target`; returns the sha256 of the plaintext."""
    digest = hashlib.sha256()
    with source.open("rb") as src, target.open("wb") as dst:
        dst.write(MAGIC)
        index = 0
        chunk = src.read(CHUNK)
        while True:
            following = src.read(CHUNK)
            final = not following
            digest.update(chunk)
            plain = struct.pack(">QB", index, 1 if final else 0) + chunk
            token = fernet.encrypt(plain)
            dst.write(struct.pack(">I", len(token)) + token)
            if final:
                break
            index += 1
            chunk = following
    return digest.hexdigest()


def decrypt_file(source: Path, target: Path, fernet: Fernet) -> str:
    """Decrypts `source` into `target`; returns the sha256 of the plaintext."""
    digest = hashlib.sha256()
    with source.open("rb") as src, target.open("wb") as dst:
        if src.read(len(MAGIC)) != MAGIC:
            raise BackupError("Not a backup bundle (bad header).")
        expected, saw_final = 0, False
        while header := src.read(4):
            if saw_final:
                raise BackupError("Bundle has data after its final chunk.")
            (size,) = struct.unpack(">I", header)
            token = src.read(size)
            if len(token) != size:
                raise BackupError("Bundle is truncated.")
            try:
                plain = fernet.decrypt(token)
            except InvalidToken:
                raise BackupError(
                    "Bundle failed authentication (wrong key or corrupted)."
                ) from None
            index, final = struct.unpack(">QB", plain[:9])
            if index != expected:
                raise BackupError("Bundle chunks are out of order or missing.")
            expected += 1
            saw_final = bool(final)
            dst.write(plain[9:])
            digest.update(plain[9:])
        if not saw_final:
            raise BackupError("Bundle is truncated (no final chunk).")
    return digest.hexdigest()


# --------------------------------------------------------------------------
# MongoDB
# --------------------------------------------------------------------------


def dump_mongo(root: Path) -> dict[str, int]:
    client: MongoClient[Any] = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    client.admin.command("ping")
    db = client[settings.mongodb_database]
    (root / "mongo").mkdir(parents=True)
    counts: dict[str, int] = {}
    for name in sorted(db.list_collection_names()):
        count = 0
        with (root / "mongo" / f"{name}.bson").open("wb") as handle:
            for document in db[name].find({}):
                handle.write(bson.BSON.encode(document))
                count += 1
        indexes = [
            {"keys": list(info["key"]), "name": index_name, "unique": bool(info.get("unique"))}
            for index_name, info in db[name].index_information().items()
            if index_name != "_id_"
        ]
        (root / "mongo" / f"{name}.indexes.json").write_text(json.dumps(indexes), encoding="utf-8")
        counts[name] = count
    return counts


def restore_mongo(root: Path, *, drop: bool, preflight_only: bool = False) -> dict[str, int]:
    client: MongoClient[Any] = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    client.admin.command("ping")
    db = client[settings.mongodb_database]
    restored: dict[str, int] = {}
    paths = sorted((root / "mongo").glob("*.bson"))
    for path in paths:
        if db[path.stem].estimated_document_count() and not drop:
            raise BackupError(
                f"MongoDB collection '{path.stem}' is not empty; pass --drop to replace it."
            )
    if preflight_only:
        return restored
    for path in paths:
        name = path.stem
        if drop:
            db[name].drop()
        with path.open("rb") as handle:
            documents = list(bson.decode_file_iter(handle))
        for start in range(0, len(documents), PG_BATCH):
            db[name].insert_many(documents[start : start + PG_BATCH], ordered=True)
        indexes = json.loads((root / "mongo" / f"{name}.indexes.json").read_text(encoding="utf-8"))
        for index in indexes:
            db[name].create_index(
                [tuple(key) for key in index["keys"]], name=index["name"], unique=index["unique"]
            )
        restored[name] = len(documents)
    return restored


# --------------------------------------------------------------------------
# PostgreSQL (portable: no pg_dump binary needed)
# --------------------------------------------------------------------------


async def _pg_tables_in_fk_order(conn: asyncpg.Connection) -> list[str]:
    tables = [
        r["tablename"]
        for r in await conn.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        # Schema bookkeeping is rebuilt by `apply_postgres_migrations.py`.
        if r["tablename"] != "schema_migrations"
    ]
    deps: dict[str, set[str]] = {t: set() for t in tables}
    for row in await conn.fetch(
        """SELECT c.conrelid::regclass::text AS child, c.confrelid::regclass::text AS parent
           FROM pg_constraint c WHERE c.contype = 'f'
             AND c.connamespace = 'public'::regnamespace"""
    ):
        child, parent = row["child"].strip('"'), row["parent"].strip('"')
        if child in deps and parent in deps and child != parent:
            deps[child].add(parent)
    ordered: list[str] = []
    while deps:
        ready = sorted(t for t, parents in deps.items() if parents <= set(ordered))
        if not ready:  # cycle: fall back to name order, constraints may reject
            ready = sorted(deps)
        for table in ready:
            ordered.append(table)
            deps.pop(table)
    return ordered


async def dump_postgres(root: Path) -> dict[str, int]:
    (root / "pg").mkdir(parents=True)
    conn = await asyncpg.connect(settings.postgresql_url)
    counts: dict[str, int] = {}
    try:
        tables = await _pg_tables_in_fk_order(conn)
        (root / "pg" / "_order.json").write_text(json.dumps(tables), encoding="utf-8")
        async with conn.transaction(isolation="repeatable_read", readonly=True):
            for table in tables:
                count = 0
                with (root / "pg" / f"{table}.jsonl").open("w", encoding="utf-8") as handle:
                    async for record in conn.cursor(
                        f'SELECT to_jsonb(t)::text AS j FROM "{table}" t'
                    ):
                        handle.write(record["j"] + "\n")
                        count += 1
                counts[table] = count
    finally:
        await conn.close()
    return counts


async def restore_postgres(
    root: Path, *, drop: bool, preflight_only: bool = False
) -> dict[str, int]:
    order = json.loads((root / "pg" / "_order.json").read_text(encoding="utf-8"))
    conn = await asyncpg.connect(settings.postgresql_url)
    restored: dict[str, int] = {}
    try:
        existing = {
            r["tablename"]
            for r in await conn.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        }
        missing = [t for t in order if t not in existing]
        if missing:
            raise BackupError(
                "Target database lacks tables "
                f"({', '.join(missing[:5])}...): apply migrations first "
                "(scripts/apply_postgres_migrations.py)."
            )
        async with conn.transaction():
            for table in order:
                populated = await conn.fetchval(f'SELECT EXISTS (SELECT 1 FROM "{table}")')
                if populated and not drop:
                    raise BackupError(f"PostgreSQL table '{table}' is not empty; pass --drop.")
            if preflight_only:
                return restored
            if drop:
                joined = ", ".join(f'"{t}"' for t in order)
                await conn.execute(f"TRUNCATE {joined} RESTART IDENTITY CASCADE")
            for table in order:
                lines = (root / "pg" / f"{table}.jsonl").read_text(encoding="utf-8").splitlines()
                for start in range(0, len(lines), PG_BATCH):
                    batch = "[" + ",".join(lines[start : start + PG_BATCH]) + "]"
                    await conn.execute(
                        f'INSERT INTO "{table}" SELECT * FROM jsonb_populate_recordset(NULL::"{table}", $1::jsonb)',
                        batch,
                    )
                restored[table] = len(lines)
    finally:
        await conn.close()
    return restored


# --------------------------------------------------------------------------
# Commands
# --------------------------------------------------------------------------


def _pack(root: Path, manifest: dict[str, Any], tar_path: Path) -> None:
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    with tarfile.open(tar_path, "w:gz") as tar:
        tar.add(root, arcname="bundle")


def _safe_extract(tar_path: Path, destination: Path) -> Path:
    with tarfile.open(tar_path, "r:gz") as tar:
        for member in tar.getmembers():
            target = (destination / member.name).resolve()
            if not str(target).startswith(str(destination.resolve())) or not (
                member.isfile() or member.isdir()
            ):
                raise BackupError("Bundle contains an unsafe path.")
        tar.extractall(destination, filter="data")
    return destination / "bundle"


def cmd_backup(out: Path) -> int:
    fernet = _fernet()
    if out.exists():
        raise BackupError(f"Refusing to overwrite existing backup: {out}")
    with tempfile.TemporaryDirectory() as work_dir:
        root = Path(work_dir) / "bundle"
        root.mkdir()
        started = datetime.now(UTC)
        mongo_counts = dump_mongo(root)
        pg_counts = asyncio.run(dump_postgres(root)) if settings.postgresql_enabled else {}
        manifest = {
            "format": 1,
            "created_at": started.isoformat(),
            "mongo_database": settings.mongodb_database,
            "mongo": mongo_counts,
            "postgres": pg_counts,
        }
        tar_path = Path(work_dir) / "bundle.tar.gz"
        _pack(root, manifest, tar_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        plaintext_sha = encrypt_file(tar_path, out, fernet)
    sidecar = out.with_suffix(out.suffix + ".sha256")
    sidecar.write_text(
        f"{hashlib.sha256(out.read_bytes()).hexdigest()}  {out.name}\nplaintext-sha256 {plaintext_sha}\n",
        encoding="utf-8",
    )
    print(
        f"Backup written: {out.name} ({out.stat().st_size} bytes) "
        f"mongo_docs={sum(mongo_counts.values())} pg_rows={sum(pg_counts.values())}"
    )
    return 0


def _open_bundle(bundle: Path, work_dir: str) -> tuple[Path, dict[str, Any]]:
    fernet = _fernet()
    sidecar = bundle.with_suffix(bundle.suffix + ".sha256")
    if sidecar.exists():
        recorded = sidecar.read_text(encoding="utf-8").split()[0]
        if hashlib.sha256(bundle.read_bytes()).hexdigest() != recorded:
            raise BackupError("Bundle checksum does not match its .sha256 file.")
    tar_path = Path(work_dir) / "bundle.tar.gz"
    decrypt_file(bundle, tar_path, fernet)
    root = _safe_extract(tar_path, Path(work_dir) / "x")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    return root, manifest


def cmd_verify(bundle: Path) -> int:
    with tempfile.TemporaryDirectory() as work_dir:
        _, manifest = _open_bundle(bundle, work_dir)
    print(
        f"Bundle OK: created {manifest['created_at']} "
        f"mongo_docs={sum(manifest['mongo'].values())} pg_rows={sum(manifest['postgres'].values())}"
    )
    return 0


def cmd_restore(bundle: Path, *, drop: bool) -> int:
    with tempfile.TemporaryDirectory() as work_dir:
        root, manifest = _open_bundle(bundle, work_dir)
        # Check BOTH targets before writing to either, so a refusal never
        # leaves one store restored and the other not.
        restore_mongo(root, drop=drop, preflight_only=True)
        if manifest["postgres"]:
            asyncio.run(restore_postgres(root, drop=drop, preflight_only=True))
        mongo = restore_mongo(root, drop=drop)
        postgres = asyncio.run(restore_postgres(root, drop=drop)) if manifest["postgres"] else {}
    if mongo != manifest["mongo"] or postgres != manifest["postgres"]:
        raise BackupError("Restored counts differ from the manifest.")
    print(f"Restore verified: mongo_docs={sum(mongo.values())} pg_rows={sum(postgres.values())}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("keygen")
    backup = sub.add_parser("backup")
    backup.add_argument("--out", type=Path, required=True)
    for name in ("restore", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--bundle", type=Path, required=True)
        if name == "restore":
            p.add_argument("--drop", action="store_true", help="replace non-empty targets")
    args = parser.parse_args(argv)
    try:
        if args.command == "keygen":
            print(Fernet.generate_key().decode())
            return 0
        if args.command == "backup":
            return cmd_backup(args.out)
        if args.command == "verify":
            return cmd_verify(args.bundle)
        return cmd_restore(args.bundle, drop=args.drop)
    except BackupError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except (OSError, asyncpg.PostgresError) as exc:
        print(f"ERROR: {type(exc).__name__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
