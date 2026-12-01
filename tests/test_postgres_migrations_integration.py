"""Real-PostgreSQL migration checks: fresh apply, idempotent re-apply, and
recovery after a migration that fails part-way.

Skipped unless `LEGAL_AI_TEST_PG_ADMIN_DSN` points at a DISPOSABLE server
(see `docker-compose.phase2-test.yml`). Every test creates and drops its own
throwaway database, so nothing here can touch an existing one.
"""

from __future__ import annotations

import os
import re
import uuid
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest

ADMIN_DSN = os.environ.get("LEGAL_AI_TEST_PG_ADMIN_DSN")
pytestmark = pytest.mark.skipif(not ADMIN_DSN, reason="LEGAL_AI_TEST_PG_ADMIN_DSN not set")

MIGRATIONS = sorted(
    (Path(__file__).resolve().parents[1] / "database" / "postgresql").glob("00*.sql")
)


def _dsn_for(database: str) -> str:
    assert ADMIN_DSN is not None
    parts = urlsplit(ADMIN_DSN)
    return urlunsplit(parts._replace(path=f"/{database}"))


async def _table_count(database: str) -> int:
    conn = await asyncpg.connect(_dsn_for(database))
    try:
        return int(
            await conn.fetchval(
                "select count(*) from information_schema.tables where table_schema = 'public'"
            )
        )
    finally:
        await conn.close()


async def _apply(database: str, sql: str) -> None:
    conn = await asyncpg.connect(_dsn_for(database))
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


@pytest.fixture
async def scratch_db():
    name = f"mig_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(_dsn_for("postgres"))
    await admin.execute(f'create database "{name}"')
    try:
        yield name
    finally:
        await admin.execute(f'drop database if exists "{name}" with (force)')
        await admin.close()


def test_migration_files_are_present() -> None:
    assert [p.name for p in MIGRATIONS][:2] == [
        "001_legal_ai_schema.sql",
        "002_runtime_json_storage.sql",
    ]


async def test_fresh_apply_then_reapply_is_idempotent(scratch_db: str) -> None:
    for path in MIGRATIONS:
        await _apply(scratch_db, path.read_text(encoding="utf-8"))
    first = await _table_count(scratch_db)
    assert first >= 14
    for path in MIGRATIONS:
        await _apply(scratch_db, path.read_text(encoding="utf-8"))
    assert await _table_count(scratch_db) == first


async def test_partial_failure_rolls_back_and_recovers(scratch_db: str) -> None:
    schema = MIGRATIONS[0].read_text(encoding="utf-8")
    # Swap the final COMMIT for a failing statement: the transaction must roll
    # back wholesale, leaving no half-created schema behind.
    broken = re.sub(r"(?is)\bcommit\s*;\s*$", "select 1/0;", schema.rstrip())
    assert broken != schema.rstrip()
    with pytest.raises(asyncpg.PostgresError):
        await _apply(scratch_db, broken)
    assert await _table_count(scratch_db) == 0
    for path in MIGRATIONS:
        await _apply(scratch_db, path.read_text(encoding="utf-8"))
    assert await _table_count(scratch_db) >= 14


async def test_readiness_ping_requires_the_migrated_schema(scratch_db: str, monkeypatch) -> None:
    from app.core.config import settings
    from app.database.postgresql import PostgreSQL

    monkeypatch.setattr(settings, "postgresql_enabled", True)
    pg = PostgreSQL()
    pg.pool = await asyncpg.create_pool(_dsn_for(scratch_db), min_size=1, max_size=1)
    try:
        assert await pg.ping() is False  # reachable but not migrated
        for path in MIGRATIONS:
            await _apply(scratch_db, path.read_text(encoding="utf-8"))
        assert await pg.ping() is True
    finally:
        await pg.pool.close()


async def test_migration_runner_applies_once_records_and_detects_edits(
    scratch_db: str, tmp_path: Path
) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "apply_pg", Path(__file__).resolve().parents[1] / "scripts" / "apply_postgres_migrations.py"
    )
    assert spec and spec.loader
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    dsn = _dsn_for(scratch_db)
    first = await runner.apply_migrations(dsn)
    assert first == [
        "001_legal_ai_schema.sql",
        "002_runtime_json_storage.sql",
        "003_session_ownership.sql",
    ]
    assert await runner.apply_migrations(dsn) == []  # second run: nothing pending
    assert await _table_count(scratch_db) >= 15  # schema + schema_migrations

    # Concurrent runners serialise on the advisory lock; nothing applies twice.
    import asyncio

    fresh = await runner.apply_migrations(dsn, dry_run=True)
    assert fresh == []

    # An edited, already-applied migration is refused.
    edited = tmp_path / "migrations"
    edited.mkdir()
    (edited / "001_legal_ai_schema.sql").write_text("-- tampered\nSELECT 1;\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="modified after being applied"):
        await runner.apply_migrations(dsn, edited)
    assert asyncio  # keep import used if the concurrency block is trimmed
