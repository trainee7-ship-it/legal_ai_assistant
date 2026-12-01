"""Apply database/postgresql/NNN_*.sql in order, exactly once each.

    python scripts/apply_postgres_migrations.py            # uses POSTGRESQL_URL
    python scripts/apply_postgres_migrations.py --status   # list applied/pending

Safe to re-run and to run concurrently (a session-level advisory lock
serialises runners). Every file is applied in its own transaction and
recorded in `schema_migrations` with a checksum; a recorded file whose
contents later change aborts the run rather than silently diverging.
The connection string is read from the environment and never printed.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import sys
from pathlib import Path

import asyncpg

from app.core.config import settings

MIGRATIONS_DIR = Path(__file__).resolve().parents[1] / "database" / "postgresql"
_LOCK_KEY = 7_265_000_001  # arbitrary, stable per-application advisory lock id

_BOOTSTRAP = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version    text PRIMARY KEY,
    checksum   text NOT NULL,
    applied_at timestamptz NOT NULL DEFAULT now()
)
"""


def discover(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    """Numbered migration files only (`001_*.sql` ...), in order."""
    return sorted(p for p in directory.glob("[0-9][0-9][0-9]_*.sql"))


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def apply_migrations(
    dsn: str, directory: Path = MIGRATIONS_DIR, *, dry_run: bool = False
) -> list[str]:
    """Returns the versions applied by this call (empty when up to date)."""
    conn = await asyncpg.connect(dsn)
    applied_now: list[str] = []
    try:
        await conn.execute("SELECT pg_advisory_lock($1)", _LOCK_KEY)
        await conn.execute(_BOOTSTRAP)
        recorded = {
            row["version"]: row["checksum"]
            for row in await conn.fetch("SELECT version, checksum FROM schema_migrations")
        }
        for path in discover(directory):
            digest = checksum(path)
            if path.name in recorded:
                if recorded[path.name] != digest:
                    raise RuntimeError(
                        f"Migration {path.name} was modified after being applied; "
                        "add a new numbered migration instead of editing an applied one."
                    )
                continue
            if dry_run:
                applied_now.append(path.name)
                continue
            # The files carry their own BEGIN/COMMIT; executing the script as
            # one simple-query message keeps each file atomic and rolls the
            # whole file back on the first error.
            await conn.execute(path.read_text(encoding="utf-8"))
            await conn.execute(
                "INSERT INTO schema_migrations (version, checksum) VALUES ($1, $2)",
                path.name,
                digest,
            )
            applied_now.append(path.name)
    finally:
        await conn.execute("SELECT pg_advisory_unlock($1)", _LOCK_KEY)
        await conn.close()
    return applied_now


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--status", action="store_true", help="show pending migrations, change nothing"
    )
    args = parser.parse_args()
    if not settings.postgresql_url:
        print("POSTGRESQL_URL is not configured.", file=sys.stderr)
        return 2
    try:
        versions = asyncio.run(apply_migrations(settings.postgresql_url, dry_run=args.status))
    except (OSError, asyncpg.PostgresError, RuntimeError) as exc:
        # `type(exc).__name__` only: asyncpg messages can embed host/user.
        print(
            f"Migration failed: {type(exc).__name__}: {exc}"
            if isinstance(exc, RuntimeError)
            else f"Migration failed: {type(exc).__name__}",
            file=sys.stderr,
        )
        return 1
    label = "pending" if args.status else "applied"
    print(f"{label}: {', '.join(versions) if versions else 'none (up to date)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
