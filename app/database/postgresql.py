"""Shared async PostgreSQL connection pool for transactional application data."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import asyncpg
import structlog

from app.core.config import settings

log = structlog.get_logger(__name__)

# Tables the running application reads/writes (database/postgresql/001 + 002).
# Readiness requires all of them, i.e. that migrations have been applied.
REQUIRED_TABLES: tuple[str, ...] = (
    "ai_users",
    "ai_chat_sessions",
    "ai_drafts",
    "ai_feedback",
    "ai_chat_turns",
    "ai_conversation_states",
    "ai_legal_drafts",
    "ai_legal_draft_versions",
)


class PostgreSQL:
    def __init__(self) -> None:
        self.pool: asyncpg.Pool | None = None
        self._lock: asyncio.Lock | None = None

    @property
    def lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def connect(self) -> None:
        if not settings.postgresql_enabled or self.pool is not None:
            return
        async with self.lock:
            if not settings.postgresql_enabled or self.pool is not None:
                return
            try:
                self.pool = await asyncpg.create_pool(
                    dsn=settings.postgresql_url,
                    min_size=settings.postgresql_pool_min_size,
                    max_size=settings.postgresql_pool_max_size,
                    command_timeout=30,
                )
                log.info("postgresql_connected")
            except Exception as exc:  # noqa: BLE001
                self.pool = None
                log.warning("postgresql_connection_failed", error=str(exc))

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None

    async def ping(self) -> bool:
        if not settings.postgresql_enabled:
            return True
        if self.pool is None:
            await self.connect()
        if self.pool is None:
            return False
        try:
            # Reachable AND migrated: a server that answers `SELECT 1` but has
            # no schema (fresh volume, migrations not applied) would otherwise
            # report ready and then fail every real request with
            # `UndefinedTableError`.
            present = await asyncio.wait_for(
                self.pool.fetchval(
                    "SELECT bool_and(to_regclass(t) IS NOT NULL) FROM unnest($1::text[]) AS t",
                    list(REQUIRED_TABLES),
                ),
                timeout=3.0,
            )
            return bool(present)
        except Exception:  # noqa: BLE001 - health checks return state, never crash
            return False

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[asyncpg.Connection[Any]]:
        if self.pool is None and settings.postgresql_enabled:
            await self.connect()
        if self.pool is None:
            raise RuntimeError("PostgreSQL is enabled but its pool is not connected")
        async with self.pool.acquire() as connection:
            yield connection


postgresql = PostgreSQL()
