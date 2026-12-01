import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import structlog
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo.errors import PyMongoError

from app.core.config import settings
from app.models.collections import CHATS, CONVERSATION_MEMORY, INTENT_EVENTS, QUERY_LOGS, USERS

log = structlog.get_logger(__name__)

_PING_TIMEOUT_SECONDS = 3.0


class MongoDB:
    def __init__(self) -> None:
        self._client: AsyncIOMotorClient[Any] | None = None

    async def connect(self) -> None:
        if self._client is None:
            self._client = AsyncIOMotorClient(settings.mongodb_uri, uuidRepresentation="standard")

    async def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    @property
    def db(self) -> AsyncIOMotorDatabase[Any]:
        if self._client is None:
            raise RuntimeError("MongoDB client is not connected.")
        return self._client[settings.mongodb_database]

    async def ping(self) -> bool:
        """Whether the database is reachable. Never raises -- this backs
        `/health`, which must report a degraded database rather than 500.

        Narrow to the driver's own error base plus the `RuntimeError` raised by
        `db` when `connect()` was never called: anything else coming out of a
        one-word `ping` command is a bug in this process, and reporting it as
        "database down" would send an operator to investigate the wrong host.
        """
        try:
            # Bounded: with the server down the driver would otherwise wait out
            # its 30s server-selection timeout, leaving readiness probes (and
            # the load balancer behind them) hanging instead of failing fast.
            await asyncio.wait_for(self.db.command("ping"), timeout=_PING_TIMEOUT_SECONDS)
        except (PyMongoError, OSError, RuntimeError, TimeoutError) as exc:
            log.warning("mongodb_ping_failed", error=str(exc), error_type=type(exc).__name__)
            return False
        return True


mongodb = MongoDB()

# Collections that store raw user message text for analytics purposes and are
# therefore subject to `settings.analytics_retention_days` (Part 58 issue 25).
# Deliberately does NOT include `chats` -- that IS the user's own conversation
# history, which they read back through `/history` and delete themselves via
# `DELETE /session`; expiring it out from under them would be data loss, not
# data hygiene.
_RETENTION_COLLECTIONS = ("query_logs", "intent_events")
_RETENTION_INDEX_NAME = "created_at_retention_ttl"


async def ensure_retention_indexes() -> list[str]:
    """Applies the configured analytics retention window as a MongoDB TTL
    index on `created_at`, and returns the collections it was applied to.

    A no-op when `analytics_retention_days` is 0 (the default) -- existing
    deployments keep their current "retain everything" behaviour until an
    operator sets a policy. Changing the configured window recreates the
    index, since MongoDB will not silently alter an existing TTL.
    """
    days = settings.analytics_retention_days
    if days <= 0:
        return []
    applied: list[str] = []
    expire_seconds = days * 24 * 3600
    for name in _RETENTION_COLLECTIONS:
        collection = mongodb.db[name]
        existing = await collection.index_information()
        current = existing.get(_RETENTION_INDEX_NAME)
        if current is not None and current.get("expireAfterSeconds") == expire_seconds:
            continue
        if current is not None:
            await collection.drop_index(_RETENTION_INDEX_NAME)
        await collection.create_index(
            "created_at", name=_RETENTION_INDEX_NAME, expireAfterSeconds=expire_seconds
        )
        applied.append(name)
    return applied


# (collection, key field, unique). Idempotent: `create_index` is a no-op when an
# identical index already exists.
_CORE_INDEXES: tuple[tuple[str, str, bool], ...] = (
    # Account identity. Registration is check-then-insert, so without this a
    # burst of concurrent sign-ups for one email creates several accounts.
    (USERS, "email", True),
    # Per-session reads/erasure (`/history`, `DELETE /session`, `/me/data`).
    (CHATS, "session_id", False),
    (QUERY_LOGS, "session_id", False),
    (INTENT_EVENTS, "session_id", False),
    (CONVERSATION_MEMORY, "owner_user_id", False),
)


async def ensure_core_indexes() -> list[str]:
    """Creates the indexes the request paths depend on and returns the
    `collection.field` names it ensured.

    A failure on one index (for example a unique index over data that already
    holds duplicates) is logged loudly and does not stop the others -- or
    startup: the operator must de-duplicate and restart, but a running API is
    better than none.
    """
    ensured: list[str] = []
    for collection_name, field, unique in _CORE_INDEXES:
        collection = mongodb.db[collection_name]
        try:
            # MongoDB rejects an otherwise identical index when an older
            # deployment created it under an explicit name (for example
            # ``uniq_email`` instead of the driver's default ``email_1``).
            # Index identity is its key/options, not its display name, so
            # recognise the existing equivalent before calling create_index.
            index_information = getattr(collection, "index_information", None)
            if index_information is not None:
                existing = await index_information()
                equivalent = any(
                    info.get("key") == [(field, 1)] and bool(info.get("unique", False)) == unique
                    for info in existing.values()
                )
                if equivalent:
                    ensured.append(f"{collection_name}.{field}")
                    continue
            await collection.create_index(field, unique=unique)
        except PyMongoError as exc:
            log.error(
                "core_index_creation_failed",
                collection=collection_name,
                field=field,
                unique=unique,
                error=str(exc),
            )
            continue
        ensured.append(f"{collection_name}.{field}")
    return ensured


@asynccontextmanager
async def mongo_session() -> AsyncIterator[AsyncIOMotorDatabase[Any]]:
    yield mongodb.db
