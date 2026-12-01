"""Who owns a conversation, decided once, in shared storage.

Conversation memory is a cached, whole-document upsert, so two workers handling
the first request of a session could each write themselves as owner. This store
is insert-only on a unique key instead: PostgreSQL when it is enabled, MongoDB
otherwise, and never one as a fallback for the other (two stores could name two
owners).

Every failure is a 503: an unknown owner is never treated as "unclaimed". The
one exception is a development/test process whose database client was never
connected, which reports `OwnershipStoreNotConnected`.
"""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any, TypeVar

import structlog
from pymongo.errors import DuplicateKeyError

from app.core.config import settings
from app.core.exceptions import ServiceUnavailableError
from app.database.mongodb import mongodb
from app.database.postgresql import postgresql
from app.models.collections import CHATS, LEGAL_DRAFTS, SESSION_OWNERS, UPLOADED_DOCUMENTS

log = structlog.get_logger(__name__)

_T = TypeVar("_T")


class OwnershipStoreNotConnected(Exception):
    """Development/test only: there is no database to hold claims."""


class SessionOwnershipRepository:
    async def find(self, session_id: str) -> dict[str, Any] | None:
        """`{"user_id": ..., "origin": ...}` or `None` when unclaimed."""

        async def run() -> dict[str, Any] | None:
            if settings.postgresql_enabled:
                async with postgresql.acquire() as connection:
                    row = await connection.fetchrow(
                        "SELECT user_id, origin FROM ai_session_owners WHERE session_id=$1",
                        session_id,
                    )
                return dict(row) if row is not None else None
            document = await mongodb.db[SESSION_OWNERS].find_one({"_id": session_id})
            if document is None:
                return None
            return {"user_id": document["user_id"], "origin": document.get("origin", "")}

        return await self._guarded("find", run)

    async def claim(self, session_id: str, user_id: str, origin: str) -> dict[str, Any]:
        """Atomically claims an unclaimed session and returns the owner record
        that now stands -- the caller's, or whoever got there first."""

        async def run() -> None:
            if settings.postgresql_enabled:
                async with postgresql.acquire() as connection:
                    await connection.execute(
                        "INSERT INTO ai_session_owners (session_id, user_id, origin) "
                        "VALUES ($1, $2, $3) ON CONFLICT (session_id) DO NOTHING",
                        session_id,
                        user_id,
                        origin,
                    )
                return
            try:
                await mongodb.db[SESSION_OWNERS].insert_one(
                    {
                        "_id": session_id,
                        "user_id": user_id,
                        "origin": origin,
                        "claimed_at": datetime.now(UTC),
                    }
                )
            except DuplicateKeyError:
                pass

        await self._guarded("claim", run)
        owner = await self.find(session_id)
        if owner is None:
            raise ServiceUnavailableError(
                "Session ownership could not be established; please retry."
            )
        return owner

    async def has_foreign_records(self, session_id: str, user_id: str | None) -> bool:
        """Whether anything stored under this session is not stamped with
        `user_id` -- ownerless or someone else's. Such a session cannot be
        claimed where ownerless records fail closed."""

        async def run() -> bool:
            if settings.postgresql_enabled:
                async with postgresql.acquire() as connection:
                    found = await connection.fetchval(
                        "SELECT EXISTS(SELECT 1 FROM ai_chat_turns "
                        "WHERE session_id=$1 AND user_id IS DISTINCT FROM $2) "
                        "OR EXISTS(SELECT 1 FROM ai_legal_drafts "
                        "WHERE session_id=$1 AND user_id IS DISTINCT FROM $2)",
                        session_id,
                        user_id,
                    )
                if found:
                    return True
            # MongoDB is checked in both modes: uploads always live there, and
            # chat history falls back to it when a PostgreSQL write fails.
            for collection, session_field, owner_field in (
                (CHATS, "session_id", "user_id"),
                (LEGAL_DRAFTS, "session_id", "user_id"),
                (UPLOADED_DOCUMENTS, "owner_session_id", "owner_user_id"),
            ):
                # `$ne` also matches a missing field, and `{"$ne": None}`
                # matches only a stamped one.
                if await mongodb.db[collection].find_one(
                    {session_field: session_id, owner_field: {"$ne": user_id}}
                    if user_id
                    else {session_field: session_id},
                    {"_id": 1},
                ):
                    return True
            return False

        return await self._guarded("has_foreign_records", run)

    async def list_session_ids(self, user_id: str) -> list[str]:
        async def run() -> list[str]:
            if settings.postgresql_enabled:
                async with postgresql.acquire() as connection:
                    rows = await connection.fetch(
                        "SELECT session_id FROM ai_session_owners WHERE user_id=$1", user_id
                    )
                return [str(row["session_id"]) for row in rows]
            cursor = mongodb.db[SESSION_OWNERS].find({"user_id": user_id}, {"_id": 1})
            return [str(document["_id"]) async for document in cursor]

        return await self._guarded("list_session_ids", run)

    async def delete_by_user(self, user_id: str) -> int:
        async def run() -> int:
            if settings.postgresql_enabled:
                async with postgresql.acquire() as connection:
                    tag = await connection.execute(
                        "DELETE FROM ai_session_owners WHERE user_id=$1", user_id
                    )
                return int(tag.rsplit(" ", 1)[-1])
            result = await mongodb.db[SESSION_OWNERS].delete_many({"user_id": user_id})
            return int(result.deleted_count)

        return await self._guarded("delete_by_user", run)

    async def _guarded(self, operation: str, run: Callable[[], Awaitable[_T]]) -> _T:
        try:
            return await run()
        except Exception as exc:
            # `RuntimeError` is the driver wrappers' "never connected".
            if isinstance(exc, RuntimeError) and settings.environment in {"development", "test"}:
                raise OwnershipStoreNotConnected(str(exc)) from exc
            log.error(
                "session_ownership_store_failed",
                operation=operation,
                error_type=type(exc).__name__,
            )
            raise ServiceUnavailableError(
                "Session storage is temporarily unavailable; please retry."
            ) from exc
