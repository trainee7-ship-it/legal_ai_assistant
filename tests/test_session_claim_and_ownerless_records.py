"""First-claim of a session is atomic in shared storage, and records without an
established owner are closed in production. The same race against real MongoDB
and PostgreSQL is in `test_usage_limits_live.py`."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.api import history as history_api
from app.core.config import settings
from app.core.exceptions import ForbiddenError, ServiceUnavailableError, UnauthorizedError
from app.drafting.engine import LegalDraftEngine
from app.memory import store as store_module
from app.memory.store import ConversationMemoryStore
from app.repositories.session_ownership import SessionOwnershipRepository
from app.schemas.drafting import DraftHistoryRequest
from app.services.document_service import ensure_document_access
from app.services.draft_management import ensure_draft_access


class _Claims:
    """Insert-if-absent, yielding to the event loop like a network store."""

    def __init__(self, foreign: bool = False) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.foreign = foreign

    async def find(self, session_id: str) -> dict[str, Any] | None:
        await asyncio.sleep(0)
        return self.rows.get(session_id)

    async def claim(self, session_id: str, user_id: str, origin: str) -> dict[str, Any]:
        await asyncio.sleep(0)
        return self.rows.setdefault(session_id, {"user_id": user_id, "origin": origin})

    async def has_foreign_records(self, session_id: str, user_id: str | None) -> bool:
        await asyncio.sleep(0)
        return self.foreign


class _Memory:
    def __init__(self, rows: dict[str, dict[str, Any]] | None = None) -> None:
        self.rows = rows or {}

    async def find_by_session(self, session_id: str) -> dict[str, Any] | None:
        await asyncio.sleep(0)
        return self.rows.get(session_id)

    async def upsert_by_session(self, session_id: str, payload: dict[str, Any]) -> None:
        await asyncio.sleep(0)
        self.rows[session_id] = dict(payload)


class _NoCache:
    async def get_json(self, _key: str) -> None:
        return None

    async def set_json(self, *_args: object) -> None:
        return None


@pytest.fixture(autouse=True)
def _no_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "redis_client", _NoCache())


@pytest.fixture
def production(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "environment", "production")


def _store(memory: _Memory, claims: _Claims) -> ConversationMemoryStore:
    return ConversationMemoryStore(memory, claims)  # type: ignore[arg-type]


@pytest.mark.parametrize("gate", ["check_access", "claim_or_verify_ownership"])
def test_concurrent_first_claims_produce_exactly_one_owner(gate: str) -> None:
    memory, claims = _Memory(), _Claims()
    users = [f"user-{index}" for index in range(25)]

    async def run() -> list[Any]:
        return await asyncio.gather(
            *(getattr(_store(memory, claims), gate)("shared", user) for user in users),
            return_exceptions=True,
        )

    results = asyncio.run(run())
    winners = [user for user, r in zip(users, results, strict=True) if not isinstance(r, Exception)]
    assert len(winners) == 1
    assert all(isinstance(r, ForbiddenError) for r in results if isinstance(r, Exception))
    assert claims.rows["shared"]["user_id"] == winners[0]
    # A loser never writes itself into the conversation memory.
    assert memory.rows["shared"]["owner_user_id"] == winners[0]


def test_concurrent_first_requests_of_one_account_all_succeed(production) -> None:
    memory, claims = _Memory(), _Claims()

    async def run() -> list[dict[str, Any]]:
        return await asyncio.gather(
            *(_store(memory, claims).check_access("mine", "user-a") for _ in range(10))
        )

    assert {item["owner_user_id"] for item in asyncio.run(run())} == {"user-a"}


def test_the_claim_outranks_a_stale_memory_record() -> None:
    memory = _Memory({"s": {"owner_user_id": "user-b"}})
    claims = _Claims()
    claims.rows["s"] = {"user_id": "user-a", "origin": "new"}
    with pytest.raises(ForbiddenError):
        asyncio.run(_store(memory, claims).check_access("s", "user-b"))


def test_an_existing_memory_owner_is_carried_into_the_claim_store(production) -> None:
    memory = _Memory({"s": {"owner_user_id": "user-a", "recent_messages": []}})
    claims = _Claims()
    with pytest.raises(ForbiddenError):
        asyncio.run(_store(memory, claims).check_access("s", "user-b"))
    assert claims.rows["s"] == {"user_id": "user-a", "origin": "migrated"}


@pytest.mark.parametrize(
    ("record", "foreign"),
    [
        ({"recent_messages": [{"role": "user", "content": "synthetic"}]}, False),
        ({"summary": "synthetic"}, False),
        ({"draft_id": "d1"}, False),
        ({"owner_state": "anonymous", "owner_token_hash": "x" * 64}, False),
        (None, True),  # no memory left, but ownerless turns/drafts/uploads remain
    ],
)
@pytest.mark.parametrize("caller", ["user-a", None])
def test_production_never_opens_or_claims_an_ownerless_session(
    production, record, foreign: bool, caller: str | None
) -> None:
    memory = _Memory({"legacy": record} if record else {})
    claims = _Claims(foreign=foreign)
    with pytest.raises(ForbiddenError):
        asyncio.run(_store(memory, claims).check_access("legacy", caller))
    with pytest.raises((ForbiddenError, UnauthorizedError)):
        asyncio.run(_store(memory, claims).claim_or_verify_ownership("legacy", caller))
    assert claims.rows == {}


def test_development_keeps_anonymous_sessions_open() -> None:
    memory = _Memory({"dev": {"summary": "synthetic"}})
    claims = _Claims()
    asyncio.run(_store(memory, claims).check_access("dev", None))
    assert claims.rows == {}


@pytest.mark.parametrize("environment", ["production", "staging"])
def test_claim_store_failure_is_503_never_unclaimed(
    monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
    monkeypatch.setattr(settings, "environment", environment)
    monkeypatch.setattr(settings, "postgresql_enabled", False)

    # MongoDB is not connected in unit tests.
    with pytest.raises(ServiceUnavailableError):
        asyncio.run(SessionOwnershipRepository().find("s"))


def test_ownerless_drafts_and_uploads_are_closed_in_production(production) -> None:
    for record in ({}, {"session_id": "s1"}):
        with pytest.raises(ForbiddenError):
            ensure_draft_access(record, "user-a", "s1")
    with pytest.raises(ForbiddenError):
        ensure_document_access({"owner_session_id": "s1"}, "user-a", "s1")
    # A shared knowledge-base document has no private owner to protect.
    ensure_document_access({}, "user-a", None)
    ensure_draft_access({"user_id": "user-a", "session_id": "s1"}, "user-a", None)


def _rows() -> list[dict[str, Any]]:
    return [
        {
            "_id": owner or "ownerless",
            "user_id": owner,
            "draft_type": "rent_notice",
            "template_name": "synthetic",
            "language": "english",
            "created_at": "2026-11-27T00:00:00",
        }
        for owner in ("user-a", "user-b", None)
    ]


@pytest.mark.parametrize(("environment", "expected"), [("test", 2), ("production", 1)])
def test_draft_history_lists_only_what_the_caller_may_open(
    monkeypatch: pytest.MonkeyPatch, environment: str, expected: int
) -> None:
    monkeypatch.setattr(settings, "environment", environment)
    engine = LegalDraftEngine()
    engine.drafts.list_for_session = AsyncMock(return_value=_rows())  # type: ignore[method-assign]
    listed = asyncio.run(engine.history(DraftHistoryRequest(session_id="s", user_id="user-a")))
    assert len(listed) == expected
    assert "user-b" not in [item.draft_id for item in listed]


@pytest.mark.parametrize(("environment", "expected"), [("test", 2), ("production", 1)])
def test_chat_history_never_returns_another_accounts_turn(
    monkeypatch: pytest.MonkeyPatch, environment: str, expected: int
) -> None:
    monkeypatch.setattr(settings, "environment", environment)
    monkeypatch.setattr(
        history_api.ConversationMemoryStore, "check_access", AsyncMock(return_value={})
    )
    monkeypatch.setattr(
        history_api.ChatRepository,
        "list_session_messages",
        AsyncMock(
            return_value=[
                {"user_id": "user-a", "question": "mine"},
                {"user_id": "user-b", "question": "theirs"},
                {"question": "unattributed"},
            ]
        ),
    )
    response = asyncio.run(history_api.history("s", user_id="user-a"))
    contents = [message["content"] for message in response.messages]
    assert len(contents) == expected
    assert "theirs" not in contents
