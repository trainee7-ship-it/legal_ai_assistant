"""When the persisted session record cannot be read, ownership is UNKNOWN.
The gates must answer 503 -- never treat the session as unclaimed (which
would let any caller pass the check or claim someone else's session)."""

import asyncio
from typing import Any

import pytest

from app.core.exceptions import ServiceUnavailableError
from app.memory import store as store_module
from app.memory.store import ConversationMemoryStore


class _BrokenRepo:
    async def find_by_session(self, _session_id: str) -> dict[str, Any]:
        raise ConnectionError("mongo down")


class _NoCache:
    async def get_json(self, _key: str) -> None:
        return None


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> ConversationMemoryStore:
    monkeypatch.setattr(store_module, "redis_client", _NoCache())
    instance = ConversationMemoryStore()
    instance.memory_repository = _BrokenRepo()  # type: ignore[assignment]
    return instance


@pytest.mark.parametrize("caller", [None, "attacker"])
def test_check_access_is_503_when_the_owner_cannot_be_read(
    store: ConversationMemoryStore, caller: str | None
) -> None:
    with pytest.raises(ServiceUnavailableError):
        asyncio.run(store.check_access("victim-session", caller))


@pytest.mark.parametrize("caller", [None, "attacker"])
def test_claim_or_verify_cannot_take_over_a_session_during_an_outage(
    store: ConversationMemoryStore, caller: str | None
) -> None:
    with pytest.raises(ServiceUnavailableError):
        asyncio.run(store.claim_or_verify_ownership("victim-session", caller))


def test_non_ownership_reads_still_degrade_instead_of_failing(
    store: ConversationMemoryStore,
) -> None:
    memory = asyncio.run(store.load("any-session"))
    assert not memory.get("owner_user_id")
