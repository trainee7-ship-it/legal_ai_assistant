"""Registration must stay unique under concurrent sign-ups, and a dead Mongo
must fail readiness fast instead of hanging for the driver's 30s timeout."""

import asyncio
from typing import Any

import pytest
from pymongo.errors import DuplicateKeyError, ServerSelectionTimeoutError

from app.core.exceptions import BadRequestError
from app.database import mongodb as mongodb_module
from app.schemas.auth import RegisterRequest
from app.services.auth_service import AuthService


class _RacingUsers:
    """Both racers pass the `find_by_email` check; the unique index then
    rejects the loser's insert -- exactly the interleaving of the real race."""

    def __init__(self) -> None:
        self.inserted: list[dict[str, Any]] = []

    async def find_by_email(self, _email: str) -> None:
        return None

    async def insert(self, document: dict[str, Any]) -> str:
        await asyncio.sleep(0)
        if any(row["email"] == document["email"] for row in self.inserted):
            raise DuplicateKeyError("E11000 duplicate key error")
        self.inserted.append(document)
        return f"user-{len(self.inserted)}"


def test_concurrent_registration_creates_exactly_one_account() -> None:
    users = _RacingUsers()
    service = AuthService(users=users)  # type: ignore[arg-type]
    request = RegisterRequest(
        email="Race@Example.com", password="Str0ng!Passw0rd#2026", full_name="Racer"
    )

    async def run() -> list[Any]:
        return await asyncio.gather(
            *(service.register(request) for _ in range(8)), return_exceptions=True
        )

    results = asyncio.run(run())
    assert len(users.inserted) == 1
    assert sum(not isinstance(r, Exception) for r in results) == 1
    assert all(isinstance(r, BadRequestError) for r in results if isinstance(r, Exception))


class _Collection:
    def __init__(self, fail: bool) -> None:
        self.fail = fail
        self.calls: list[tuple[str, bool]] = []

    async def create_index(self, field: str, unique: bool = False) -> str:
        if self.fail and unique:
            raise DuplicateKeyError("existing duplicates")
        self.calls.append((field, unique))
        return field


class _ExistingNamedIndexCollection(_Collection):
    async def index_information(self) -> dict[str, dict[str, object]]:
        return {"uniq_email": {"key": [("email", 1)], "unique": True}}


class _Db:
    def __init__(self, fail: bool) -> None:
        self.collections: dict[str, _Collection] = {}
        self.fail = fail

    def __getitem__(self, name: str) -> _Collection:
        return self.collections.setdefault(name, _Collection(self.fail))


def test_core_indexes_include_unique_user_email(monkeypatch: pytest.MonkeyPatch) -> None:
    db = _Db(fail=False)
    monkeypatch.setattr(mongodb_module.MongoDB, "db", property(lambda _self: db))
    ensured = asyncio.run(mongodb_module.ensure_core_indexes())
    assert "users.email" in ensured
    assert db.collections["users"].calls == [("email", True)]


def test_a_failed_unique_index_is_reported_but_does_not_stop_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db = _Db(fail=True)
    monkeypatch.setattr(mongodb_module.MongoDB, "db", property(lambda _self: db))
    ensured = asyncio.run(mongodb_module.ensure_core_indexes())
    assert "users.email" not in ensured
    assert "chats.session_id" in ensured


def test_equivalent_explicitly_named_index_is_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    db = _Db(fail=False)
    db.collections["users"] = _ExistingNamedIndexCollection(fail=False)
    monkeypatch.setattr(mongodb_module.MongoDB, "db", property(lambda _self: db))

    ensured = asyncio.run(mongodb_module.ensure_core_indexes())

    assert "users.email" in ensured
    assert db.collections["users"].calls == []


def test_ping_is_bounded_when_mongo_is_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Hangs:
        async def command(self, _name: str) -> None:
            await asyncio.sleep(60)

    monkeypatch.setattr(mongodb_module, "_PING_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(mongodb_module.MongoDB, "db", property(lambda _self: _Hangs()))
    assert asyncio.run(mongodb_module.MongoDB().ping()) is False


def test_ping_reports_driver_errors_as_down(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Down:
        async def command(self, _name: str) -> None:
            raise ServerSelectionTimeoutError("no servers")

    monkeypatch.setattr(mongodb_module.MongoDB, "db", property(lambda _self: _Down()))
    assert asyncio.run(mongodb_module.MongoDB().ping()) is False
