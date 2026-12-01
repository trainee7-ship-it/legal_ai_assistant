"""Quota, token budget and user isolation against real Redis, MongoDB and
PostgreSQL.

Opt in with PHASE1_LIVE_TESTS=1 after starting the disposable stack:

    docker compose -f docker-compose.phase2-test.yml up -d --wait

Uses only that stack (loopback :36379, :37017, :35432) with throwaway database
names, and only synthetic accounts and text.
"""

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

import asyncpg
import httpx
import pytest

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.exceptions import ForbiddenError, RateLimitError
from app.core.security import Role, create_access_token
from app.database.mongodb import mongodb
from app.database.postgresql import postgresql
from app.llm import token_budget
from app.memory.store import ConversationMemoryStore
from app.repositories.chat_history import ChatRepository
from app.repositories.drafts import DraftRepository, DraftVersionRepository
from app.repositories.session_ownership import SessionOwnershipRepository
from app.services.usage_quota import consume_daily_quota

pytestmark = pytest.mark.skipif(
    os.environ.get("PHASE1_LIVE_TESTS") != "1",
    reason="requires the disposable stack in docker-compose.phase2-test.yml",
)

ROOT = Path(__file__).resolve().parents[1]
REDIS_URL = "redis://127.0.0.1:36379/0"
MONGO_URI = "mongodb://127.0.0.1:37017"
PG_ADMIN = "postgresql://legal_ai_test:test-only-not-a-secret@127.0.0.1:35432/legal_ai_test"


@pytest.fixture
async def redis(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "redis_url", REDIS_URL)
    monkeypatch.setattr(settings, "chat_daily_limit_per_user", 10)
    monkeypatch.setattr(settings, "draft_daily_limit_per_user", 2)
    await redis_client.close()
    await redis_client.connect()
    try:
        yield redis_client.client
    finally:
        await redis_client.close()


@pytest.fixture(params=["mongodb", "postgresql"])
async def stores(request: pytest.FixtureRequest, redis, monkeypatch: pytest.MonkeyPatch):
    name = f"isolation_{uuid4().hex[:12]}"
    monkeypatch.setattr(settings, "mongodb_uri", MONGO_URI)
    monkeypatch.setattr(settings, "mongodb_database", name)
    monkeypatch.setattr(settings, "postgresql_enabled", request.param == "postgresql")
    await mongodb.close()
    await postgresql.close()
    await mongodb.connect()
    admin = None
    if request.param == "postgresql":
        admin = await asyncpg.connect(PG_ADMIN)
        await admin.execute(f'create database "{name}"')
        monkeypatch.setattr(settings, "postgresql_url", PG_ADMIN.rsplit("/", 1)[0] + f"/{name}")
        spec = importlib.util.spec_from_file_location(
            "apply_pg_live", ROOT / "scripts" / "apply_postgres_migrations.py"
        )
        assert spec and spec.loader
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        applied = await runner.apply_migrations(settings.postgresql_url)
        assert "003_session_ownership.sql" in applied
        await postgresql.connect()
    try:
        yield request.param
    finally:
        await mongodb.db.client.drop_database(name)
        await mongodb.close()
        await postgresql.close()
        if admin is not None:
            await admin.execute(f'drop database if exists "{name}" with (force)')
            await admin.close()


# --- several worker processes sharing one Redis ----------------------------

_WORKER = """
import asyncio, json, sys
from app.cache.redis_client import redis_client
from app.core.exceptions import RateLimitError
from app.llm import token_budget
from app.services.usage_quota import consume_daily_quota

async def main(user):
    await redis_client.connect()
    async def quota(kind, account):
        try:
            await consume_daily_quota(kind, account)
            return 1
        except RateLimitError:
            return 0
    async def tokens():
        try:
            await token_budget.reserve(100, label="worker")
            return 1
        except token_budget.TokenBudgetExceededError:
            return 0
    mine = await asyncio.gather(*(quota("chat", user) for _ in range(15)))
    drafts = await asyncio.gather(*(quota("draft", user) for _ in range(5)))
    other = await asyncio.gather(*(quota("chat", user + "-other") for _ in range(3)))
    budget = await asyncio.gather(*(tokens() for _ in range(30)))
    await redis_client.close()
    print(json.dumps([sum(mine), sum(drafts), sum(other), sum(budget)]))

asyncio.run(main(sys.argv[1]))
"""


async def test_four_worker_processes_cannot_exceed_any_limit(redis) -> None:
    user = f"user-{uuid4().hex}"
    key = token_budget.budget_key()
    await redis.delete(key)  # disposable server: only this test's day counter
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "REDIS_URL": REDIS_URL,
        "CHAT_DAILY_LIMIT_PER_USER": "10",
        "DRAFT_DAILY_LIMIT_PER_USER": "2",
        "LLM_DAILY_TOKEN_BUDGET": "5000",
        "REDIS_SOCKET_TIMEOUT_SECONDS": "10",
        "REDIS_SOCKET_CONNECT_TIMEOUT_SECONDS": "10",
    }
    finished = await asyncio.gather(
        *(
            asyncio.to_thread(
                subprocess.run,
                [sys.executable, "-c", _WORKER, user],
                env=env,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=120,
            )
            for _ in range(4)
        )
    )
    results = []
    for process in finished:
        assert process.returncode == 0, process.stderr[-2000:]
        results.append(json.loads(process.stdout.strip().splitlines()[-1]))
    chat, drafts, other, tokens = (sum(column) for column in zip(*results, strict=True))
    assert (chat, drafts, other) == (10, 2, 10)  # 4 x 3 asked for the second account
    assert tokens == 50
    assert int(await redis.get(key)) == 5000
    ttl = await redis.ttl(key)
    assert 86_400 < ttl <= 2 * 86_400
    await redis.delete(key)


async def test_real_scripts_reconcile_release_and_never_go_negative(redis, monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_daily_token_budget", 1000)
    key = token_budget.budget_key()
    await redis.delete(key)
    first = await token_budget.reserve(600, label="t")
    with pytest.raises(token_budget.TokenBudgetExceededError):
        await token_budget.reserve(600, label="t")
    await first.settle(100)
    second = await token_budget.reserve(600, label="t")
    await second.release()
    await second.release()
    assert int(await redis.get(key)) == 100
    await redis.set(key, 10, keepttl=True)
    await (token_budget.Reservation(key, 500, "t")).release()
    assert int(await redis.get(key)) == 0
    await redis.delete(key)


async def test_an_unreachable_redis_fails_closed(monkeypatch) -> None:
    from app.core.exceptions import ServiceUnavailableError

    monkeypatch.setattr(settings, "redis_url", "redis://127.0.0.1:1/0")
    monkeypatch.setattr(settings, "llm_daily_token_budget", 1000)
    await redis_client.close()
    await redis_client.connect()
    try:
        with pytest.raises(ServiceUnavailableError):
            await consume_daily_quota("chat", "user-a")
        with pytest.raises(token_budget.UsageAccountingUnavailableError):
            await token_budget.reserve(1, label="t")
    finally:
        await redis_client.close()


# --- shared-storage ownership ---------------------------------------------


async def test_concurrent_first_claim_has_one_owner_in_real_storage(stores) -> None:
    session = f"session-{uuid4().hex}"
    users = [f"user-{index}" for index in range(30)]
    results = await asyncio.gather(
        *(ConversationMemoryStore().check_access(session, user) for user in users),
        return_exceptions=True,
    )
    winners = [user for user, r in zip(users, results, strict=True) if isinstance(r, dict)]
    assert len(winners) == 1, results
    assert all(isinstance(r, ForbiddenError) for r in results if not isinstance(r, dict))
    record = await SessionOwnershipRepository().find(session)
    assert record is not None and record["user_id"] == winners[0]
    assert (await ConversationMemoryStore().load(session))["owner_user_id"] == winners[0]


def _auth(user: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {create_access_token(user, Role.user)}"}


async def _seed_draft(draft_id: str, session: str, user: str | None) -> None:
    sections = {"Body": "SYNTHETIC-PRIVATE-DRAFT"}
    await DraftRepository().insert(
        {
            "_id": draft_id,
            "draft_type": "rent_notice",
            "template_name": "Rent Notice",
            "language": "english",
            "session_id": session,
            **({"user_id": user} if user else {}),
            "fields": {"synthetic": "SYNTHETIC-PRIVATE-FIELD"},
            "sections": sections,
            "status": "complete",
            "lifecycle_state": "preview_ready",
            "version": 1,
        }
    )
    await DraftVersionRepository().insert(
        {
            "_id": f"{draft_id}-v1",
            "draft_id": draft_id,
            "version_number": 1,
            "document_status": "active",
            "language": "english",
            "sections": sections,
            "fields": {},
        }
    )


def _draft_calls(draft: str, session: str) -> list[tuple[str, str, dict[str, Any] | None]]:
    body = {"draft_id": draft, "session_id": session}
    query = f"session_id={session}"
    return [
        ("POST", "/draft/edit", {**body, "target_field": "synthetic", "new_value": "changed"}),
        ("POST", "/draft/export", {**body, "format": "txt"}),
        ("POST", "/draft/visual-qa", {**body, "format": "docx"}),
        ("POST", "/draft/translate", {**body, "target_language": "hindi"}),
        ("POST", "/draft/audit", body),
        ("POST", "/draft/approve", body),
        ("POST", "/draft/lock", body),
        ("POST", "/draft/unlock", body),
        ("POST", "/draft/rollback", {**body, "version_number": 1}),
        ("GET", f"/draft/{draft}/versions?{query}", None),
        ("GET", f"/draft/{draft}/review?{query}", None),
        ("GET", f"/draft/{draft}/compare?revised_version=1&{query}", None),
        ("POST", f"/draft/{draft}/duplicate", {"session_id": session}),
        (
            "POST",
            f"/draft/{draft}/conflicts/resolve?{query}",
            {"slot": "synthetic", "chosen_value": "changed"},
        ),
        ("DELETE", f"/draft/{draft}?{query}", None),
        (
            "POST",
            f"/voice/drafts/{draft}/confirm",
            {"session_id": session, "confirmation_text": "I CONFIRM THE REVIEWED FACTS"},
        ),
        ("GET", f"/notarization/eligibility?draft_id={draft}", None),
        (
            "POST",
            "/notarization/prepare",
            {
                "draft_id": draft,
                "signer": {
                    "full_name": "Synthetic Person",
                    "address": "Synthetic Address",
                    "identity_document_type": "PAN",
                    "place": "Delhi",
                    "date": "27/11/2026",
                },
            },
        ),
    ]


def _session_calls(session: str) -> list[tuple[str, str, dict[str, Any] | None]]:
    query = f"session_id={session}"
    question = {"question": "What is bail?", "session_id": session}
    return [
        ("GET", f"/history?{query}", None),
        ("GET", f"/session?{query}", None),
        ("GET", f"/session/facts?{query}", None),
        ("PATCH", f"/session/facts?{query}", {"kind": "confirmed", "key": "k", "value": "v"}),
        ("DELETE", f"/session/facts/confirmed/city?{query}", None),
        ("PUT", f"/session/missing-details?{query}", {"details": ["x"]}),
        ("DELETE", f"/session?{query}", None),
        ("DELETE", f"/chat?{query}", None),
        ("POST", "/chat", question),
        ("POST", "/chat/stream", question),
        ("POST", "/draft", {"session_id": session, "message": "show my draft"}),
        ("POST", "/draft-history", {"session_id": session}),
        ("POST", "/feedback", {"session_id": session, "rating": 1}),
        ("GET", f"/documents?{query}", None),
    ]


async def test_user_b_cannot_reach_user_a_history_or_drafts(
    stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.main import create_app

    user_a, user_b = f"a-{uuid4().hex}", f"b-{uuid4().hex}"
    session, draft = f"session-{uuid4().hex}", f"draft-{uuid4().hex}"
    legacy_session, legacy_draft = f"legacy-{uuid4().hex}", f"legacy-d-{uuid4().hex}"

    # A session that existed before this change: content, but no owner.
    store = ConversationMemoryStore()
    await store.append(legacy_session, "user", "SYNTHETIC-LEGACY-TEXT")
    await ChatRepository().insert(
        {"session_id": legacy_session, "question": "SYNTHETIC-LEGACY-TURN", "answer": "x"}
    )
    await _seed_draft(legacy_draft, legacy_session, None)

    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "require_authentication", True)
    monkeypatch.setattr(settings, "rate_limit_per_minute", 100_000)
    monkeypatch.setattr(settings, "expensive_rate_limit_per_minute", 100_000)
    monkeypatch.setattr(settings, "signing_rate_limit_per_minute", 100_000)
    monkeypatch.setattr(settings, "llm_daily_token_budget", 1_000_000)

    # User A starts the conversation and owns its history and draft.
    await store.check_access(session, user_a)
    await store.append(session, "user", "SYNTHETIC-PRIVATE-QUESTION")
    await store.set_fact(session, "confirmed", "city", "SYNTHETIC-PRIVATE-CITY")
    await ChatRepository().insert(
        {
            "session_id": session,
            "user_id": user_a,
            "question": "SYNTHETIC-PRIVATE-QUESTION",
            "answer": "SYNTHETIC-PRIVATE-ANSWER",
        }
    )
    await _seed_draft(draft, session, user_a)
    before = await DraftRepository().find_by_id(draft)

    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="https://test") as client:

        async def call(user: str | None, method: str, url: str, body: Any) -> httpx.Response:
            return await client.request(method, url, json=body, headers=_auth(user) if user else {})

        for method, url, body in [*_session_calls(session), *_draft_calls(draft, session)]:
            response = await call(user_b, method, url, body)
            assert response.status_code in {403, 404}, (method, url, response.status_code)
            assert "SYNTHETIC-PRIVATE" not in response.text, (method, url)
            anonymous = await call(None, method, url, body)
            assert anonymous.status_code == 401, (method, url, anonymous.status_code)

        voice = await client.post(
            "/voice/chat",
            data={"session_id": session},
            files={"audio_file": ("a.webm", b"synthetic", "audio/webm")},
            headers=_auth(user_b),
        )
        assert voice.status_code == 403

        # B's own listings never include A's material.
        for method, url, body in [
            ("POST", "/draft-history", {}),
            ("POST", "/draft-history", {"user_id": user_a}),
            ("GET", "/workflows/search?q=SYNTHETIC", None),
        ]:
            listing = await call(user_b, method, url, body)
            assert "SYNTHETIC-PRIVATE" not in listing.text and draft not in listing.text

        # Erasing B's account leaves A's data alone.
        assert (await call(user_b, "DELETE", "/me/data", None)).status_code == 200

        # Legacy ownerless records are closed to everyone, and stay unclaimed.
        for user in (user_a, user_b):
            for method, url, body in [
                *_session_calls(legacy_session),
                *_draft_calls(legacy_draft, legacy_session),
            ]:
                response = await call(user, method, url, body)
                assert response.status_code in {403, 404}, (method, url, response.status_code)
                assert "SYNTHETIC-LEGACY" not in response.text
        assert await SessionOwnershipRepository().find(legacy_session) is None
        assert await DraftRepository().find_by_id(legacy_draft) is not None

        # Nothing of A's changed, and refused requests were not counted.
        assert await DraftRepository().find_by_id(draft) == before
        for user in (user_a, user_b):
            assert not await redis_client.client.keys(f"daily-quota:*:{user}")

        # A still has full access.
        history = await call(user_a, "GET", f"/history?session_id={session}", None)
        assert history.status_code == 200 and "SYNTHETIC-PRIVATE-ANSWER" in history.text
        facts = await call(user_a, "GET", f"/session/facts?session_id={session}", None)
        assert "SYNTHETIC-PRIVATE-CITY" in facts.text
        review = await call(user_a, "GET", f"/draft/{draft}/review", None)
        assert review.status_code == 200, review.text
        export = await call(user_a, "POST", "/draft/export", {"draft_id": draft, "format": "txt"})
        # The export renders the template's own headings; the owner gets the file.
        assert export.status_code == 200 and "Security Deposit" in export.text
        copy = await call(user_a, "POST", f"/draft/{draft}/duplicate", {})
        assert copy.status_code == 200, copy.text
        assert (await call(user_a, "DELETE", f"/draft/{draft}", None)).status_code == 200


async def test_exhausted_quota_is_a_429_through_the_real_app(stores, monkeypatch) -> None:
    from app.main import create_app

    monkeypatch.setattr(settings, "chat_daily_limit_per_user", 1)
    monkeypatch.setattr(settings, "rate_limit_per_minute", 100_000)
    user = f"user-{uuid4().hex}"
    await consume_daily_quota("chat", user)
    with pytest.raises(RateLimitError):
        await consume_daily_quota("chat", user)
    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="https://test") as client:
        for path in ("/chat", "/chat/stream"):
            response = await client.post(path, json={"question": "hi"}, headers=_auth(user))
            assert response.status_code == 429
            assert response.json()["error"]["details"]["reset"] == "00:00 UTC (05:30 IST)"
            assert response.json()["error"]["details"]["reset_at"].endswith("T00:00:00Z")
            assert int(response.headers["retry-after"]) > 0
