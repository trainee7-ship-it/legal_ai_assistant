"""AUD-003: a NUL character in user text must not turn a computed answer into a 500.

PostgreSQL rejects U+0000 in `jsonb` ("unsupported Unicode escape sequence",
asyncpg `UntranslatableCharacterError`) and in `text` columns. `POST /chat`
with ``"section 303\\u0000 bns"`` produced the answer and then failed in
`ChatHistoryRepository.insert` -> `postgres_json.insert_payload`, so the user
got `internal_error` and the LLM work was wasted.
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.repositories import postgres_json
from app.repositories.postgres_json import dump_payload, strip_nul


def test_strip_nul_is_recursive_and_leaves_clean_data_alone() -> None:
    assert strip_nul("a\x00b") == "ab"
    nested = {"q\x00": ["x\x00", {"y": "z\x00\x00"}], "n": 3, "none": None, "ok": "fine"}
    assert strip_nul(nested) == {"q": ["x", {"y": "z"}], "n": 3, "none": None, "ok": "fine"}
    clean = {"a": ["b", 1, 2.5, True]}
    assert strip_nul(clean) == clean


def test_dump_payload_never_emits_a_nul_escape() -> None:
    dumped = dump_payload({"question": "section 303\x00 bns", "answer": "ok"})
    assert "\\u0000" not in dumped and "\x00" not in dumped
    assert json.loads(dumped)["question"] == "section 303 bns"


def test_a_literal_backslash_u0000_text_survives() -> None:
    # The two characters backslash + "u0000" typed by a user are NOT a NUL.
    dumped = dump_payload({"question": r"what is \u0000 in json"})
    assert json.loads(dumped)["question"] == r"what is \u0000 in json"


@pytest.mark.asyncio
async def test_insert_payload_sanitises_text_columns_too(monkeypatch) -> None:
    connection = MagicMock()
    connection.execute = AsyncMock()
    acquire = MagicMock()
    acquire.__aenter__ = AsyncMock(return_value=connection)
    acquire.__aexit__ = AsyncMock(return_value=False)
    monkeypatch.setattr(postgres_json.postgresql, "acquire", lambda: acquire, raising=False)

    await postgres_json.insert_payload(
        "chat_history", {"session_id": "abc\x00def", "user_id": "u\x00", "question": "q\x00"}
    )
    args = connection.execute.await_args.args
    assert args[2] == "abcdef" and args[3] == "u"
    assert "\\u0000" not in args[4]
