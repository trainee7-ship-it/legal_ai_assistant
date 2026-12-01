import asyncio
from unittest.mock import AsyncMock

from app.api.history import history


def test_history_preserves_turn_order_and_unanswered_questions(monkeypatch):
    monkeypatch.setattr("app.api.history.ConversationMemoryStore.check_access", AsyncMock())
    monkeypatch.setattr(
        "app.api.history.ChatRepository.list_session_messages",
        AsyncMock(
            return_value=[
                {"question": "q1", "answer": "a1"},
                {"question": "q2", "answer": ""},
                {"question": "q3", "answer": "a3"},
            ]
        ),
    )
    result = asyncio.run(history("session", user_id="owner"))
    assert result.messages == [
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "user", "content": "q3"},
        {"role": "assistant", "content": "a3"},
    ]
