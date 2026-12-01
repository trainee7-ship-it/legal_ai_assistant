"""AUD-004/005: `/chat` accepted blank questions and unbounded identifiers.

Found by the input-robustness probe (`scripts/run_rag_eval.py` dataset +
`tests/test_eval_framework.py`): a whitespace-only question went through
embedding + retrieval (4.8 s) and returned "No verified document ...", and
`session_id` / `conversation_id` / `user_id` had no length or character limit,
so a multi-megabyte or control-character id was adopted verbatim as a session
key.
"""

import pytest
from pydantic import ValidationError

from app.schemas.chat import ChatRequest


@pytest.mark.parametrize("blank", ["   ", "\n\n\t", "\u00a0\u2003", "\u200b"])
def test_blank_question_is_rejected(blank: str) -> None:
    with pytest.raises(ValidationError):
        ChatRequest(question=blank)


@pytest.mark.parametrize("question", ["x", " cheque bounce ", "धारा 303", "😀"])
def test_real_questions_still_pass_and_are_not_rewritten(question: str) -> None:
    assert ChatRequest(question=question).question == question


@pytest.mark.parametrize("field", ["session_id", "conversation_id", "user_id"])
def test_identifiers_are_bounded(field: str) -> None:
    assert getattr(ChatRequest(question="q", **{field: "a" * 128}), field) == "a" * 128
    with pytest.raises(ValidationError):
        ChatRequest(question="q", **{field: "a" * 129})


@pytest.mark.parametrize("field", ["session_id", "conversation_id", "user_id"])
@pytest.mark.parametrize("bad", ["a\x00b", "a\nb", "a\tb", "\x7f"])
def test_identifiers_reject_control_characters(field: str, bad: str) -> None:
    with pytest.raises(ValidationError):
        ChatRequest(question="q", **{field: bad})


def test_ordinary_identifier_shapes_are_accepted() -> None:
    for value in (
        "6db8d011-a0a2-46bd-b8bc-844448028874",
        "user_42",
        "web:session/7",
        "a.b-c",
    ):
        assert ChatRequest(question="q", session_id=value).session_id == value
