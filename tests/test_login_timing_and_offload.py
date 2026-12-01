"""Login must always pay one bcrypt verification (no user-enumeration timing
oracle) and must never run bcrypt on the event loop thread."""

import asyncio
import threading
from typing import Any

import pytest

from app.core.exceptions import UnauthorizedError
from app.schemas.auth import LoginRequest
from app.services import auth_service
from app.services.auth_service import AuthService


class _Users:
    def __init__(self, user: dict[str, Any] | None) -> None:
        self.user = user

    async def find_by_email(self, _email: str) -> dict[str, Any] | None:
        return self.user


def test_unknown_email_still_runs_one_verification_off_the_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, str, bool]] = []
    main_thread = threading.get_ident()

    def spy(password: str, stored: str) -> bool:
        calls.append((password, stored, threading.get_ident() != main_thread))
        return False

    monkeypatch.setattr(auth_service, "verify_password", spy)
    service = AuthService(users=_Users(None))  # type: ignore[arg-type]
    with pytest.raises(UnauthorizedError):
        asyncio.run(
            service.login(LoginRequest(email="nobody@example.com", password="Wrong-Passw0rd!!"))
        )
    assert len(calls) == 1
    assert calls[0][1] == auth_service._DUMMY_HASH
    assert calls[0][2] is True  # ran on a worker thread


def test_wrong_password_and_unknown_email_give_the_same_error() -> None:
    real_hash = auth_service.hash_password("Correct-Passw0rd!!")
    service = AuthService(users=_Users({"_id": "u1", "password_hash": real_hash}))  # type: ignore[arg-type]
    unknown = AuthService(users=_Users(None))  # type: ignore[arg-type]
    errors = []
    for svc in (service, unknown):
        with pytest.raises(UnauthorizedError) as info:
            asyncio.run(svc.login(LoginRequest(email="a@example.com", password="Wrong-Passw0rd!!")))
        errors.append(str(info.value))
    assert errors[0] == errors[1]


def test_correct_password_logs_in() -> None:
    real_hash = auth_service.hash_password("Correct-Passw0rd!!")
    service = AuthService(users=_Users({"_id": "u1", "password_hash": real_hash, "role": "user"}))  # type: ignore[arg-type]
    tokens = asyncio.run(
        service.login(LoginRequest(email="a@example.com", password="Correct-Passw0rd!!"))
    )
    assert tokens.user_id == "u1"
