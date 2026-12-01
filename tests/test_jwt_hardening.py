"""JWT verification must reject forged, mis-algorithmed, expired and
wrong-type tokens -- the properties that matter when swapping JWT libraries."""

import base64
import json
from datetime import timedelta

import jwt
import pytest

from app.core.config import settings
from app.core.exceptions import UnauthorizedError
from app.core.security import Role, create_access_token, create_refresh_token, decode_token


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def test_round_trip_carries_subject_role_and_jti() -> None:
    payload = decode_token(create_access_token("user-1", Role.user))
    assert payload["sub"] == "user-1"
    assert payload["role"] == "user"
    assert payload["type"] == "access"
    assert payload["jti"]


def test_tampered_signature_is_rejected() -> None:
    head, body, signature = create_access_token("u", Role.user).split(".")
    flipped = ("A" if signature[0] != "A" else "B") + signature[1:]
    with pytest.raises(UnauthorizedError):
        decode_token(f"{head}.{body}.{flipped}")


def test_privilege_escalation_by_editing_the_payload_is_rejected() -> None:
    head, body, signature = create_access_token("u", Role.user).split(".")
    claims = json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    claims["role"] = "super_admin"
    forged = _b64(json.dumps(claims).encode())
    with pytest.raises(UnauthorizedError):
        decode_token(f"{head}.{forged}.{signature}")


def test_alg_none_token_is_rejected() -> None:
    header = _b64(json.dumps({"alg": "none", "typ": "JWT"}).encode())
    body = _b64(json.dumps({"sub": "u", "role": "super_admin", "type": "access"}).encode())
    with pytest.raises(UnauthorizedError):
        decode_token(f"{header}.{body}.")


def test_token_signed_with_a_different_algorithm_or_key_is_rejected() -> None:
    claims = {"sub": "u", "role": "user", "type": "access"}
    for token in (
        jwt.encode(claims, settings.jwt_secret_key, algorithm="HS512"),
        jwt.encode(claims, "x" * 48, algorithm="HS256"),
    ):
        with pytest.raises(UnauthorizedError):
            decode_token(token)


def test_expired_token_is_rejected() -> None:
    with pytest.raises(UnauthorizedError):
        decode_token(create_access_token("u", Role.user, expires_delta=timedelta(seconds=-5)))


def test_refresh_token_cannot_be_used_as_access_token_and_vice_versa() -> None:
    with pytest.raises(UnauthorizedError):
        decode_token(create_refresh_token("u", Role.user))
    with pytest.raises(UnauthorizedError):
        decode_token(create_access_token("u", Role.user), expected_type="refresh")


@pytest.mark.parametrize("garbage", ["", "abc", "a.b", "a.b.c", "....", "Bearer x"])
def test_malformed_tokens_are_401_not_500(garbage: str) -> None:
    with pytest.raises(UnauthorizedError):
        decode_token(garbage)
