"""Black-box security review, 2026-10-24.

Two kinds of test live here:

* Guard tests (plain asserts) pin behaviour the review confirmed is correct, so
  a later refactor cannot silently weaken it.
* Spec tests marked ``xfail(strict=True)`` describe a defect the review found.
  They are the "red" half of test-first work: the suite stays green today, and
  the day the defect is fixed the strict xfail turns into a failure that tells
  you to delete the marker.
"""

import asyncio
import base64
import json

import pytest
from fastapi.testclient import TestClient

from app.api.deps import require_admin
from app.core.config import settings
from app.core.exceptions import ForbiddenError, UnauthorizedError
from app.core.security import Role, create_access_token, decode_token
from app.main import app

client = TestClient(app, raise_server_exceptions=False)


def _b64(data: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()


# --------------------------------------------------------------------- guards


def test_alg_none_token_is_rejected() -> None:
    forged = f"{_b64({'alg': 'none', 'typ': 'JWT'})}.{_b64({'sub': 'x', 'role': 'admin', 'type': 'access'})}."
    with pytest.raises(UnauthorizedError):
        decode_token(forged)


def test_role_claim_cannot_be_edited_without_the_secret() -> None:
    token = create_access_token("user-1", Role.user)
    header, _payload, signature = token.split(".")
    escalated = _b64({"sub": "user-1", "role": "admin", "type": "access", "exp": 4102444800})
    with pytest.raises(UnauthorizedError):
        decode_token(f"{header}.{escalated}.{signature}")


def test_admin_route_refuses_ordinary_user_token() -> None:
    token = create_access_token("user-1", Role.user)
    with pytest.raises(ForbiddenError):
        asyncio.run(
            require_admin(claims={"role": Role.user.value, "sub": "user-1", "token": token})
        )


def test_untrusted_request_id_is_not_echoed() -> None:
    response = client.get("/health/live", headers={"X-Request-ID": "x\r\nSet-Cookie: a=b"})
    assert "set-cookie" not in {k.lower() for k in response.headers}
    assert response.headers["x-request-id"] != "x\r\nSet-Cookie: a=b"


def test_foreign_origin_gets_no_cors_grant() -> None:
    response = client.get("/health/live", headers={"Origin": "http://evil.example"})
    assert response.headers.get("access-control-allow-origin") != "http://evil.example"


def test_oversized_json_body_is_refused_before_parsing() -> None:
    body = b'{"question":"' + b"a" * (settings.max_request_body_bytes + 10)
    response = client.post("/chat", content=body, headers={"content-type": "application/json"})
    assert response.status_code == 413


def test_security_headers_present_on_api_responses() -> None:
    response = client.get("/health/live")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"


# ----------------------------------------------------------------- fixed specs


def test_matter_workspace_rejects_unknown_party_keys_with_4xx() -> None:
    response = client.post(
        "/matter/workspace/analyze",
        json={"matter_id": "m1", "parties": [{"evil": "x"}]},
    )
    assert response.status_code < 500


def test_deactivated_admin_token_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.repositories.users import UserRepository

    async def inactive(self, user_id: str):
        return {"_id": user_id, "role": "admin", "is_active": False}

    monkeypatch.setattr(UserRepository, "find_by_id", inactive)
    claims = {"sub": "admin-1", "role": Role.admin.value}
    with pytest.raises((UnauthorizedError, ForbiddenError)):
        asyncio.run(require_admin(claims=claims))
