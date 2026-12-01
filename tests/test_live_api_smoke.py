"""Black-box smoke + ownership checks against a RUNNING API.

Opt-in: set `LEGAL_AI_SMOKE_BASE_URL` (e.g. http://127.0.0.1:18000) to a server
backed by DISPOSABLE databases (see `docker-compose.phase2-test.yml`). Every
run registers its own throwaway accounts; nothing is deleted except those
accounts' own data.
"""

from __future__ import annotations

import os
import uuid

import httpx
import pytest

BASE = os.environ.get("LEGAL_AI_SMOKE_BASE_URL")
pytestmark = pytest.mark.skipif(not BASE, reason="LEGAL_AI_SMOKE_BASE_URL not set")

PASSWORD = "Str0ng!Passw0rd#2026"


@pytest.fixture(scope="module")
def client():
    with httpx.Client(base_url=BASE, timeout=90) as c:
        yield c


def _register(client: httpx.Client, name: str = "Test User") -> dict:
    email = f"smoke-{uuid.uuid4().hex[:10]}@example.com"
    response = client.post(
        "/register", json={"email": email, "password": PASSWORD, "full_name": name}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    body["email"] = email
    body["headers"] = {"Authorization": f"Bearer {body['access_token']}"}
    return body


@pytest.fixture(scope="module")
def alice(client):
    return _register(client, "Alice Tester")


@pytest.fixture(scope="module")
def bob(client):
    return _register(client, "Bob Tester")


# --- health -----------------------------------------------------------------


@pytest.mark.parametrize("path", ["/health", "/health/live", "/health/ready"])
def test_health_endpoints(client, path):
    assert client.get(path).status_code == 200


def test_openapi_and_unknown_route(client):
    assert client.get("/openapi.json").json()["paths"]
    assert client.get("/definitely-not-a-route").status_code == 404


# --- auth -------------------------------------------------------------------


def test_duplicate_registration_rejected(client, alice):
    response = client.post(
        "/register",
        json={"email": alice["email"], "password": PASSWORD, "full_name": "Alice Tester"},
    )
    assert response.status_code == 400


def test_weak_password_rejected(client):
    response = client.post(
        "/register", json={"email": "weak@example.com", "password": "123", "full_name": "Weak"}
    )
    assert response.status_code == 422


def test_login_valid_and_invalid(client, alice):
    ok = client.post("/login", json={"email": alice["email"], "password": PASSWORD})
    assert ok.status_code == 200
    bad = client.post("/login", json={"email": alice["email"], "password": "wrong-password-1"})
    assert bad.status_code == 401
    unknown = client.post("/login", json={"email": "nobody@example.com", "password": PASSWORD})
    assert unknown.status_code == 401
    # No account enumeration: identical message for wrong password and unknown user.
    assert bad.json()["error"]["message"] == unknown.json()["error"]["message"]


def test_tampered_token_rejected(client, alice):
    token = alice["access_token"]
    head, payload, signature = token.split(".")
    forged = f"{head}.{payload}.{signature[:-3]}abc"
    assert (
        client.get(
            "/history", params={"session_id": "x"}, headers={"Authorization": f"Bearer {forged}"}
        ).status_code
        == 401
    )
    none_alg = "eyJhbGciOiJub25lIiwidHlwIjoiSldUIn0." + payload + "."
    assert (
        client.get(
            "/history", params={"session_id": "x"}, headers={"Authorization": f"Bearer {none_alg}"}
        ).status_code
        == 401
    )


def test_refresh_then_logout_revokes_access(client):
    user = _register(client)
    refreshed = client.post("/refresh", json={"refresh_token": user["refresh_token"]})
    assert refreshed.status_code == 200
    assert client.post("/logout", headers=user["headers"]).status_code == 200
    revoked = client.get("/history", params={"session_id": "x"}, headers=user["headers"])
    assert revoked.status_code == 401


def test_refresh_token_is_not_an_access_token(client, alice):
    response = client.get(
        "/history",
        params={"session_id": "x"},
        headers={"Authorization": f"Bearer {alice['refresh_token']}"},
    )
    assert response.status_code == 401


# --- input validation -------------------------------------------------------


def test_malformed_json_and_bad_search_params(client, alice):
    headers = {**alice["headers"], "content-type": "application/json"}
    assert client.post("/chat", content=b"{bad", headers=headers).status_code == 422
    assert (
        client.post(
            "/search", json={"query": "theft", "top_k": -1}, headers=alice["headers"]
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/search", json={"query": "theft", "top_k": 100000}, headers=alice["headers"]
        ).status_code
        == 422
    )
    assert client.post("/search", json={"top_k": 3}, headers=alice["headers"]).status_code == 422


def test_search_works(client, alice):
    assert (
        client.post("/search", json={"query": "theft"}, headers=alice["headers"]).status_code == 200
    )


# --- uploads ----------------------------------------------------------------


def test_upload_supported_unsupported_and_oversized(client, alice):
    ok = client.post(
        "/upload",
        files={"file": ("note.txt", b"rent agreement text", "text/plain")},
        headers=alice["headers"],
    )
    assert ok.status_code == 200, ok.text
    exe = client.post(
        "/upload",
        files={"file": ("x.exe", b"MZ", "application/octet-stream")},
        headers=alice["headers"],
    )
    assert exe.status_code == 400
    huge = client.post(
        "/upload",
        files={"file": ("big.txt", b"a" * (60 * 1024 * 1024), "text/plain")},
        headers=alice["headers"],
    )
    assert huge.status_code in (400, 413), huge.status_code
    traversal = client.post(
        "/upload", files={"file": ("../../evil.txt", b"x", "text/plain")}, headers=alice["headers"]
    )
    assert traversal.status_code in (200, 400)
    if traversal.status_code == 200:
        assert ".." not in traversal.json()["metadata"].get("source_document", "")


# --- ownership / IDOR -------------------------------------------------------


def test_cross_user_session_access_is_rejected(client, alice, bob):
    chat = client.post(
        "/chat",
        json={"question": "What is the punishment for theft under BNS?"},
        headers=alice["headers"],
    )
    assert chat.status_code == 200, chat.text
    session_id = chat.json()["session_id"]
    message_id = chat.json()["message_id"]

    own = client.get("/history", params={"session_id": session_id}, headers=alice["headers"])
    assert own.status_code == 200

    for headers in (bob["headers"], {}):
        stolen = client.get("/history", params={"session_id": session_id}, headers=headers)
        assert stolen.status_code in (401, 403, 404), (
            headers and "bob" or "anon",
            stolen.status_code,
            stolen.text[:200],
        )
        deleted = client.delete("/session", params={"session_id": session_id}, headers=headers)
        assert deleted.status_code in (401, 403, 404)
        chat_delete = client.delete("/chat", params={"session_id": session_id}, headers=headers)
        assert chat_delete.status_code in (401, 403, 404)
        continued = client.post(
            "/chat", json={"question": "continue", "session_id": session_id}, headers=headers
        )
        assert continued.status_code in (401, 403, 404), continued.status_code
        feedback = client.post(
            "/feedback",
            json={"session_id": session_id, "message_id": message_id, "rating": 1},
            headers=headers,
        )
        assert feedback.status_code in (401, 403, 404)

    # Alice's data is intact after the rejected attempts.
    assert (
        client.get(
            "/history", params={"session_id": session_id}, headers=alice["headers"]
        ).status_code
        == 200
    )


def test_cross_user_document_delete_rejected(client, alice, bob):
    uploaded = client.post(
        "/upload",
        files={"file": ("a.txt", b"alice private text", "text/plain")},
        headers=alice["headers"],
    )
    assert uploaded.status_code == 200
    document_id = uploaded.json()["document_id"]
    assert client.delete(f"/documents/{document_id}", headers=bob["headers"]).status_code in (
        403,
        404,
    )
    assert client.delete(f"/documents/{document_id}").status_code in (401, 403, 404)
    listed = client.get("/documents", headers=bob["headers"])
    assert listed.status_code == 200
    assert document_id not in str(listed.json())


def test_admin_routes_reject_normal_user(client, alice):
    for path in ("/admin/phase3/metrics", "/admin/documents/unowned"):
        assert client.get(path, headers=alice["headers"]).status_code in (401, 403)
        assert client.get(path).status_code in (401, 403)


# --- drafting / deletion ----------------------------------------------------


def test_draft_cross_user_access_rejected(client, alice, bob):
    session_id = f"draft-{uuid.uuid4().hex[:8]}"
    started = client.post(
        "/draft",
        json={"session_id": session_id, "message": "Mujhe rent agreement banana hai"},
        headers=alice["headers"],
    )
    assert started.status_code in (200, 400, 422, 502, 503), started.status_code
    for path, body in (
        ("/draft", {"session_id": session_id, "message": "hello"}),
        ("/draft/export", {"draft_id": "nonexistent", "session_id": session_id, "format": "pdf"}),
        ("/draft/edit", {"draft_id": "nonexistent", "session_id": session_id, "instruction": "x"}),
    ):
        response = client.post(path, json=body, headers=bob["headers"])
        assert response.status_code in (400, 401, 403, 404, 422), (path, response.status_code)


def test_data_deletion_requires_auth_and_removes_account_data(client):
    assert client.delete("/me/data").status_code in (401, 403)
    user = _register(client)
    chat = client.post("/chat", json={"question": "What is Section 420?"}, headers=user["headers"])
    session_id = chat.json()["session_id"]
    deleted = client.delete("/me/data", headers=user["headers"])
    assert deleted.status_code == 200, deleted.text
    after = client.get("/history", params={"session_id": session_id}, headers=user["headers"])
    assert after.status_code in (200, 401, 403, 404)
    if after.status_code == 200:
        assert not after.json().get("messages")


def test_malware_and_spoofed_uploads_are_rejected(client, alice):
    eicar = rb"X5O!P%@AP[4\PZX54(P^)7CC)7}$EICAR-STANDARD-ANTIVIRUS-TEST-FILE!$H+H*"
    infected = client.post(
        "/upload", files={"file": ("eicar.txt", eicar, "text/plain")}, headers=alice["headers"]
    )
    assert infected.status_code == 400, infected.text
    spoofed = client.post(
        "/upload",
        files={"file": ("contract.pdf", b"MZ\x90\x00" + b"\x00" * 64, "application/pdf")},
        headers=alice["headers"],
    )
    assert spoofed.status_code == 400, spoofed.text
    assert "does not match" in spoofed.text
