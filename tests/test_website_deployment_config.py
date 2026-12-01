import pytest
from fastapi.testclient import TestClient

from app.api.deps import get_current_user_id
from app.core.config import settings
from app.core.exceptions import UnauthorizedError
from app.main import create_app


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", [None, "Basic bad", "Bearer "])
async def test_website_mode_requires_a_valid_bearer(monkeypatch, authorization):
    monkeypatch.setattr(settings, "require_authentication", True)
    with pytest.raises(UnauthorizedError):
        await get_current_user_id(authorization)


def test_testing_frontend_can_be_disabled_without_removing_api(monkeypatch):
    monkeypatch.setattr(settings, "testing_frontend_mode", "off")
    monkeypatch.setattr(settings, "require_authentication", True)
    client = TestClient(create_app())
    assert client.get("/").status_code == 404
    assert client.get("/frontend-assets/app.js").status_code == 404
    assert client.post("/summarize", json={"text": "private text"}).status_code == 401
    assert client.get("/health/live").status_code == 200
