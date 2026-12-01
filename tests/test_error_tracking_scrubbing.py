"""Sentry stays off without a DSN and never forwards user content or credentials."""

from app.core.config import settings
from app.observability import errors


def test_disabled_without_a_dsn(monkeypatch) -> None:
    monkeypatch.setattr(settings, "sentry_dsn", "")
    monkeypatch.setattr(errors, "_initialised", False)
    assert errors.setup_error_tracking() is False


def test_scrub_removes_bodies_cookies_user_and_auth_headers() -> None:
    event = {
        "request": {
            "data": {"question": "my private legal problem"},
            "cookies": {"session": "x"},
            "query_string": "session_id=abc",
            "headers": {"Authorization": "Bearer secret", "X-Api-Key": "k", "Accept": "json"},
        },
        "user": {"id": "u1", "email": "a@example.com"},
        "breadcrumbs": {"values": [{"message": "m", "data": {"body": "text"}}]},
    }
    cleaned = errors.scrub_event(event)
    assert cleaned is not None
    text = repr(cleaned)
    assert "private legal problem" not in text
    assert "Bearer secret" not in text
    assert "a@example.com" not in text
    assert cleaned["request"]["headers"]["Accept"] == "json"
    assert cleaned["request"]["headers"]["Authorization"] == "[Filtered]"


def test_scrub_tolerates_sparse_events() -> None:
    assert errors.scrub_event({}) == {}


def test_frame_locals_and_stray_bearer_strings_are_removed() -> None:
    event = {
        "exception": {
            "values": [
                {
                    "stacktrace": {
                        "frames": [
                            {
                                "vars": {
                                    "scope": {"headers": [["authorization", "Bearer abc.def.ghi"]]}
                                }
                            }
                        ]
                    }
                }
            ]
        },
        "extra": {"note": "failed with Authorization: Bearer abc.def.ghi today"},
    }
    cleaned = errors.scrub_event(event)
    text = repr(cleaned)
    assert "abc.def.ghi" not in text
    assert "vars" not in text
    assert cleaned["extra"]["note"] == "failed with Authorization: Bearer [Filtered] today"
    assert "\x01" not in text
