"""Analysis cache: hits, invalidation, isolation, and never caching a failure."""

import asyncio

import pytest
from document_test_support import (
    FakeRedis,
    document_text,
    error,
    happy_handler,
    is_segment,
    is_synthesis,
    long_rows,
    make_service,
    ok,
    segment_payload,
    synthesis_payload,
)

from app.cache.redis_client import redis_client
from app.core.config import settings
from app.core.exceptions import ForbiddenError
from app.schemas.document import DocumentAnalysisRequest
from app.services.document_analysis_cache import document_analysis_cache
from app.services.phase3 import AuditService


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> FakeRedis:
    async def _no_audit(self: AuditService, **kwargs: object) -> None:
        return None

    fake = FakeRedis()
    monkeypatch.setattr(AuditService, "record", _no_audit)
    monkeypatch.setattr(redis_client, "_client", fake)
    monkeypatch.setattr(settings, "document_analysis_max_chars", 12_000)
    monkeypatch.setattr(settings, "document_analysis_cache_enabled", True)
    monkeypatch.setattr(settings, "document_analysis_segment_retries", 0)
    return fake


def _analyze(service, document_id: str = "doc-1", user: str = "u1", session: str = "s1"):
    request = DocumentAnalysisRequest(document_id=document_id, session_id=session)
    return asyncio.run(service.analyze(request, authenticated_user_id=user))


def test_second_analysis_of_the_same_document_is_served_from_cache() -> None:
    service, llm = make_service(happy_handler, long_rows())
    first = _analyze(service)
    calls = len(llm.prompts)
    assert first.cached is False and first.analysis_status == "completed"

    second = _analyze(service)

    assert len(llm.prompts) == calls  # no further model calls
    assert second.cached is True
    assert second.executive_summary == first.executive_summary
    assert {c.name for c in second.analyzed_clauses} == {"Termination", "Jurisdiction"}


def test_cache_is_isolated_between_documents() -> None:
    service, llm = make_service(happy_handler, long_rows())
    _analyze(service, "doc-1")
    first_calls = len(llm.prompts)
    result = _analyze(service, "doc-2")
    assert result.cached is False
    assert len(llm.prompts) > first_calls


def test_cache_never_bypasses_the_ownership_check() -> None:
    service, _ = make_service(happy_handler, long_rows())
    _analyze(service)  # owner warms the cache
    with pytest.raises(ForbiddenError):
        _analyze(service, user="intruder", session="other-session")


def test_a_changed_document_is_not_answered_from_the_old_analysis() -> None:
    service, llm = make_service(happy_handler, long_rows())
    _analyze(service)
    calls = len(llm.prompts)
    service_b, llm_b = make_service(happy_handler, long_rows(marker="EDITED "))
    result = _analyze(service_b)
    assert result.cached is False
    assert len(llm_b.prompts) > 0 and calls > 0


def test_a_changed_prompt_or_setting_is_a_different_cache_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service, llm = make_service(happy_handler, long_rows())
    _analyze(service)
    calls = len(llm.prompts)
    monkeypatch.setattr(settings, "document_injection_policy", "exclude")
    result = _analyze(service)
    assert result.cached is False and len(llm.prompts) > calls


def test_a_failed_analysis_is_not_cached_and_the_retry_runs_again() -> None:
    state = {"fail": True}

    def flaky(prompt: str):
        if state["fail"]:
            return error("timeout")
        return happy_handler(prompt)

    service, _llm = make_service(flaky, long_rows())
    failed = _analyze(service)
    assert failed.analysis_status == "fallback" and failed.cached is False

    state["fail"] = False
    recovered = _analyze(service)
    assert recovered.analysis_status == "completed" and recovered.cached is False
    again = _analyze(service)
    assert again.cached is True


def test_a_partial_retry_reuses_finished_sections_and_only_redoes_failures() -> None:
    state = {"fail_last": True}

    def handler(prompt: str):
        if is_synthesis(prompt):
            return ok(synthesis_payload())
        if state["fail_last"] and "exclusive jurisdiction" in prompt:
            return error("provider_error")
        return ok(segment_payload(document_text(prompt)))

    service, llm = make_service(handler, long_rows())
    partial = _analyze(service)
    assert partial.analysis_status == "partial"
    first_segment_calls = sum(1 for p in llm.prompts if is_segment(p))

    state["fail_last"] = False
    complete = _analyze(service)

    second_segment_calls = sum(1 for p in llm.prompts if is_segment(p)) - first_segment_calls
    assert complete.analysis_status == "completed"
    assert second_segment_calls == 1  # only the section that failed before
    assert {"Termination", "Jurisdiction"} <= {c.name for c in complete.analyzed_clauses}


def test_concurrent_requests_for_one_document_share_one_analysis() -> None:
    service, llm = make_service(happy_handler, long_rows())

    async def both():
        request = DocumentAnalysisRequest(document_id="doc-1", session_id="s1")
        return await asyncio.gather(
            service.analyze(request, authenticated_user_id="u1"),
            service.analyze(request, authenticated_user_id="u1"),
        )

    first, second = asyncio.run(both())
    single_run_calls = len(llm.prompts)
    assert {first.cached, second.cached} == {False, True}
    # one pipeline run: N segments + 1 synthesis, not twice that
    segments = sum(1 for p in llm.prompts if is_segment(p))
    assert single_run_calls == segments + 1


def test_invalidating_a_document_removes_every_entry(_isolate: FakeRedis) -> None:
    service, _ = make_service(happy_handler, long_rows())
    _analyze(service)
    assert any(":seg:" in key for key in _isolate.kv)
    assert any(":doc-1:" in key for key in _isolate.kv)

    removed = asyncio.run(document_analysis_cache.invalidate_document("doc-1"))

    assert removed > 0
    assert not [key for key in _isolate.kv if ":doc-1:" in key]
    after = _analyze(service)
    assert after.cached is False


def test_invalidation_failure_is_raised_not_swallowed(_isolate: FakeRedis) -> None:
    service, _ = make_service(happy_handler, long_rows())
    _analyze(service)
    _isolate.fail = True
    with pytest.raises(ConnectionError):
        asyncio.run(document_analysis_cache.invalidate_document("doc-1"))


def test_a_redis_outage_degrades_to_no_cache_not_an_error(_isolate: FakeRedis) -> None:
    _isolate.fail = True
    service, llm = make_service(happy_handler, long_rows())
    result = _analyze(service)
    assert result.analysis_status == "completed" and result.cached is False
    assert len(llm.prompts) > 0


def test_pasted_text_is_never_cached(_isolate: FakeRedis) -> None:
    service, _ = make_service(
        lambda prompt: ok(
            {
                "executive_summary": "s",
                "legal_summary": "l",
                "important_clauses": [],
                "important_dates": [],
                "important_names": [],
                "important_sections": [],
                "key_risks": [],
                "action_items": [],
                "missing_information": [],
                "structured_data": {},
                "confidence": 0.5,
            }
        )
    )
    asyncio.run(service.analyze(DocumentAnalysisRequest(text="Some pasted agreement text.")))
    assert _isolate.kv == {}


def test_cache_can_be_disabled(monkeypatch: pytest.MonkeyPatch, _isolate: FakeRedis) -> None:
    monkeypatch.setattr(settings, "document_analysis_cache_enabled", False)
    service, llm = make_service(happy_handler, long_rows())
    _analyze(service)
    calls = len(llm.prompts)
    result = _analyze(service)
    assert result.cached is False and len(llm.prompts) == 2 * calls
    assert _isolate.kv == {}
