"""2026-10-07 follow-ups: cheap rejection of impossible citations, `/voice/speak`
failure modes, and streaming timing parity.

* "BNSS 9999" / "section 5 of the Martian Penal Code" spent 10-14s in a
  corpus-wide filtered ANN/BM25 scan whose every result was provably empty (or
  discarded). Retrieval now proves emptiness with an indexed lookup first.
* `/voice/speak` answered an unexplained 502 for very short text because the
  provider treats it as a prompt; the real cause is now distinguished.
* A stream's `done` event carries `total_request_ms` like a normal response.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from app.api import voice_router
from app.api.voice_router import SpeakRequest, TTSError
from app.rag.retriever import LegalRetriever
from app.rag.types import DocumentChunk
from app.rag.vector_store import VectorStore
from app.services.chat_service import ChatService


class _CountingEmbeddings:
    def __init__(self) -> None:
        self.calls = 0

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [[0.0] for _ in texts]


class _MissStore(VectorStore):
    """A corpus in which the cited provision does not exist."""

    def __init__(self, *, any_match: bool = False, vocabulary: set[str] | None = None) -> None:
        self.any_match = any_match
        self.vocabulary = vocabulary
        self.search_calls: list[dict[str, Any]] = []

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        raise NotImplementedError

    async def search(self, query_embedding, query, top_k, filters, mode="hybrid"):
        self.search_calls.append(dict(filters))
        return []

    async def delete_by_source(self, source_document: str) -> int:
        raise NotImplementedError

    async def find_by_section_number(self, section_number, filters):
        return []

    async def find_named_section(self, section_number, act_name, filters, known_variants=None):
        return []

    async def has_matching_chunks(self, filters: dict[str, Any]) -> bool:
        return self.any_match

    async def identity_vocabulary(self) -> set[str] | None:
        return self.vocabulary


def _retrieve(store: _MissStore, query: str, embeddings: _CountingEmbeddings):
    retriever = LegalRetriever(embeddings=embeddings, vector_store=store)
    timings: dict[str, float] = {}
    result = asyncio.run(
        retriever.retrieve(
            query, top_k=5, filters={}, intent="SECTION_LOOKUP", stage_timings=timings
        )
    )
    return result, timings


class TestImpossibleCitationsSkipTheExpensiveScan:
    def test_known_act_with_unsatisfiable_section_never_embeds_or_searches(self) -> None:
        embeddings, store = _CountingEmbeddings(), _MissStore(any_match=False)
        (_rewritten, results), timings = _retrieve(store, "BNSS 9999", embeddings)
        assert results == []
        assert embeddings.calls == 0
        assert store.search_calls == []
        assert timings["retrieval_skipped_unsatisfiable_filter"] == 1.0

    def test_unknown_act_whose_name_matches_no_document_skips_the_unscoped_fallback(
        self,
    ) -> None:
        # Section 5 exists in other Acts, so the filter itself is satisfiable...
        embeddings = _CountingEmbeddings()
        store = _MissStore(any_match=True, vocabulary={"hindu", "marriage", "contract"})
        (_rewritten, results), _timings = _retrieve(
            store, "Explain section 5 of the Martian Penal Code", embeddings
        )
        assert results == []
        # ...but only the Act-scoped search ran: the act-agnostic retry, whose
        # results would all be discarded for naming no real Act, did not.
        assert all("act_name" in call for call in store.search_calls)
        assert len(store.search_calls) == 1

    def test_unknown_act_that_does_exist_still_gets_the_fallback(self) -> None:
        embeddings = _CountingEmbeddings()
        store = _MissStore(any_match=True, vocabulary={"hindu", "marriage", "martian", "penal"})
        _retrieve(store, "Explain section 5 of the Martian Penal Code", embeddings)
        assert any("act_name" not in call for call in store.search_calls)

    def test_a_store_that_cannot_say_never_causes_a_skip(self) -> None:
        embeddings = _CountingEmbeddings()
        store = _MissStore(any_match=True, vocabulary=None)
        _retrieve(store, "Explain section 5 of the Martian Penal Code", embeddings)
        assert any("act_name" not in call for call in store.search_calls)


class TestSpeakFailureModes:
    def _patch_provider(self, monkeypatch: pytest.MonkeyPatch, behaviour) -> list[str]:
        sent: list[str] = []

        async def fake_post(speech_text: str) -> dict[str, Any]:
            sent.append(speech_text)
            return await behaviour(speech_text)

        monkeypatch.setattr(voice_router, "_post_tts", fake_post)
        monkeypatch.setattr(voice_router.settings, "gemini_api_key", "test-key")
        return sent

    @staticmethod
    def _audio() -> dict[str, Any]:
        return {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {
                                "inlineData": {
                                    "mimeType": "audio/L16;codec=pcm;rate=24000",
                                    "data": "AAAAAA==",
                                }
                            }
                        ]
                    }
                }
            ]
        }

    @pytest.mark.parametrize("text", ["नमस्ते", "வணக்கம்", "Hello", "Hi"])
    def test_short_text_the_provider_cannot_speak_is_a_clear_422(
        self, monkeypatch: pytest.MonkeyPatch, text: str
    ) -> None:
        async def provider(_speech_text: str) -> dict[str, Any]:
            # What the provider really does for one-word input: 200, no audio part.
            return {"candidates": [{"finishReason": "OTHER"}]}

        self._patch_provider(monkeypatch, provider)
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(voice_router.voice_speak(SpeakRequest(text=text)))
        assert exc_info.value.status_code == 422
        assert exc_info.value.detail["code"] == "tts_text_too_short"
        assert exc_info.value.detail["provider_detail"] == "finishReason=OTHER"

    @pytest.mark.parametrize("text", ["नमस्ते", "வணக்கம்", "Hello", "Hi"])
    def test_short_text_the_provider_does_speak_succeeds(
        self, monkeypatch: pytest.MonkeyPatch, text: str
    ) -> None:
        async def provider(_speech_text: str) -> dict[str, Any]:
            return self._audio()

        sent = self._patch_provider(monkeypatch, provider)
        result = asyncio.run(voice_router.voice_speak(SpeakRequest(text=text)))
        assert result["audio_format"] == "wav"
        assert result["audio_base64"]
        assert sent == [text]  # the user's words are sent untouched

    def test_longer_multilingual_text_is_spoken(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def provider(_speech_text: str) -> dict[str, Any]:
            return self._audio()

        text = "आपका स्वागत है। This is a longer multilingual sentence. வணக்கம் நண்பரே."
        sent = self._patch_provider(monkeypatch, provider)
        assert asyncio.run(voice_router.voice_speak(SpeakRequest(text=text)))["audio_base64"]
        assert sent == [text]

    @pytest.mark.parametrize(
        ("error", "status", "code"),
        [
            (TTSError(429, "tts_quota_exceeded", "quota"), 429, "tts_quota_exceeded"),
            (TTSError(503, "tts_provider_unavailable", "down"), 503, "tts_provider_unavailable"),
            (TTSError(503, "tts_provider_unreachable", "net"), 503, "tts_provider_unreachable"),
        ],
    )
    def test_provider_failures_are_structured_not_an_unexplained_502(
        self, monkeypatch: pytest.MonkeyPatch, error: TTSError, status: int, code: str
    ) -> None:
        async def provider(_speech_text: str) -> dict[str, Any]:
            raise error

        self._patch_provider(monkeypatch, provider)
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(voice_router.voice_speak(SpeakRequest(text="Hello there my friend")))
        assert exc_info.value.status_code == status
        assert exc_info.value.detail["code"] == code
        assert exc_info.value.detail["message"]

    def test_the_provider_rejecting_text_as_a_prompt_is_a_422(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def provider(_speech_text: str) -> dict[str, Any]:
            raise TTSError(422, "tts_text_not_speakable", "refused", "provider said no")

        self._patch_provider(monkeypatch, provider)
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(voice_router.voice_speak(SpeakRequest(text="Hi")))
        assert exc_info.value.status_code == 422
        assert exc_info.value.detail["code"] == "tts_text_not_speakable"
        assert exc_info.value.detail["provider_detail"] == "provider said no"

    def test_a_reply_with_no_audio_part_is_reported_as_such(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def provider(_speech_text: str) -> dict[str, Any]:
            return {"candidates": [{"content": {"parts": [{"text": "words"}]}}]}

        self._patch_provider(monkeypatch, provider)
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                voice_router.voice_speak(
                    SpeakRequest(text="A much longer sentence than the short-text limit.")
                )
            )
        assert exc_info.value.status_code == 502
        assert exc_info.value.detail["code"] == "tts_no_audio"

    def test_voice_chat_helper_still_degrades_to_text_only(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def provider(_speech_text: str) -> dict[str, Any]:
            raise TTSError(429, "tts_quota_exceeded", "quota")

        self._patch_provider(monkeypatch, provider)
        assert asyncio.run(voice_router.gemini_text_to_speech("Hello there my friend")) is None


class TestStreamTimingParity:
    def test_done_event_gains_total_request_ms_and_keeps_total_ms(self) -> None:
        done = {"event": "done", "data": {"stage_timings_ms": {"total_ms": 12.0}}}
        out = ChatService._with_stream_total_request_ms(done, 0.0)
        timings = out["data"]["stage_timings_ms"]
        assert timings["total_ms"] == 12.0
        assert timings["total_request_ms"] > 0
        assert done["data"]["stage_timings_ms"] == {"total_ms": 12.0}  # input not mutated

    def test_token_events_pass_through_untouched(self) -> None:
        token = {"event": "token", "data": "hello"}
        assert ChatService._with_stream_total_request_ms(token, 0.0) is token

    def test_handle_turn_stream_stamps_the_done_event(self) -> None:
        async def inner(*_args: Any, **_kwargs: Any):
            yield {"event": "token", "data": "hi"}
            yield {"event": "done", "data": {"stage_timings_ms": {"total_ms": 5.0}}}

        async def preflight(*_args: Any, **_kwargs: Any):
            return "session-1", None

        async def acquire(*_args: Any, **_kwargs: Any):
            return "token"

        async def release(*_args: Any, **_kwargs: Any) -> None:
            return None

        service = ChatService.__new__(ChatService)
        service._run_shared_preflight = preflight  # type: ignore[method-assign]
        service._acquire_turn_lock = acquire  # type: ignore[method-assign]
        service._release_turn_lock = release  # type: ignore[method-assign]
        service.answer_stream = inner  # type: ignore[method-assign]

        async def collect() -> list[dict[str, Any]]:
            request = SimpleNamespace(
                model_copy=lambda update: SimpleNamespace(**update), question="q"
            )
            return [event async for event in service.handle_turn_stream(request)]

        events = asyncio.run(collect())
        assert events[0] == {"event": "token", "data": "hi"}
        timings = events[1]["data"]["stage_timings_ms"]
        assert timings["total_ms"] == 5.0
        assert "total_request_ms" in timings


class TestUnknownActOnlyQueries:
    VOCABULARY = frozenset({"indian", "penal", "code", "negotiable", "instruments", "act", "hindu"})

    def _retrieve(self, query: str):
        embeddings = _CountingEmbeddings()
        store = _MissStore(any_match=True, vocabulary=set(self.VOCABULARY))
        _result, timings = _retrieve(store, query, embeddings)
        return embeddings, store, timings

    @pytest.mark.parametrize(
        "query",
        ["Martian Penal Code", "What is the Martian Penal Code?", "Explain Martian Penal Code."],
    )
    def test_a_title_naming_no_indexed_act_is_rejected_before_any_search(self, query: str) -> None:
        embeddings, store, timings = self._retrieve(query)
        assert embeddings.calls == 0
        assert store.search_calls == []
        assert timings["retrieval_skipped_unknown_act"] == 1.0

    @pytest.mark.parametrize(
        "query",
        [
            "Indian Penal Code",  # every distinctive word is indexed
            "What is the Hindu Act?",
            "Negotiable Instrumnts Act",  # a typo of an indexed word, not an unknown Act
            "Is cheque bounce an offence under the Martian Penal Code or the NI Act?",  # has content
        ],
    )
    def test_anything_else_still_searches(self, query: str) -> None:
        embeddings, store, _timings = self._retrieve(query)
        assert embeddings.calls >= 1 or store.search_calls

    def test_a_store_without_a_vocabulary_never_skips(self) -> None:
        embeddings = _CountingEmbeddings()
        store = _MissStore(any_match=True, vocabulary=None)
        _retrieve(store, "Martian Penal Code", embeddings)
        assert embeddings.calls >= 1


class TestProviderStatusMapping:
    """`_post_tts` / `synthesize_speech` against a mocked Gemini HTTP layer."""

    @staticmethod
    def _patch_http(monkeypatch: pytest.MonkeyPatch, handler) -> None:
        import httpx

        real_client = httpx.AsyncClient

        def factory(*_args: Any, **kwargs: Any):
            kwargs.pop("transport", None)
            return real_client(transport=httpx.MockTransport(handler), **kwargs)

        monkeypatch.setattr(voice_router.httpx, "AsyncClient", factory)
        monkeypatch.setattr(voice_router.settings, "gemini_api_key", "test-key")

    @pytest.mark.parametrize(
        ("status", "body", "code", "http_status"),
        [
            (429, {"error": {"message": "quota"}}, "tts_quota_exceeded", 429),
            (
                400,
                {
                    "error": {
                        "message": "Model tried to generate text, but it should only be used for TTS"
                    }
                },
                "tts_text_not_speakable",
                422,
            ),
            (500, {"error": {"message": "internal"}}, "tts_provider_unavailable", 503),
            (503, {"error": {"message": "overloaded"}}, "tts_provider_unavailable", 503),
            (403, {"error": {"message": "key rejected"}}, "tts_provider_rejected", 502),
        ],
    )
    def test_http_errors_become_structured_errors(
        self, monkeypatch: pytest.MonkeyPatch, status: int, body: dict, code: str, http_status: int
    ) -> None:
        import httpx

        self._patch_http(monkeypatch, lambda _request: httpx.Response(status, json=body))
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                voice_router.voice_speak(SpeakRequest(text="A sentence long enough to speak."))
            )
        assert exc_info.value.status_code == http_status
        assert exc_info.value.detail["code"] == code
        assert exc_info.value.detail["provider_detail"] in (body["error"]["message"][:200], "")

    def test_a_network_failure_is_a_503_not_a_502(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import httpx

        def boom(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route")

        self._patch_http(monkeypatch, boom)
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(
                voice_router.voice_speak(SpeakRequest(text="A sentence long enough to speak."))
            )
        assert (exc_info.value.status_code, exc_info.value.detail["code"]) == (
            503,
            "tts_provider_unreachable",
        )

    def test_a_good_response_is_returned_as_wav(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import base64

        import httpx

        pcm = base64.b64encode(b"\x00\x01" * 400).decode()
        body = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"inlineData": {"mimeType": "audio/L16;rate=24000", "data": pcm}}]
                    }
                }
            ]
        }
        self._patch_http(monkeypatch, lambda _request: httpx.Response(200, json=body))
        result = asyncio.run(
            voice_router.voice_speak(SpeakRequest(text="आपका स्वागत है। This is a longer sentence."))
        )
        assert base64.b64decode(result["audio_base64"])[:4] == b"RIFF"

    def test_empty_text_is_rejected_before_any_provider_call(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._patch_http(monkeypatch, lambda _r: pytest.fail("provider must not be called"))
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(voice_router.voice_speak(SpeakRequest(text="   ")))
        assert exc_info.value.status_code == 400

    def test_missing_api_key_is_a_clear_503(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(voice_router.settings, "gemini_api_key", "")
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(voice_router.voice_speak(SpeakRequest(text="A sentence long enough.")))
        assert (exc_info.value.status_code, exc_info.value.detail["code"]) == (
            503,
            "tts_not_configured",
        )
