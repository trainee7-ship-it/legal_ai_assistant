"""2026-10-07: contextual follow-up stability, stream/non-stream crosswalk parity
and the deterministic unknown-Act refusal.

* "Which court should I approach?" carries no pronoun, so the classifier labelled
  it General Legal Information, retrieval ran on the bare follow-up and ~half the
  runs fell to General Knowledge. Resolution is now deterministic around the LLM.
* `/chat/stream` ran ordinary semantic retrieval for an unmapped crosswalk
  question that `/chat` correctly declined.
"""

from __future__ import annotations

import asyncio
import inspect
from types import SimpleNamespace
from typing import Any

import pytest

from app.cache.response_cache import ResponseCache
from app.core.constants import no_verified_context_message, unknown_act_sentence
from app.intent.followup_context import (
    deterministic_rewrite,
    find_context_anchor,
    is_context_dependent,
    rewrite_preserves_anchor,
)
from app.rag.retriever import act_title_only
from app.schemas.analysis import IntentResponse
from app.services import chat_service
from app.services.chat_service import ChatService, _request_timings

BNSS_CHAIN = [
    {"role": "user", "content": "What is BNSS Section 35?"},
    {"role": "assistant", "content": "Section 35 lets police arrest without a warrant."},
    {"role": "user", "content": "Can I get bail under this section?"},
    {"role": "assistant", "content": "Bail depends on the offence."},
    {"role": "user", "content": "What documents do I need?"},
]
SALARY = [
    {"role": "user", "content": "My employer has not paid my salary."},
    {"role": "assistant", "content": "You may approach the Labour Commissioner."},
    {"role": "user", "content": "Which court should I approach?"},
]


class TestContextDependence:
    @pytest.mark.parametrize(
        "question",
        [
            "Which court should I approach for this?",
            "Which court should I approach?",
            "Where should I file this?",
            "What documents do I need?",
            "Can I get bail under this section?",
            "Police arrested me under this provision. What should I do next?",
            "What is the time limit for it?",
        ],
    )
    def test_questions_that_name_no_matter_are_context_dependent(self, question: str) -> None:
        assert is_context_dependent(question)

    @pytest.mark.parametrize(
        "question",
        [
            "My landlord is refusing to return my deposit.",
            "My employer has not paid my salary.",
            "Which court handles cheque bounce cases?",
            "What is bail?",
            "What is FIR?",
            "What is the punishment for theft?",
            "What is BNSS Section 35?",
            "Section 420 equivalent in BNS",
            "Hello",
            "",
        ],
    )
    def test_self_contained_questions_are_never_rewritten(self, question: str) -> None:
        assert not is_context_dependent(question)

    def test_other_scripts_are_left_to_the_classifier(self) -> None:
        assert not is_context_dependent("इसके लिए मुझे किस अदालत में जाना होगा?")


class TestContextAnchor:
    def test_anchor_is_the_last_self_contained_turn_and_keeps_the_chain(self) -> None:
        anchor = find_context_anchor(BNSS_CHAIN, "What documents do I need?")
        assert anchor is not None
        assert anchor.question == "What is BNSS Section 35?"
        assert (anchor.act, anchor.section) == ("BNSS", "35")
        assert anchor.citation == "BNSS Section 35"
        assert anchor.intervening == ("Can I get bail under this section?",)

    def test_anchor_for_a_matter_without_a_citation_uses_its_distinctive_words(self) -> None:
        anchor = find_context_anchor(SALARY, "Which court should I approach?")
        assert anchor is not None
        assert anchor.section is None
        assert "salary" in anchor.topic_words

    def test_no_earlier_matter_means_no_anchor(self) -> None:
        only = [{"role": "user", "content": "Which court should I approach?"}]
        assert find_context_anchor(only, "Which court should I approach?") is None


class TestRewriteValidation:
    def test_rewrite_keeping_the_cited_provision_is_trusted(self) -> None:
        anchor = find_context_anchor(BNSS_CHAIN, "What documents do I need?")
        assert anchor is not None
        assert rewrite_preserves_anchor("Documents needed for bail under BNSS Section 35?", anchor)
        # the Act written out in full counts as the Act
        assert rewrite_preserves_anchor(
            "Which court for an arrest under Section 35 of the Bharatiya Nagarik Suraksha Sanhita?",
            anchor,
        )

    @pytest.mark.parametrize(
        "rewrite",
        ["What documents do I need?", "What documents are needed for bail?", "", "BNSS documents"],
    )
    def test_rewrite_that_lost_the_provision_is_rejected(self, rewrite: str) -> None:
        anchor = find_context_anchor(BNSS_CHAIN, "What documents do I need?")
        assert anchor is not None
        assert not rewrite_preserves_anchor(rewrite, anchor)

    def test_rewrite_for_a_topic_anchor_needs_a_distinctive_word(self) -> None:
        anchor = find_context_anchor(SALARY, "Which court should I approach?")
        assert anchor is not None
        assert rewrite_preserves_anchor("Which court handles unpaid salary claims?", anchor)
        assert not rewrite_preserves_anchor("Which court should I approach?", anchor)

    def test_deterministic_rewrite_carries_matter_chain_and_question(self) -> None:
        anchor = find_context_anchor(BNSS_CHAIN, "What documents do I need?")
        assert anchor is not None
        text = deterministic_rewrite(anchor, "What documents do I need?")
        assert text.splitlines() == [
            "What is BNSS Section 35?",
            "Can I get bail under this section?",
            "Follow-up instruction: What documents do I need?",
        ]


class _FakeLLM:
    def __init__(self, content: str = "", error: bool = False) -> None:
        self.content, self.error = content, error

    async def chat(self, *_args: Any, **_kwargs: Any):
        return SimpleNamespace(content=self.content, error="boom" if self.error else None)


def _service(llm: _FakeLLM) -> ChatService:
    service = ChatService.__new__(ChatService)
    service.llm = llm  # type: ignore[assignment]
    return service


def _memory(messages: list[dict[str, str]]) -> dict[str, Any]:
    return {"messages": messages, "summary": ""}


class TestResolveFollowup:
    QUESTION = "Which court should I approach for this?"

    def _resolve(self, llm: _FakeLLM) -> str:
        messages = [*BNSS_CHAIN[:2], {"role": "user", "content": self.QUESTION}]
        return asyncio.run(
            _service(llm)._resolve_followup_question(self.QUESTION, _memory(messages))
        )

    def test_a_good_llm_rewrite_is_used(self) -> None:
        good = "Which court should I approach for an arrest without warrant under BNSS Section 35?"
        assert self._resolve(_FakeLLM(good)) == good

    def test_an_llm_rewrite_that_lost_the_matter_is_replaced_deterministically(self) -> None:
        resolved = self._resolve(_FakeLLM("Which court should I approach?"))
        assert "BNSS Section 35" in resolved
        assert resolved.endswith(f"Follow-up instruction: {self.QUESTION}")

    def test_an_empty_llm_rewrite_is_replaced_deterministically(self) -> None:
        assert "BNSS Section 35" in self._resolve(_FakeLLM(""))

    def test_an_llm_error_is_replaced_deterministically(self) -> None:
        assert "BNSS Section 35" in self._resolve(_FakeLLM(error=True))

    def test_without_an_anchor_the_llm_rewrite_is_returned_unchanged(self) -> None:
        only = [{"role": "user", "content": "Which court should I approach?"}]
        result = asyncio.run(
            _service(_FakeLLM("anything the model says"))._resolve_followup_question(
                "Which court should I approach?", _memory(only)
            )
        )
        assert result == "anything the model says"


class TestShouldResolve:
    def test_unrecognised_follow_up_is_resolved_when_an_anchor_exists(self) -> None:
        memory = _memory(SALARY)
        for label in ("General Legal Information", "Legal Procedure", "Legal Advice"):
            assert ChatService._should_resolve_followup(
                label, "Which court should I approach?", memory
            )

    def test_classifier_follow_up_label_always_resolves(self) -> None:
        assert ChatService._should_resolve_followup(
            "Follow-up Question", "iska kya matlab", _memory(SALARY)
        )

    def test_special_intents_are_never_rewritten(self) -> None:
        for label in ("Translation", "Draft Generation", "Summarization", "General Conversation"):
            assert not ChatService._should_resolve_followup(
                label, "Which court should I approach?", _memory(SALARY)
            )

    def test_a_self_contained_question_is_left_alone(self) -> None:
        memory = _memory(
            [*SALARY[:2], {"role": "user", "content": "Which court handles cheque bounce cases?"}]
        )
        assert not ChatService._should_resolve_followup(
            "General Legal Information", "Which court handles cheque bounce cases?", memory
        )


def test_an_unresolved_context_dependent_question_is_never_cached() -> None:
    cache = ResponseCache.__new__(ResponseCache)
    assert asyncio.run(cache.lookup("Which court should I approach?", "english", "x")) == (
        None,
        "miss",
    )
    # store() must return before touching any backend (none is configured on this instance)
    assert asyncio.run(cache.store("Which court should I approach?", "english", "x", {})) is None


class TestCrosswalkStreamParity:
    def test_both_pipelines_route_through_the_same_helper(self) -> None:
        for name in ("_answer_within_deadline", "answer_stream"):
            assert "_unmapped_crosswalk_response(" in inspect.getsource(getattr(ChatService, name))

    def _service(self) -> ChatService:
        service = ChatService.__new__(ChatService)

        async def recommendation(*_a: Any, **_k: Any):
            return None

        async def finalize(_request, _sid, _lang, _memory, answer, label, *_rest, **_kw):
            return SimpleNamespace(
                answer=answer, label=label, model_dump=lambda mode="json": {"answer": answer}
            )

        async def reminders(response, *_a: Any, **_k: Any):
            return response

        service._contextual_recommendation = recommendation  # type: ignore[method-assign]
        service._finalize_intent_response = finalize  # type: ignore[method-assign]
        service._append_conversation_reminders = reminders  # type: ignore[method-assign]
        return service

    def _call(self, question: str, intent: str = "LEGAL_CROSSWALK"):
        return asyncio.run(
            self._service()._unmapped_crosswalk_response(
                SimpleNamespace(),
                "s1",
                "english",
                {},
                IntentResponse(
                    intent=intent, legal_category="General Law", reason="t", confidence=0.9
                ),
                question,
                0.0,
                None,
                False,
            )
        )

    def test_unmapped_crosswalk_gets_the_safe_reply(self) -> None:
        response = self._call("IPC 498A equivalent in BNS")
        assert response is not None
        assert response.label == "LEGAL_CROSSWALK"
        assert "won't guess" in response.answer

    def test_a_verified_mapping_runs_the_normal_pipeline(self) -> None:
        assert self._call("Section 420 equivalent in BNS") is None

    def test_other_intents_are_untouched(self) -> None:
        assert self._call("IPC 498A equivalent in BNS", intent="SECTION_LOOKUP") is None


class TestUnknownActRefusal:
    def test_title_only_queries_are_recognised(self) -> None:
        assert act_title_only("Martian Penal Code") == "Martian Penal Code"
        assert act_title_only("What is the Martian Penal Code?") == "Martian Penal Code"
        assert act_title_only("Is cheque bounce an offence under the Martian Penal Code?") is None

    def test_sentence_states_only_what_was_established(self) -> None:
        text = unknown_act_sentence("Martian Penal Code", "english")
        assert "could not find" in text and "Martian Penal Code" in text
        assert "does not exist" not in text
        assert "Knowledge Base" in unknown_act_sentence("Martian Penal Code", "hinglish")

    def test_refusal_is_deterministic_and_adds_the_sentence(self, monkeypatch) -> None:
        monkeypatch.setattr(chat_service.settings, "kb_gap_autofetch_enabled", False)

        async def no_disclosure(*_a: Any, **_k: Any):
            return None

        service = ChatService.__new__(ChatService)
        service._unverified_candidate_disclosure = no_disclosure  # type: ignore[method-assign]
        token = _request_timings.set({"retrieval_skipped_unknown_act": 1.0})
        try:
            answer = asyncio.run(
                service._no_verified_context_answer("Martian Penal Code", "english")
            )
        finally:
            _request_timings.reset(token)
        assert answer.startswith(no_verified_context_message("english"))
        assert "titled “Martian Penal Code”" in answer

    def test_general_knowledge_is_skipped_when_the_act_is_proven_unknown(self, monkeypatch) -> None:
        called = []

        async def fake_gk(*_a: Any, **_k: Any):
            called.append(1)
            return "general answer"

        monkeypatch.setattr(chat_service, "general_knowledge_answer", fake_gk)
        monkeypatch.setattr(chat_service.settings, "general_knowledge_fallback_enabled", True)
        service = ChatService.__new__(ChatService)
        service.llm = None  # type: ignore[assignment]
        skipped = asyncio.run(
            service._general_knowledge_or_none(
                "Martian Penal Code", "english", {"retrieval_skipped_unknown_act": 1.0}
            )
        )
        used = asyncio.run(service._general_knowledge_or_none("What is bail?", "english", {}))
        assert skipped is None and called == [1]
        assert used == "general answer"


class TestMatterRetrievalMerge:
    def test_matter_query_is_the_anchor_turn_when_the_question_was_resolved(self) -> None:
        memory = _memory(SALARY)
        query = ChatService._matter_query_for_followup(
            "Which court should I approach?",
            "Which court should I approach to recover my unpaid salary?",
            memory,
        )
        assert query == "My employer has not paid my salary."

    def test_no_matter_query_when_nothing_was_resolved_or_there_is_no_memory(self) -> None:
        same = "Which court should I approach?"
        assert ChatService._matter_query_for_followup(same, same, _memory(SALARY)) is None
        assert ChatService._matter_query_for_followup(same, "resolved", None) is None
        assert ChatService._matter_query_for_followup(same, "resolved", _memory([])) is None

    def test_merge_appends_only_new_hits_and_never_reorders_the_resolved_results(self) -> None:
        from app.schemas.common import RetrievedChunk

        def chunk(chunk_id: str) -> RetrievedChunk:
            return RetrievedChunk(chunk_id=chunk_id, score=0.5, text=chunk_id, metadata={})

        resolved = [chunk("a"), chunk("b")]
        matter = [chunk("b"), chunk("c"), chunk("d"), chunk("e"), chunk("f"), chunk("g")]
        merged = ChatService._merge_matter_hits(resolved, matter, limit=3)
        assert [c.chunk_id for c in merged] == ["a", "b", "c", "d", "e"]
