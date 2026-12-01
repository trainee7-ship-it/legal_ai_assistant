"""Coverage for the controlled General Knowledge (GK) fallback
(`app.core.gk_fallback`) -- the opt-in path that lets an out-of-KB legal
question be answered from the LLM's general knowledge instead of the bare
strict-RAG refusal, gated so it can never fabricate a citation, never fire
for a query needing a specific/current provision, and never override the
hardcoded safety-guidance categories.
"""

import pytest

from app.core.constants import (
    general_knowledge_currency_note,
    general_knowledge_disclaimer,
    general_knowledge_label,
)
from app.core.gk_fallback import (
    eligible,
    general_knowledge_answer,
    is_off_topic_answer,
    is_urgent_safety_category,
    needs_currency_note,
    off_topic_answer,
)
from app.llm.base import ChatMessage, LLMProvider, LLMResponse


class _FakeProvider(LLMProvider):
    def __init__(self, response: LLMResponse) -> None:
        self.provider_name = "fake"
        self.model = "fake-model"
        self._response = response
        self.calls = 0
        self.last_messages: list[ChatMessage] | None = None

    async def chat(self, messages, temperature: float = 0.1) -> LLMResponse:
        self.calls += 1
        self.last_messages = messages
        return self._response.model_copy()

    async def stream(self, messages, temperature: float = 0.1):
        yield self._response.content

    async def health(self) -> bool:
        return True


def _response(content: str) -> LLMResponse:
    return LLMResponse(content=content, model="fake-model", provider="fake")


# --- eligibility gating -----------------------------------------------------


@pytest.mark.parametrize(
    "question",
    [
        "Section 302 kya hai",
        "What is Section 138 of the NI Act?",
        "IPC 420 explain karo",
    ],
)
def test_specific_provision_queries_are_eligible(question: str) -> None:
    assert eligible(question)


@pytest.mark.parametrize(
    "question",
    [
        "What is the latest amendment to the Consumer Protection Act?",
        "What is the current law on cheque bounce?",
        "vartaman kanoon kya hai is baare mein",
        "who is the current pm of india",
        "who is the cji of india",
    ],
)
def test_currency_sensitive_queries_are_eligible_and_get_a_note(question: str) -> None:
    assert eligible(question)
    assert needs_currency_note(question)


@pytest.mark.asyncio
async def test_currency_sensitive_answer_carries_the_outdated_note() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: MEDIUM\n\nThe Prime Minister heads the Union government.")
    )
    answer = await general_knowledge_answer(provider, "who is the current pm of india", "english")
    assert answer is not None
    assert general_knowledge_currency_note("english") in answer
    assert answer.startswith("The Prime Minister")


@pytest.mark.asyncio
async def test_ordinary_answer_has_no_currency_note() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nAn FIR is the first report of a crime.")
    )
    answer = await general_knowledge_answer(provider, "FIR kya hota hai", "english")
    assert answer is not None
    assert general_knowledge_currency_note("english") not in answer


@pytest.mark.asyncio
async def test_bare_section_question_is_answered_and_may_echo_the_number() -> None:
    provider = _FakeProvider(
        _response(
            "CONFIDENCE: MEDIUM\n\nSection 2 usually holds the definitions; which Act do you mean?"
        )
    )
    assert await general_knowledge_answer(provider, "sec 2", "english") is not None


@pytest.mark.asyncio
async def test_unrequested_section_number_is_still_rejected() -> None:
    provider = _FakeProvider(_response("CONFIDENCE: HIGH\n\nSee Section 99 for the penalty."))
    assert await general_knowledge_answer(provider, "sec 2", "english") is None


@pytest.mark.asyncio
async def test_off_topic_flag_returns_a_dynamic_scope_note_not_a_labeled_answer() -> None:
    class _Scripted(_FakeProvider):
        async def chat(self, messages, temperature: float = 0.1) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                return _response("CONFIDENCE: OFF_TOPIC")
            return _response("I am a legal assistant, so I cannot help with Python code.")

    provider = _Scripted(_response(""))
    answer = await general_knowledge_answer(
        provider, "write python code for a calculator", "english"
    )
    assert is_off_topic_answer(answer)
    assert "Python code" in answer
    assert general_knowledge_label("english") not in answer


@pytest.mark.asyncio
async def test_off_topic_note_falls_back_to_static_text_on_provider_error() -> None:
    provider = _FakeProvider(
        LLMResponse(content="", model="fake-model", provider="fake", error="boom", error_kind="x")
    )
    answer = await off_topic_answer(provider, "pizza recipe", "english")
    assert is_off_topic_answer(answer)
    assert "legal assistant" in answer


def test_urgent_safety_categories_defer_to_fixed_guidance() -> None:
    question = "my husband beats me and threatens me, what do I do"
    assert is_urgent_safety_category(question)
    assert not eligible(question)


@pytest.mark.parametrize(
    "question",
    [
        "sec 14 of indian constitution",
        "Article 14 of the Constitution kya hai",
        "संविधान की धारा 14 क्या है",
    ],
)
def test_constitution_article_queries_are_eligible(question: str) -> None:
    assert eligible(question)


@pytest.mark.asyncio
async def test_source_label_is_a_footer_not_a_header() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nArticle 14 guarantees equality before law.")
    )
    answer = await general_knowledge_answer(provider, "sec 14 of indian constitution", "english")
    assert answer is not None
    assert answer.startswith("Article 14 guarantees")
    assert answer.index(general_knowledge_label("english")) > answer.index("equality")


def test_ordinary_out_of_kb_question_is_eligible() -> None:
    assert eligible("What is the general process for registering a partnership firm in India?")


def test_empty_question_is_not_eligible() -> None:
    assert not eligible("")
    assert not eligible("   ")


# --- general_knowledge_answer: acceptance -----------------------------------


@pytest.mark.asyncio
async def test_accepts_medium_confidence_answer_with_no_citations() -> None:
    provider = _FakeProvider(
        _response(
            "CONFIDENCE: MEDIUM\n\nIn general, partnership firms in India are governed by partnership "
            "law and may optionally be registered with the Registrar of Firms."
        )
    )
    answer = await general_knowledge_answer(
        provider, "How do I register a partnership firm?", "english"
    )
    assert answer is not None
    assert general_knowledge_label("english") in answer
    assert general_knowledge_disclaimer("english") in answer
    assert "Registrar of Firms" in answer
    assert "CONFIDENCE" not in answer


@pytest.mark.asyncio
async def test_accepts_high_confidence_answer() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nGenerally speaking, this is a civil matter.")
    )
    answer = await general_knowledge_answer(
        provider, "Is this a civil or criminal matter generally?", "english"
    )
    assert answer is not None


@pytest.mark.asyncio
async def test_labels_and_disclaims_in_requested_language() -> None:
    provider = _FakeProvider(_response("CONFIDENCE: MEDIUM\n\nयह सामान्य जानकारी है।"))
    answer = await general_knowledge_answer(provider, "generic legal process question", "hindi")
    assert answer is not None
    assert general_knowledge_label("hindi") in answer
    assert general_knowledge_disclaimer("hindi") in answer


# --- general_knowledge_answer: rejection ------------------------------------


@pytest.mark.asyncio
async def test_rejects_low_confidence() -> None:
    provider = _FakeProvider(_response("CONFIDENCE: LOW\n\nI'm not sure about this."))
    answer = await general_knowledge_answer(provider, "some obscure legal question", "english")
    assert answer is None


@pytest.mark.asyncio
async def test_rejects_missing_confidence_tag() -> None:
    provider = _FakeProvider(_response("Here is an answer with no confidence tag at all."))
    answer = await general_knowledge_answer(provider, "some legal question", "english")
    assert answer is None


@pytest.mark.asyncio
async def test_rejects_fabricated_section_citation() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nThis is governed by Section 42 of the relevant Act, 2015.")
    )
    answer = await general_knowledge_answer(provider, "generic legal process question", "english")
    assert answer is None


@pytest.mark.asyncio
async def test_rejects_fabricated_case_citation() -> None:
    provider = _FakeProvider(
        _response(
            "CONFIDENCE: HIGH\n\nAs held in Sharma v. State, this principle generally applies."
        )
    )
    answer = await general_knowledge_answer(provider, "generic legal process question", "english")
    assert answer is None


@pytest.mark.asyncio
async def test_rejects_on_provider_error() -> None:
    provider = _FakeProvider(
        LLMResponse(
            content="",
            model="fake-model",
            provider="fake",
            error="connection failed",
            error_kind="timeout",
        )
    )
    answer = await general_knowledge_answer(provider, "generic legal process question", "english")
    assert answer is None


@pytest.mark.asyncio
async def test_never_calls_llm_for_ineligible_question() -> None:
    provider = _FakeProvider(_response("CONFIDENCE: HIGH\n\nShould never be reached."))
    answer = await general_knowledge_answer(
        provider, "my husband beats me and threatens me, what do I do", "english"
    )
    assert answer is None
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_constitution_answer_may_name_the_amendment_act_and_gets_addendum() -> None:
    provider = _FakeProvider(
        _response(
            "CONFIDENCE: HIGH\n\nArticle 2 lets Parliament admit new States; see also the "
            "Constitution (Seventh Amendment) Act, 1956 on reorganisation."
        )
    )
    answer = await general_knowledge_answer(provider, "sec 2 of indian constitution", "english")
    assert answer is not None
    assert "Constitution of India exception" in provider.last_messages[0].content


@pytest.mark.asyncio
async def test_non_constitution_answer_with_act_year_is_still_rejected() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nSee the Consumer Protection Act, 2019.")
    )
    assert await general_knowledge_answer(provider, "generic consumer question", "english") is None


@pytest.mark.asyncio
async def test_constitution_answer_may_echo_the_users_section_wording() -> None:
    provider = _FakeProvider(
        _response(
            "CONFIDENCE: HIGH\n\nThe Constitution has Articles, not a 'Section 2'. Article 2 lets Parliament admit new States."
        )
    )
    assert await general_knowledge_answer(provider, "sec 2 of indian constitution", "english")


@pytest.mark.asyncio
async def test_constitution_answer_still_rejects_an_invented_section() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nArticle 2 ... see Section 99 of the Foo law.")
    )
    assert (
        await general_knowledge_answer(provider, "sec 2 of indian constitution", "english") is None
    )


@pytest.mark.asyncio
async def test_rejects_answer_containing_a_code_block() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nHere is a program:\n```python\nprint('Parts')\n```")
    )
    answer = await general_knowledge_answer(
        provider,
        "write a python program to print the chapters of the indian constitution",
        "english",
    )
    assert answer is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        "Cheque return hone par notice milne ke 15 din ke andar payment karna hoga.",
        "You must send the demand notice within 30 days of the bank memo.",
        "The complaint has to be filed within one month.",
    ],
)
async def test_unsourced_time_period_in_a_general_knowledge_answer_is_rejected(body: str) -> None:
    provider = _FakeProvider(_response(f"CONFIDENCE: HIGH\n\n{body}"))
    assert (
        await general_knowledge_answer(provider, "cheque bounce hone par kya remedy hai", "english")
        is None
    )


@pytest.mark.asyncio
async def test_period_the_user_supplied_may_be_echoed_in_a_general_knowledge_answer() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nYou mention 30 days; that is a matter to check in the Act.")
    )
    answer = await general_knowledge_answer(
        provider, "my notice period is 30 days, is that fine?", "english"
    )
    assert answer is not None


@pytest.mark.asyncio
async def test_general_knowledge_prompt_forbids_numeric_time_limits() -> None:
    provider = _FakeProvider(
        _response("CONFIDENCE: HIGH\n\nAn FIR is the first report of a crime.")
    )
    await general_knowledge_answer(provider, "FIR kya hota hai", "english")
    assert provider.last_messages is not None
    assert "Never state a numeric time limit" in provider.last_messages[0].content
