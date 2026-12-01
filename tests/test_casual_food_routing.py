import pytest

from app.intent.classifier import ConversationIntentClassifier


def test_scope_reply_falls_back_to_fixed_text_when_provider_fails():
    import asyncio
    from unittest.mock import AsyncMock

    from app.schemas.chat import ChatRequest
    from app.services.chat_service import ChatService

    service = ChatService()
    service.llm.chat = AsyncMock(side_effect=RuntimeError("provider down"))
    service._contextual_recommendation = AsyncMock(return_value=None)
    service._finalize_intent_response = AsyncMock(return_value="done")
    asyncio.run(
        service._respond_with_out_of_domain(
            ChatRequest(question="pizaa kha skta hu aaj"), "test", "hinglish", {}, 0
        )
    )
    from app.core.gk_fallback import _OFF_TOPIC_STATIC_POOLS

    assert (
        service._finalize_intent_response.call_args.args[4] in _OFF_TOPIC_STATIC_POOLS["hinglish"]
    )


def test_scope_reply_is_written_per_message_by_the_model():
    import asyncio
    from unittest.mock import AsyncMock

    from app.llm.base import LLMResponse
    from app.schemas.chat import ChatRequest
    from app.services.chat_service import ChatService

    service = ChatService()
    service.llm.chat = AsyncMock(
        return_value=LLMResponse(
            content="Main legal assistant hoon, pizza ke baare mein madad nahi kar sakta.",
            model="m",
            provider="p",
        )
    )
    service._contextual_recommendation = AsyncMock(return_value=None)
    service._finalize_intent_response = AsyncMock(return_value="done")
    asyncio.run(
        service._respond_with_out_of_domain(
            ChatRequest(question="pizza kaise banate hain"), "test", "hinglish", {}, 0
        )
    )
    assert "pizza" in service._finalize_intent_response.call_args.args[4]


@pytest.mark.parametrize(
    "message",
    [
        "pizaa kha skta hu aaj",
        "pizza kha sakta hu?",
        "piza khana hai",
        "burger khana hai",
        "burgr khana hai",
        "pizaz kha sakta hu?",
    ],
)
def test_food_chitchat_never_requests_legal_retrieval(message):
    result = ConversationIntentClassifier().classify(message, {})
    assert result.intent == "Out of Domain"


@pytest.mark.parametrize(
    "message",
    [
        "pizza shop refuses my refund",
        "consumer complaint against pizza shop",
        "pizza delivery contract dispute",
    ],
)
def test_food_legal_disputes_remain_in_legal_scope(message):
    result = ConversationIntentClassifier().classify(message, {})
    assert result.intent != "Out of Domain"


@pytest.mark.parametrize(
    "message",
    [
        "Tell me a funny joke.",
        "tell me a joke about lawyers",
        "ek joke sunao",
        "Who won the India vs Australia cricket match yesterday?",
        "IPL ka score kya hai",
        "मुझे बिरयानी की रेसिपी बताओ",
        "एक चुटकुला सुनाओ",
        "क्रिकेट मैच का स्कोर बताओ",
    ],
)
def test_jokes_sports_and_hindi_recipes_are_out_of_domain(message):
    """AUD-011: these reached legal retrieval (cricket pulled Lalita Kumari and a
    Constitution article) or, with the LLM unavailable, the "no verified
    document" refusal, instead of the scope reply."""
    assert ConversationIntentClassifier().classify(message, {}).intent == "Out of Domain"


@pytest.mark.parametrize(
    "message",
    [
        "My employer fired me for refusing to play in the company cricket match, is that legal?",
        "Is a joke about a judge contempt of court?",
        "defamation case over a joke posted online, which section applies",
    ],
)
def test_legal_questions_that_mention_these_words_stay_legal(message):
    assert ConversationIntentClassifier().classify(message, {}).intent != "Out of Domain"
