import asyncio
import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.drafting.conversation import DraftConversationEngine
from app.drafting.document_facts import REVIEW_ONLY_FIELDS
from app.drafting.engine import LegalDraftEngine
from app.drafting.recommendation import recommend
from app.drafting.templates import list_templates
from app.drafting.templates.base import structure_sections_for
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES, workflow_labels
from app.drafting.workflow_policy import enrich_profile, remove_repeated_paragraphs

LANGUAGES = sorted(SUPPORTED_WORKFLOW_LANGUAGES)


@pytest.mark.parametrize("language", LANGUAGES)
def test_every_catalogue_template_requires_confirmation_before_generation(language):
    engine = DraftConversationEngine()
    engine._checkpoint_collected_fields = AsyncMock()
    engine.draft_engine.generate = AsyncMock()

    async def check():
        for template in list_templates():
            memory = {
                "draft_language": language,
                "draft_template_id": template.draft_id,
                "draft_fields": {field.key: "Supplied value" for field in template.required_fields},
            }
            result = await engine._finalize_generation_reply("test", template, memory, language)
            assert result.info.stage == "confirm_summary", (language, template.draft_id)
            assert memory["draft_stage"] == "confirm_summary"

    asyncio.run(check())
    engine.draft_engine.generate.assert_not_awaited()


@pytest.mark.parametrize("language", LANGUAGES)
def test_identity_amount_and_contact_survive_for_all_templates(language):
    for template in list_templates():
        fields = {
            field.key: f"User supplied {index} ४२"
            for index, field in enumerate(template.all_fields())
        }
        sections = {
            heading: "Initial text" for heading in structure_sections_for(template.category)
        }
        LegalDraftEngine._ensure_verbatim_fields(sections, template, fields, language)
        text = "\n".join(sections.values())
        for field in template.all_fields():
            # Preparation/review metadata (execution date, court, fees...) is
            # deliberately kept out of the body so it is not asserted as a fact.
            if field.key in REVIEW_ONLY_FIELDS:
                assert fields[field.key] not in text, (language, template.draft_id, field.key)
                continue
            if (
                field.must_appear_verbatim
                or field.field_type in {"date", "tel", "email", "number"}
                or field.key.endswith(("_name", "_address", "_amount", "_date", "_number"))
            ):
                assert fields[field.key] in text, (language, template.draft_id, field.key)


def test_stage_role_and_domain_do_not_recommend_unrelated_documents():
    assert recommend({"user_role": "accused", "case_stage": "pre_litigation"}).tier == "none"
    result = recommend({"issues": ["dissolution_of_marriage"], "case_stage": "pre_litigation"})
    assert [item.draft_id for item in result.candidates] == ["divorce_petition"]


def test_current_need_is_a_drafting_request_not_feedback():
    from app.intent.classifier import ConversationIntentClassifier

    result = ConversationIntentClassifier().classify("I need a draft", {})
    assert result.intent == "Draft Generation"


def test_divorce_topic_is_recognized_from_catalogue_without_a_model():
    from app.drafting.discovery import extract_issues

    assert "dissolution_of_marriage" in extract_issues("divorce ka")
    assert "dissolution_of_marriage" in extract_issues("मुझे विवाह विच्छेद चाहिए")


def test_intake_topic_answer_is_not_intercepted_as_a_dictionary_question():
    from app.intent.classifier import ConversationIntentMatch
    from app.services.chat_service import ChatService

    service = ChatService()
    match = ConversationIntentMatch("Legal Dictionary", 0.9, False, "bare topic")
    assert not service._is_draft_interruption(match, {"draft_stage": "describe_problem"}, "divorce")


@pytest.mark.parametrize("language", LANGUAGES)
def test_semantic_intake_accepts_only_catalogue_values_with_actual_evidence(language):
    quote = workflow_labels(language)["outcome"]
    payload = {
        "issues": [
            {"value": "dissolution_of_marriage", "evidence": quote},
            {"value": "child_custody", "evidence": "not in user's input"},
        ],
        "desired_reliefs": [],
        "user_role": [],
    }
    llm = SimpleNamespace(chat=AsyncMock(return_value=SimpleNamespace(content=json.dumps(payload))))
    profile = {}
    asyncio.run(enrich_profile(profile, quote, language, llm))
    assert profile["issues"] == ["dissolution_of_marriage"]
    assert "user_role" not in profile


def test_repeated_filler_removed_without_dropping_short_party_lines():
    paragraph = "The supplied factual point remains the same. " * 4
    sections = {
        "Facts of the Case": paragraph + "\n\n" + paragraph,
        "Signatures": "Same address\n\nSame address",
    }
    result = remove_repeated_paragraphs(sections)
    assert result["Facts of the Case"] == paragraph
    assert result["Signatures"] == sections["Signatures"]


def test_name_and_amount_substrings_do_not_count_as_preserved_facts():
    from app.drafting.templates import get_template

    template = get_template("rent_agreement")
    sections = {"Terms and Conditions": "Ramesh will pay 1000."}
    LegalDraftEngine._ensure_verbatim_fields(
        sections, template, {"party_a_name": "Ram", "monthly_rent_amount": "100"}
    )
    assert "Landlord Name: Ram." in sections["Terms and Conditions"]
    assert "Monthly Rent (Rs.): 100." in sections["Terms and Conditions"]


@pytest.mark.public_localization
@pytest.mark.parametrize("language", LANGUAGES)
def test_public_localization_covers_every_template_without_personal_data(language, monkeypatch):
    from app.drafting import public_localization as localization
    from app.drafting.field_label_translations import localized_field_label

    monkeypatch.setattr(localization, "_CACHE", {})
    monkeypatch.setattr(localization, "_load_cache", lambda language: None)
    monkeypatch.setattr(localization, "_save_cache", lambda language: None)
    payloads = []

    async def translate(messages, **kwargs):
        payload = json.loads(messages[0].content.split("\n", 1)[1])
        payloads.append(payload)
        native = workflow_labels(language)["review"]
        translated = {
            key: native + " " + " ".join(re.findall(r"\{[^{}]+\}", value))
            for key, value in payload.items()
        }
        return SimpleNamespace(content=json.dumps(translated, ensure_ascii=False))

    async def check():
        for template in list_templates():
            assert await localization.prime_public_labels(
                language, template, SimpleNamespace(chat=translate)
            )
            if language not in {"english", "hinglish"}:
                for field in template.all_fields():
                    assert localized_field_label(template.draft_id, field, language) != field.label

    asyncio.run(check())
    assert all(
        not key.startswith(("supplied", "document_body", "user"))
        for payload in payloads
        for key in payload
    )


@pytest.mark.public_localization
def test_bad_metadata_translation_does_not_populate_cache(monkeypatch):
    from app.drafting import public_localization as localization

    monkeypatch.setattr(localization, "_CACHE", {})
    monkeypatch.setattr(localization, "_load_cache", lambda language: None)
    monkeypatch.setattr(localization, "_save_cache", lambda language: None)
    llm = SimpleNamespace(
        chat=AsyncMock(return_value=SimpleNamespace(content='{"unexpected":"bad"}'))
    )
    assert not asyncio.run(localization.prime_public_labels("assamese", list_templates()[0], llm))
    assert ("assamese", "unexpected") not in localization._CACHE
    assert "bad" not in localization._CACHE.values()


@pytest.mark.public_localization
def test_semantically_invalid_public_label_is_retried_in_isolation(monkeypatch):
    from app.drafting import discovery, heading_translations
    from app.drafting import public_localization as localization

    monkeypatch.setattr(localization, "_CACHE", {})
    monkeypatch.setattr(localization, "_LOADED", set())
    monkeypatch.setattr(localization, "_DEFAULTS", {"wrapper:retry_test": "Review details"})
    monkeypatch.setattr(localization, "CATEGORY_SECTIONS", {})
    monkeypatch.setattr(heading_translations, "_HEADING_TRANSLATIONS", {})
    monkeypatch.setattr(discovery, "INDIAN_STATES", {})
    monkeypatch.setattr(localization, "_load_cache", lambda language: None)
    monkeypatch.setattr(localization, "_save_cache", lambda language: None)
    calls = 0

    async def translate(messages, **kwargs):
        nonlocal calls
        calls += 1
        payload = json.loads(messages[0].content.split("\n", 1)[1])
        value = "Review details" if calls == 1 else "వివరాలను సమీక్షించండి"
        return SimpleNamespace(
            content=json.dumps({key: value for key in payload}, ensure_ascii=False)
        )

    ok = asyncio.run(
        localization.prime_public_labels("telugu", None, SimpleNamespace(chat=translate))
    )

    assert ok is True
    assert calls == 2
    assert localization._CACHE[("telugu", "wrapper:retry_test")] == "వివరాలను సమీక్షించండి"


@pytest.mark.public_localization
def test_state_proper_names_are_not_mistranslated(monkeypatch):
    from app.drafting import discovery, heading_translations
    from app.drafting import public_localization as localization

    monkeypatch.setattr(localization, "_CACHE", {})
    monkeypatch.setattr(localization, "_LOADED", set())
    monkeypatch.setattr(localization, "_DEFAULTS", {})
    monkeypatch.setattr(localization, "CATEGORY_SECTIONS", {})
    monkeypatch.setattr(heading_translations, "_HEADING_TRANSLATIONS", {})
    monkeypatch.setattr(discovery, "INDIAN_STATES", {"uk": "Uttarakhand"})
    monkeypatch.setattr(localization, "_load_cache", lambda language: None)
    monkeypatch.setattr(localization, "_save_cache", lambda language: None)

    async def should_not_translate(*args, **kwargs):
        raise AssertionError("canonical state names must not be sent for translation")

    ok = asyncio.run(
        localization.prime_public_labels("telugu", None, SimpleNamespace(chat=should_not_translate))
    )

    assert ok is True
    assert localization._CACHE[("telugu", "state:Uttarakhand")] == "Uttarakhand"
