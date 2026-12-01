import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.api import drafting
from app.core.exceptions import BadRequestError, DraftConflictError, ForbiddenError
from app.drafting.engine import LegalDraftEngine
from app.drafting.templates import get_template, list_templates
from app.drafting.templates.base import structure_sections_for
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES, workflow_labels
from app.schemas.drafting import DraftEditRequest, DraftGenerateResponse


@pytest.mark.parametrize("language", sorted(SUPPORTED_WORKFLOW_LANGUAGES))
def test_user_can_edit_preview_text_for_all_catalogue_templates(language):
    engine = LegalDraftEngine()
    engine._require_draft = AsyncMock()
    engine.drafts.compare_and_swap = AsyncMock(return_value=True)
    engine._append_version = AsyncMock()
    engine.llm.chat = AsyncMock()

    async def check():
        for template in list_templates():
            fields = {
                field.key: f"Source {index}" for index, field in enumerate(template.required_fields)
            }
            sections = {
                heading: "Initial text" for heading in structure_sections_for(template.category)
            }
            heading = next(iter(sections))
            engine._require_draft.return_value = {
                "draft_type": template.draft_id,
                "fields": fields,
                "sections": sections,
                "language": language,
                "version": 3,
                "lifecycle_state": "preview_ready",
            }
            text = workflow_labels(language)["outcome"]
            result = await engine.edit_sections("owned-draft", {heading: text}, {}, 3)
            assert text in result.sections[heading]
            assert result.version == 4
            assert result.fields == fields
            assert result.generation_mode == "user_edited"

    asyncio.run(check())
    engine.llm.chat.assert_not_awaited()


def test_stale_preview_cannot_overwrite_a_newer_version():
    engine = LegalDraftEngine()
    engine._require_draft = AsyncMock(
        return_value={
            "draft_type": "police_complaint",
            "version": 4,
            "lifecycle_state": "preview_ready",
        }
    )
    engine.drafts.compare_and_swap = AsyncMock()
    with pytest.raises(DraftConflictError):
        asyncio.run(engine.edit_sections("draft", {"Facts of the Case": "Edited"}, {}, 3))
    engine.drafts.compare_and_swap.assert_not_awaited()


def test_stale_field_editor_is_rejected_before_model_generation():
    engine = LegalDraftEngine()
    engine._require_draft = AsyncMock(
        return_value={
            "draft_type": "police_complaint",
            "version": 4,
            "lifecycle_state": "preview_ready",
        }
    )
    engine._render_regenerated_content = AsyncMock()
    with pytest.raises(DraftConflictError):
        asyncio.run(engine.regenerate("draft", {"applicant_name": "Old edit"}, expected_version=3))
    engine._render_regenerated_content.assert_not_awaited()


def test_invalid_phone_and_non_numeric_money_cannot_be_saved():
    from app.drafting.workflow_policy import validate_editor_fields

    with pytest.raises(BadRequestError):
        validate_editor_fields(
            get_template("police_complaint"), {"applicant_mobile": "12"}, "english"
        )
    with pytest.raises(BadRequestError):
        validate_editor_fields(
            get_template("rent_agreement"), {"monthly_rent_amount": "not a number"}, "english"
        )


def test_bulk_field_edit_updates_only_the_current_draft_memory(monkeypatch):
    template = get_template("police_complaint")
    fields = {field.key: "Provided value" for field in template.required_fields}
    fields["applicant_name"] = "New supplied name"
    draft = {
        "_id": "draft",
        "draft_type": template.draft_id,
        "fields": fields,
        "session_id": "owned-session",
        "user_id": "owner",
        "language": "english",
    }
    response = DraftGenerateResponse(
        status="complete",
        draft_id="draft",
        template_id=template.draft_id,
        template_name=template.name,
        fields=fields,
        language="english",
    )
    engine = SimpleNamespace(
        drafts=SimpleNamespace(find_by_id=AsyncMock(return_value=draft)),
        regenerate=AsyncMock(return_value=response),
    )
    store = SimpleNamespace(load=AsyncMock(return_value={"draft_id": "draft"}), update=AsyncMock())
    monkeypatch.setattr(drafting, "LegalDraftEngine", lambda: engine)
    monkeypatch.setattr(drafting, "ConversationMemoryStore", lambda: store)
    request = DraftEditRequest(
        draft_id="draft", fields={"applicant_name": fields["applicant_name"]}
    )
    asyncio.run(drafting.edit_draft(request, user_id="owner"))
    store.update.assert_awaited_once_with(
        "owned-session", draft_fields=fields, draft_language="english"
    )
    store.load.return_value = {"draft_id": "different-current-draft"}
    store.update.reset_mock()
    asyncio.run(drafting.edit_draft(request, user_id="owner"))
    store.update.assert_not_awaited()
    with pytest.raises(ForbiddenError):
        asyncio.run(drafting.edit_draft(request, user_id="another-user"))


def test_section_editor_checks_ownership_before_saving(monkeypatch):
    draft = {"_id": "draft", "draft_type": "police_complaint", "user_id": "owner"}
    engine = SimpleNamespace(
        drafts=SimpleNamespace(find_by_id=AsyncMock(return_value=draft)), edit_sections=AsyncMock()
    )
    monkeypatch.setattr(drafting, "LegalDraftEngine", lambda: engine)
    request = DraftEditRequest(
        draft_id="draft", sections={"Facts of the Case": "Edited text"}, expected_version=1
    )
    with pytest.raises(ForbiddenError):
        asyncio.run(drafting.edit_draft(request, user_id="other"))
    engine.edit_sections.assert_not_awaited()
