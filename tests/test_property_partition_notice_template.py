"""Regression: `property_partition_notice` collected `property_description` (a
required textarea) and then dropped it from the deterministic fallback, because
the template declared no `particulars_fields` and the verbatim safety net skips
required textareas. Sibling notices declare their structured details there."""

import asyncio
from unittest.mock import AsyncMock

from app.drafting.engine import LegalDraftEngine
from app.drafting.templates import get_template
from app.llm.base import LLMResponse
from app.schemas.drafting import DraftPreviewRequest

DRAFT_ID = "property_partition_notice"


def _preview(language: str = "english", **extra: str) -> str:
    template = get_template(DRAFT_ID)
    fields = {f.key: f"Value for {f.key}" for f in template.required_fields}
    fields["property_description"] = "Flat 4B, Rose Apartments, 12 MG Road, Pune"
    fields.update(extra)
    engine = LegalDraftEngine()
    engine.llm.chat = AsyncMock(return_value=LLMResponse(content="", model="test", provider="test"))
    response = asyncio.run(
        engine.preview(DraftPreviewRequest(draft_id=DRAFT_ID, language=language, fields=fields))
    )
    assert response.generated_by_llm is False
    return "\n".join(response.sections.values())


def test_template_declares_particulars_that_exist_as_fields() -> None:
    template = get_template(DRAFT_ID)
    assert "property_description" in template.particulars_fields
    keys = {f.key for f in template.all_fields()}
    assert set(template.particulars_fields) <= keys


def test_property_description_is_rendered_verbatim_in_the_fallback() -> None:
    text = _preview()
    assert "Flat 4B, Rose Apartments, 12 MG Road, Pune" in text
    # Rendered once as a particular, not duplicated by the verbatim safety net.
    assert text.count("Flat 4B, Rose Apartments, 12 MG Road, Pune") == 1


def test_optional_particulars_appear_only_when_supplied() -> None:
    without = _preview()
    assert "Title deed dated 2001" not in without

    with_docs = _preview(property_documents="Title deed dated 2001", death_date="2024-03-05")
    assert "Title deed dated 2001" in with_docs
    assert "2024" in with_docs


def test_property_description_survives_in_hindi() -> None:
    text = _preview(language="hindi")
    assert "Flat 4B, Rose Apartments, 12 MG Road, Pune" in text
