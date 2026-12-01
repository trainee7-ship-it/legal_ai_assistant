from dataclasses import replace

from app.drafting.citation_registry import audit_template_citations, verified_hints
from app.drafting.engine import LegalDraftEngine
from app.drafting.matrix_qa import EmptyLegalRetriever, OfflineDraftLLM, synthetic_fields
from app.drafting.templates import get_template, list_templates
from app.schemas.drafting import DraftPreviewRequest


def test_every_section_bearing_template_has_a_verified_registry_entry():
    findings = {
        template.draft_id: audit_template_citations(template)
        for template in list_templates()
        if template.applicable_sections_hint
    }
    assert all(not items for items in findings.values()), findings


def test_mismatched_section_hint_is_blocked_and_reported():
    template = get_template("cheque_bounce_notice")
    changed = replace(template, applicable_sections_hint=["Section 420"])
    assert verified_hints(changed) == (["Negotiable Instruments Act, 1881"], [])
    assert any(
        item["code"] == "citation_hint_mismatch" for item in audit_template_citations(changed)
    )


def test_registry_returns_only_verified_hints():
    template = get_template("cyber_crime_complaint")
    acts, sections = verified_hints(template)
    assert "Information Technology Act, 2000" in acts
    assert sections == ["Section 66", "Section 66C", "Section 66D"]


def test_preview_response_exposes_only_registry_verified_hints():
    import asyncio

    template = get_template("cheque_bounce_notice")
    engine = LegalDraftEngine()
    engine.llm = OfflineDraftLLM()
    engine.retriever = EmptyLegalRetriever()
    response = asyncio.run(
        engine.preview(
            DraftPreviewRequest(
                draft_id=template.draft_id,
                fields=synthetic_fields(template),
            )
        )
    )
    assert response.applicable_sections == ["Section 138", "Section 142"]
