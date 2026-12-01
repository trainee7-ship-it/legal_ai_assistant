import asyncio
from unittest.mock import AsyncMock

import pytest

from app.core.config import settings
from app.drafting.content_completeness import (
    content_check,
    generation_guidance,
    intake_fields,
    naturally_short,
    restore_source_anchor_sentences,
)
from app.drafting.conversation import DraftTurnResult
from app.drafting.engine import LegalDraftEngine, _mentions_impact
from app.drafting.templates import get_template, list_templates
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES
from app.schemas.drafting import DraftPreviewRequest, DraftTurnInfo


@pytest.mark.parametrize("language", sorted(SUPPORTED_WORKFLOW_LANGUAGES))
def test_completeness_available_for_every_template_and_language(language):
    for template in list_templates():
        check = content_check(template, {}, {})
        assert set(check["recommended_fields"]) <= template.field_keys()
        assert len(template.field_keys()) == len(template.all_fields())
        assert "Never invent" in generation_guidance(template, {})


def test_short_document_exception_and_relevant_questions():
    resignation = get_template("resignation_letter")
    assert naturally_short(resignation)
    assert not intake_fields(resignation)
    assert not content_check(
        resignation, {"information_sought": "I resign."}, {"Request": "I resign."}
    )["revision_needed"]
    complaint = get_template("police_complaint")
    assert {"background_details", "chronology_details", "prior_actions"} <= {
        field.key for field in intake_fields(complaint)
    }
    assert "chronology_details" not in {
        field.key for field in intake_fields(get_template("rent_agreement"))
    }


def test_unicode_numeric_coverage_and_sparse_notice_triggers_depth_revision():
    template = get_template("legal_notice")
    assert (
        content_check(
            template,
            {"facts": "भुगतान ४५००० रुपये और रसीद १२३४५।"},
            {"Facts of the Case": "Payment INR 45,000; receipt 12345."},
        )["omitted_anchors"]
        == []
    )
    assert content_check(
        template,
        {"facts": "Payment 45000, receipt 12345."},
        {"Facts of the Case": "Receipt 12345."},
    )["omitted_anchors"] == ["45000"]
    assert content_check(
        template,
        {"facts": "Delivery did not happen."},
        {"Facts of the Case": "Delivery did not happen."},
    )["revision_needed"]


@pytest.mark.parametrize(
    ("language", "expected"),
    [
        ("english", "This draft is brief"),
        ("hindi", "यह ड्राफ्ट संक्षिप्त है"),
    ],
)
def test_brief_preview_surfaces_localized_warning(language: str, expected: str) -> None:
    result = DraftTurnResult(
        reply_text="Here is your draft.",
        info=DraftTurnInfo(
            stage="preview",
            template_id="legal_notice",
            template_name="Legal Notice",
            document_language=language,
            fields={"facts": "Short supplied fact."},
            sections={"Facts of the Case": "Short supplied fact."},
            generation_mode="llm",
        ),
    )

    assert result.info.content_status == "brief"
    assert result.info.review_status == "pending"
    assert result.reply_text.startswith("⚠️ ")
    assert expected in result.reply_text


def test_rich_source_brief_document_gets_targeted_section_revisions(monkeypatch):
    engine = LegalDraftEngine()
    monkeypatch.setattr(settings, "draft_legal_context_enabled", False)
    template = get_template("legal_notice")
    fields = {key: "Sample value" for key in template.required_field_keys()}
    fields["facts"] = (
        "On 1 September 2026, invoice 12345 recorded a payment of 45000. "
        + "The buyer supplied a written request describing the promised delivery and the seller's response. "
        * 8
    )
    fields["expected_relief"] = "Refund the supplied payment."
    initial = {"Facts of the Case": "A brief account."}
    revised = {"Introduction": fields["facts"]}
    engine._generate_once = AsyncMock(
        side_effect=[
            (initial, True, None),
            (revised, True, None),
            ({}, False, "Provider unavailable"),
        ]
    )
    request = DraftPreviewRequest(draft_id="legal_notice", fields=fields)
    result = asyncio.run(engine._render_sections(template, request))
    # The first targeted section succeeds; the next provider failure stops
    # the remaining repair calls instead of consuming the whole budget.
    assert engine._generate_once.await_count == 3
    repair = engine._generate_once.call_args_list[1].args[0]
    assert "revising exactly one section" in repair
    assert "SECTION TO WRITE: Introduction" in repair
    assert "Return only this exact heading" in repair
    assert "12345" in result.sections["Introduction"]
    assert "45000" in result.sections["Introduction"]
    assert "CURRENT SECTION, IF ANY:\n[missing]" in repair
    assert "## Facts of the Case\nA brief account." in repair


def test_failed_revision_retains_first_draft(monkeypatch):
    engine = LegalDraftEngine()
    monkeypatch.setattr(settings, "draft_legal_context_enabled", False)
    template = get_template("legal_notice")
    fields = {key: "Sample value" for key in template.required_field_keys()}
    fields["facts"] = "Payment 45000 and receipt 12345."
    engine._generate_once = AsyncMock(
        side_effect=[
            ({"Facts of the Case": "Original account."}, True, None),
            ({}, False, "Provider unavailable"),
        ]
    )
    result = asyncio.run(
        engine._render_sections(
            template, DraftPreviewRequest(draft_id="legal_notice", fields=fields)
        )
    )
    assert result.generated_by_llm
    assert "Original account." in result.sections["Facts of the Case"]
    assert engine._generate_once.await_count == 2


def test_length_does_not_come_from_unprovided_harm(monkeypatch):
    engine = LegalDraftEngine()
    monkeypatch.setattr(settings, "draft_legal_context_enabled", False)
    template = get_template("legal_notice")
    fields = {key: "Sample value" for key in template.required_field_keys()}
    fields["facts"] = "The item was not delivered."
    engine._generate_once = AsyncMock(
        return_value=(
            {
                "Facts of the Case": fields["facts"],
                "Consequences": "The applicant suffered severe mental distress.",
            },
            True,
            None,
        )
    )
    result = asyncio.run(
        engine._render_sections(
            template, DraftPreviewRequest(draft_id="legal_notice", fields=fields)
        )
    )
    assert "Consequences" not in result.sections
    assert "mental distress" not in "\n".join(result.sections.values())


def test_advocate_intake_loss_consequences_preserves_supported_impact_section() -> None:
    assert _mentions_impact({"loss_consequences": "The unpaid receivable blocked working capital."})


def test_missing_contract_anchors_restore_the_complete_supplied_source_sentence() -> None:
    template = get_template("service_agreement")
    assert template is not None
    fields = {
        "terms": "Project fee Rs. 1800000 plus taxes.",
        "fees_payment_schedule": "20 percent on signing, 30 percent after acceptance; GST extra.",
    }
    repaired, anchors = restore_source_anchor_sentences(
        template,
        fields,
        {"Terms and Conditions": "The parties shall make milestone payments."},
    )

    text = repaired["Terms and Conditions"]
    assert "Project fee Rs. 1800000 plus taxes." in text
    assert "20 percent on signing, 30 percent after acceptance; GST extra." in text
    assert {"1800000", "20", "30", "GST"} <= set(anchors)


def test_anchor_lock_does_not_duplicate_already_covered_source_sentence() -> None:
    template = get_template("rent_agreement")
    assert template is not None
    source = "Electricity meter 88210 is installed at the premises."
    repaired, anchors = restore_source_anchor_sentences(
        template,
        {"premises_description": source},
        {"Terms and Conditions": source},
    )
    assert repaired["Terms and Conditions"] == source
    assert anchors == ()


def test_native_anchor_lock_does_not_append_long_english_narrative() -> None:
    template = get_template("rent_agreement")
    assert template is not None
    repaired, anchors = restore_source_anchor_sentences(
        template,
        {"premises_description": "Two-bedroom flat with electricity meter 88210 and access cards."},
        {"Terms and Conditions": "किराये की संपत्ति का विवरण अभिलेख के अनुसार है।"},
        "hindi",
    )
    text = repaired["Terms and Conditions"]
    assert "Two-bedroom flat" not in text
    assert "88210" in text
    assert anchors == ("88210",)


def test_fallback_keeps_complete_facts_and_requested_relief() -> None:
    template = get_template("legal_notice")
    assert template is not None
    facts = "The landlord returned INR 10000 and the painting deduction is disputed."
    relief = "Request the remaining deposit without asking anyone to vacate."
    repaired, _ = restore_source_anchor_sentences(
        template,
        {"facts": facts, "expected_relief": relief},
        {"Facts": "10000", "Demand": ""},
        "hindi",
        preserve_fallback_narrative=True,
    )
    assert facts in repaired["Facts"]
    assert relief in repaired["Demand"]
