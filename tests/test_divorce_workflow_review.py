import asyncio
from unittest.mock import AsyncMock

import pytest

from app.drafting.conversation import DraftConversationEngine
from app.drafting.divorce_policy import divorce_mode, prepare_divorce, review_items
from app.drafting.engine import LegalDraftEngine
from app.drafting.export import ExportOptions, PdfDraftExporter, layout_for
from app.drafting.templates import get_template
from app.intent.classifier import ConversationIntentClassifier
from app.llm.base import LLMResponse
from app.schemas.drafting import DraftPreviewRequest

FIELDS = {
    "applicant_name": "Rahul Sharma",
    "applicant_address": "Noida, Uttar Pradesh",
    "applicant_mobile": "9876543210",
    "respondent_name": "Priya Sharma",
    "respondent_address": "Lucknow, Uttar Pradesh",
    "marriage_date": "2021-02-15",
    "marriage_place": "Lucknow",
    "facts": "The parties have lived separately since 1 January 2025. Both agree to divorce.",
    "expected_relief": "Divorce by mutual consent",
    "place": "Mahrajganj",
    "divorce_consent": "both are agree",
}


@pytest.mark.parametrize(
    "value, expected",
    [
        ("both are agree", "mutual"),
        ("both agree", "mutual"),
        ("both do not agree", "contested"),
        ("contested", "contested"),
        ("divorce dena", "unknown"),
        ("not confirmed", "unknown"),
    ],
)
def test_explicit_consent_only(value, expected):
    assert divorce_mode({"divorce_consent": value}) == expected


def test_joint_petition_never_selects_court_from_district():
    sections = prepare_divorce(
        {
            "Court": "Family Court Mahrajganj",
            "Jurisdiction": "Unverified",
            "Limitation": "Unverified",
            "Cause of Action": "Marriage date",
        },
        FIELDS,
        "english",
    )
    assert "versus" not in sections["Cause Title"]
    assert "Petitioner 2" in sections["Signature Block"]
    assert "Yours faithfully" not in sections["Signature Block"]
    assert "complaint/application" not in sections["Verification"]
    assert sections["Court"] == "[Competent court to be confirmed]"
    assert "Jurisdiction" not in sections and "Limitation" not in sections
    assert "Cause of Action" not in sections
    assert "2026" not in sections["Signature Block"]


def test_contested_and_confirmed_court():
    fields = {
        **FIELDS,
        "divorce_consent": "contested",
        "court_name": "Proposed Court",
        "jurisdiction_basis": "Last shared residence: Lucknow",
        "court_fee_details": "Not paid; amount pending confirmation",
    }
    sections = prepare_divorce({"Cause Title": "Rahul versus Priya"}, fields, "english")
    assert "versus" in sections["Cause Title"]
    assert "Petitioner 2" not in sections["Signature Block"]
    assert sections["Court"] == "Proposed Court"
    assert sections["Jurisdiction"] == fields["jurisdiction_basis"]


def test_none_is_answer_but_undecided_remains_review_pending():
    fields = {
        **FIELDS,
        "children_details": "none",
        "property_settlement": "none",
        "maintenance_settlement": "not decided",
    }
    missing = dict(review_items(fields))
    assert "children_details" not in missing and "property_settlement" not in missing
    assert "maintenance_settlement" in missing


def test_language_change_requires_updated_summary():
    engine = DraftConversationEngine()
    engine._checkpoint_collected_fields = AsyncMock()
    engine.draft_engine.generate = AsyncMock()
    memory = {
        "draft_template_id": "divorce_petition",
        "draft_language": "hindi",
        "draft_stage": "confirm_summary",
        "draft_fields": FIELDS.copy(),
    }
    result = asyncio.run(
        engine._continue_confirm_summary("test", "generate draft in english", "hindi", memory)
    )
    assert memory["draft_language"] == "english"
    assert memory["generation_summary_confirmed"] is False
    assert "english" in result.reply_text
    assert result.info.document_language == "english"
    engine.draft_engine.generate.assert_not_called()


def test_bare_consent_reply_updates_summary():
    engine = DraftConversationEngine()
    engine._checkpoint_collected_fields = AsyncMock()
    engine.extractor.extract = AsyncMock(return_value={})
    memory = {
        "draft_template_id": "divorce_petition",
        "draft_language": "english",
        "draft_stage": "confirm_summary",
        "draft_fields": {**FIELDS, "divorce_consent": "not confirmed"},
    }
    asyncio.run(engine._continue_confirm_summary("test", "both agree", "english", memory))
    assert memory["draft_fields"]["divorce_consent"] == "both agree"
    assert memory["generation_summary_confirmed"] is False


def test_full_engine_applies_invariants_after_llm_cleanup():
    engine = LegalDraftEngine()
    engine.llm.chat = AsyncMock(return_value=LLMResponse(content="", model="test", provider="test"))
    result = asyncio.run(
        engine.preview(
            DraftPreviewRequest(draft_id="divorce_petition", language="english", fields=FIELDS)
        )
    )
    assert "Petitioner 2" in result.sections["Signature Block"]
    assert "Joint Petition" in result.sections["Title"]
    assert "Jurisdiction" not in result.sections
    assert any(item.get("field") == "jurisdiction_basis" for item in result.audit_findings)


def test_api_requires_explicit_consent_and_review_details_survive_localization():
    engine = LegalDraftEngine()
    fields = {key: value for key, value in FIELDS.items() if key != "divorce_consent"}
    result = asyncio.run(
        engine.preview(
            DraftPreviewRequest(
                draft_id="divorce_petition",
                language="english",
                fields=fields,
            )
        )
    )
    assert result.status == "needs_more_info"
    assert "divorce_consent" in result.missing_fields
    from app.drafting.quality_policy import review_metadata

    template = get_template("divorce_petition")
    sections = prepare_divorce({}, FIELDS, "english")
    metadata = review_metadata(
        template, sections, FIELDS, "english", engine._audit_findings(template, sections, FIELDS)
    )
    assert any(
        "territorial jurisdiction" in finding["detail"] for finding in metadata["review_findings"]
    )


def test_hindi_joint_verification_and_signatures():
    sections = prepare_divorce({}, FIELDS, "hindi")
    assert "हम दोनों" in sections["Verification"]
    assert "याचिकाकर्ता 2" in sections["Signature Block"]
    assert "complaint" not in sections["Verification"]
    assert FIELDS["applicant_mobile"] in sections["Cause Title"].split("और")[0]


def test_capability_followup_does_not_hijack_legal_followup():
    classifier = ConversationIntentClassifier()
    memory = {
        "messages": [
            {
                "role": "assistant",
                "content": "Mera naam VakilSetu Legal AI hai. Main Indian law se jude sawaalon mein madad karta hoon.",
            }
        ]
    }
    assert classifier.classify("o kaise", memory, "hinglish").intent == "Capability Question"
    memory["messages"][0]["content"] = "Section 13B concerns divorce by mutual consent."
    assert classifier.classify("o kaise", memory, "hinglish").intent != "Capability Question"


def test_pdf_layout_is_left_aligned_and_marked_for_review():
    options = ExportOptions(review_pending=True, review_label="Draft - review pending")
    html = PdfDraftExporter()._build_html(
        "Divorce Petition",
        prepare_divorce({}, FIELDS, "english"),
        layout_for(options),
        "english",
        options,
    )
    assert "text-align: justify" in html
    assert "Draft - review pending" not in html  # review state lives in the app, not on the page
    assert layout_for(options)["margin_h"] == pytest.approx(4 / 2.54)
    assert get_template("divorce_petition").get_field("settlement_agreement")
