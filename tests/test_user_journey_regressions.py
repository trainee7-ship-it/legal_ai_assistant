"""Failures observed in live Q&A, drafting, and uploaded-document journeys."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.drafting.document_facts import prepare_document_facts
from app.drafting.edit_commands import EditCommandInterpreter
from app.drafting.templates import get_template
from app.intent.classifier import ConversationIntentClassifier
from app.intent.followup_context import find_context_anchor, is_context_dependent


@pytest.mark.parametrize(
    "question",
    [
        "Ab isi ko simple Hinglish mein samjhao.",
        "Isko Hindi me samjha do",
        "Explain this in simple English",
    ],
)
def test_reexplanation_modifies_previous_answer(question):
    memory = {
        "messages": [
            {"role": "user", "content": "What is BNS 303?"},
            {"role": "assistant", "content": "Theft is covered by BNS 303."},
            {"role": "user", "content": question},
        ]
    }
    result = ConversationIntentClassifier().classify(question, memory, "hinglish")
    assert result.intent == "Response Modification"
    assert result.modification_type == "simplify"
    assert not result.ambiguous


@pytest.mark.parametrize(
    "question", ["Which court can grant it?", "Who can deny it?", "Can the court allow it?"]
)
def test_court_followup_preserves_latest_act_after_switch(question):
    assert is_context_dependent(question)
    messages = [
        {"role": "user", "content": "Explain BNS Section 303"},
        {"role": "assistant", "content": "Theft."},
        {"role": "user", "content": "Now explain anticipatory bail under BNSS Section 482."},
        {"role": "assistant", "content": "Apply to the High Court or Court of Session."},
        {"role": "user", "content": question},
    ]
    anchor = find_context_anchor(messages, question)
    assert (anchor.act, anchor.section) == ("BNSS", "482")


@pytest.mark.parametrize("status", ["", "not yet confirmed", "not paid", "pending"])
@pytest.mark.parametrize(
    "claim",
    [
        "The tenant has paid a security deposit of Rs. 45000 to the landlord.",
        "The security deposit of INR 45000 has been paid.",
        "The landlord has received the security deposit of INR 45000.",
        "The tenant has paid Rs. 45000 as security deposit.",
    ],
)
def test_deposit_amount_is_not_evidence_of_payment(status, claim):
    template = get_template("rent_agreement")
    result = prepare_document_facts(
        template,
        {"Terms and Conditions": claim},
        {"security_deposit_amount": "45000", "payment_status": status},
        "english",
    )
    text = result["Terms and Conditions"]
    assert "has paid" not in text
    assert "has been paid" not in text
    assert "has received" not in text
    assert "45000" in text


def test_explicit_payment_fact_is_preserved():
    claim = "The tenant has paid a security deposit of INR 45000."
    result = prepare_document_facts(
        get_template("rent_agreement"),
        {"Terms": claim},
        {"payment_status": "The tenant has paid the deposit."},
        "english",
    )
    assert result["Terms"] == claim


def test_semicolon_rent_details_keep_property_and_user_terms():
    from app.drafting.field_extraction import DraftFieldExtractor

    result = DraftFieldExtractor()._extract_by_label_prefix(
        "Landlord: Asha Test; tenant: Ravi Sample; property address: Flat 7, Demo House, Pune; "
        "monthly rent: INR 15000; security deposit: INR 45000; notice period: 30 days; "
        "rent payment due: 5th of each month; purpose: residential; electricity paid by tenant.",
        get_template("rent_agreement"),
        "english",
    )
    assert result["rented_premises_address"] == "Flat 7, Demo House, Pune"
    assert "notice period: 30 days" in result["terms"]
    assert "electricity paid by tenant" in result["terms"]


@pytest.mark.parametrize("rent", ["12000", "15000", "18000", "20000", "25000"])
@pytest.mark.parametrize("days", ["15", "45", "60", "75", "90"])
@pytest.mark.parametrize("verb", ["Change", "Update", "Replace", "change"])
@pytest.mark.parametrize("currency", ["INR ", "Rs ", "Rs. ", "₹", ""])
def test_compound_edit_matrix(rent, days, verb, currency):
    fields = {
        "monthly_rent_amount": "10000",
        "security_deposit_amount": "45000",
        "terms": "The deposit is refunded within 30 days. Give 30 days written notice.",
    }
    updates = EditCommandInterpreter().explicit_updates(
        f"{verb} monthly rent to {currency}{rent} and change the notice period from 30 days to {days} days. Keep the security deposit INR 45000.",
        get_template("rent_agreement"),
        fields,
    )
    assert updates["monthly_rent_amount"] == f"{currency}{rent}"
    assert f"{days} days written notice" in updates["terms"]
    assert "refunded within 30 days" in updates["terms"]
    assert "security_deposit_amount" not in updates


def test_combined_edit_preserves_deposit_and_unrelated_periods():
    fields = {
        "monthly_rent_amount": "15000",
        "security_deposit_amount": "45000",
        "terms": "Deposit refund within 30 days. Either party must give 30 days written notice. Tenant pays electricity.",
    }
    updates = EditCommandInterpreter().explicit_updates(
        "Change monthly rent to INR 18000 and change the notice period from 30 days to 60 days. Keep the security deposit INR 45000.",
        get_template("rent_agreement"),
        fields,
    )
    assert updates["monthly_rent_amount"] == "INR 18000"
    assert "60 days written notice" in updates["terms"]
    assert "refund within 30 days" in updates["terms"]
    assert "Tenant pays electricity" in updates["terms"]
    assert "security_deposit_amount" not in updates


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "rent"),
    [
        (
            "Change monthly rent to INR 18000 and change the notice period from 30 days to 60 days. "
            "Keep the security deposit INR 45000.",
            "INR 18000",
        ),
        (
            "Change the monthly rent from Rs 15,000 to Rs 18,000 and change the notice period "
            "from 30 days to 60 days. Keep the security deposit at Rs 45,000.",
            "Rs 18,000",
        ),
        (
            "Change the rent from ₹15,000 to ₹18,000 and the notice period from 30 to 60 days. "
            "Keep the deposit at ₹45,000.",
            "₹18,000",
        ),
        (
            "Rent ₹15,000 se ₹18,000 karo aur notice period 30 se 60 days karo. "
            "Deposit ₹45,000 same rakho.",
            "₹18,000",
        ),
        (
            "Rent 15,000 se badha kar 18,000 kar do aur notice period 30 din se 60 din kar do. "
            "Security deposit 45,000 hi rahega.",
            "18,000",
        ),
    ],
)
async def test_preview_applies_combined_edit_in_one_regeneration(monkeypatch, message, rent):
    from app.drafting.conversation import DraftConversationEngine

    engine = DraftConversationEngine()
    result = SimpleNamespace(full_text="Updated rent 18000, notice 60 days")
    regenerate = AsyncMock(return_value=result)
    monkeypatch.setattr(engine, "_regenerate_or_conflict_reply", regenerate)
    from app.schemas.drafting import DraftTurnInfo

    monkeypatch.setattr(engine, "_preview_info", lambda *args: DraftTurnInfo(stage="preview"))
    memory = {
        "draft_id": "draft-qa",
        "draft_template_id": "rent_agreement",
        "draft_stage": "preview",
        "draft_fields": {
            "monthly_rent_amount": "15000",
            "security_deposit_amount": "45000",
            "terms": "Either party may terminate with 30 days written notice.",
        },
    }
    await engine._continue_preview(
        "session",
        message,
        "english",
        memory,
    )
    assert regenerate.await_count == 1
    updates = regenerate.call_args.args[1]
    assert updates["monthly_rent_amount"] == rent
    assert "60 days" in updates["terms"]
    assert "security_deposit_amount" not in updates
