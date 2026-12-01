"""Regressions from the 2026-11-28 local pilot QA run."""

import pytest

from app.drafting import faithful_translation
from app.drafting.content_completeness import restore_source_anchor_sentences
from app.drafting.edit_commands import EditCommandInterpreter
from app.drafting.fact_audit import audit_draft
from app.drafting.field_extraction import DraftFieldExtractor
from app.drafting.templates import get_template
from app.drafting.validation import DraftFieldValidator
from app.intent.own_facts import is_own_facts_request

_HISTORY = {
    "messages": [
        {"role": "user", "content": "Security deposit ₹40,000 tha, ₹10,000 return hue."},
        {"role": "assistant", "content": "Theek hai."},
    ]
}


@pytest.mark.parametrize(
    "question",
    [
        (
            "Correction: deposit ₹40,000 nahi, ₹45,000 tha. Baaki facts same hain. Mere hisaab "
            "se ab kitna unpaid hai? Calculation dikhao."
        ),
        "अब हिंदी में बताइए कि कितनी राशि वापस मिली, मेरी कितनी मांग बाकी है और किस कटौती पर विवाद है।",
        "मेरी बाकी मांग कितनी है? जो रकम मैंने सुधारी थी, उसी का इस्तेमाल करें।",
        "Mera naam Aarav hai. Deposit ₹40,000 tha. Ab tak ke facts list karo.",
    ],
)
def test_questions_about_stated_facts_use_the_conversation(question: str) -> None:
    assert is_own_facts_request(question, _HISTORY)


@pytest.mark.parametrize(
    "question",
    [
        "How much compensation can I get under the law?",
        "mera moblie chori ho gya fir kaise kru",
        "What does the Domestic Violence Act say about residence orders?",
        "In facts par landlord ko notice draft karo. Pending demand ₹35,000 hai.",
        "भारतीय न्याय संहिता में चोरी की परिभाषा और उसकी सज़ा में क्या अंतर है?",
    ],
)
def test_legal_questions_keep_their_normal_route(question: str) -> None:
    assert not is_own_facts_request(question, _HISTORY)


def test_amount_question_needs_an_earlier_amount() -> None:
    assert not is_own_facts_request("Meri kitni raashi baaki hai?", {"messages": []})


@pytest.mark.parametrize(
    "instruction",
    [
        (
            "Change the landlord name to Suresh Patil. Keep all amounts and the disputed "
            "deduction unchanged."
        ),
        "landlord ka naam Suresh Patil kar do, baaki sab same rakho",
    ],
)
def test_preservation_clause_does_not_steal_the_edit_target(instruction: str) -> None:
    command = EditCommandInterpreter().interpret(instruction, get_template("rent_notice"))
    assert (command.action, command.target_field, command.new_value) == (
        "replace_field",
        "respondent_name",
        "Suresh Patil",
    )


def test_grouped_amounts_are_not_reported_as_lost_anchors() -> None:
    sections = {"Facts of the Case": "जमा राशि 45,000 थी, 10,000 लौटे, 35,000 बाकी है।"}
    result, restored = restore_source_anchor_sentences(
        get_template("rent_notice"),
        {"facts": "I paid 45,000. 10,000 returned. 35,000 pending."},
        sections,
        "hindi",
    )
    assert result == sections
    assert restored == ()


def test_generation_date_year_is_not_a_figure_to_confirm() -> None:
    audit = audit_draft(
        {"Signature Block": "Place: Pune\nDate: 28 November 2026"},
        {"place": "Pune"},
        category="Notice",
        today_digits="28112026",
    )
    assert not [item for item in audit.as_dicts() if item["category"] == "unsupported_figure"]


def test_explicit_mobile_placeholder_is_accepted_but_bad_numbers_are_not() -> None:
    template = get_template("rent_notice")
    validator = DraftFieldValidator()
    assert not validator.validate(
        template, {"applicant_mobile": "[Mobile number - to be confirmed]"}
    )
    assert validator.validate(template, {"applicant_mobile": "12345"})


def test_hinglish_landlord_name_is_extracted() -> None:
    found = DraftFieldExtractor._extract_hinglish_names(
        "Landlord ka naam Rakesh Sharma hai. Baaki details baad mein.", get_template("rent_notice")
    )
    assert found == {"respondent_name": "Rakesh Sharma"}


def test_assistant_instructions_do_not_reach_the_last_labelled_field() -> None:
    cleaned = DraftFieldExtractor._without_instructions(
        "Expected Relief: Refund of ₹35,000.\nLandlord ka naam Rakesh Sharma hai. Baaki missing "
        "details ke liye placeholder rakho.",
        get_template("rent_notice"),
    )
    assert cleaned == "Expected Relief: Refund of ₹35,000."


_SOURCE = {
    "Recipient": "Suresh Patil\n[Landlord address - to be confirmed]",
    "Facts of the Case": "I paid 45,000. 10,000 was returned. I ask for 35,000.",
}
_FIELDS = {"respondent_name": "Suresh Patil"}


def test_faithful_translation_is_accepted() -> None:
    translated = {
        "Recipient": "Suresh Patil\n[Landlord address - to be confirmed]",
        "Facts of the Case": "मैंने 45,000 दिए। 10,000 लौटाए गए। मेरी मांग 35,000 है।",
    }
    assert faithful_translation.translation_problems(_SOURCE, translated, _FIELDS) == []


@pytest.mark.parametrize(
    "facts",
    [
        "मैंने 45,000 दिए। 10,000 लौटाए गए। मेरी मांग 35,000 है। Transfer of Property Act, 1882।",
        "मैंने 45,000 दिए। 10,000 लौटाए गए।",
        "मैंने 45,000 दिए। 10,000 लौटाए गए। मेरी मांग 35,000 है, 7 दिन में दें।",
    ],
)
def test_translation_that_changes_content_is_refused(facts: str) -> None:
    translated = {**_SOURCE, "Facts of the Case": facts}
    assert faithful_translation.translation_problems(_SOURCE, translated, _FIELDS)
