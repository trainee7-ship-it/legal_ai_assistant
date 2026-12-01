from app.drafting.contract_consistency import clean_contract_inconsistencies
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES


def test_start_date_is_not_allowed_to_become_expiry_date() -> None:
    sections = {
        "Term and Termination": (
            "The tenancy commences on 1 December 2026. "
            "Upon the expiration of the eleven-month term on 1 December 2026, "
            "the tenant shall return possession."
        )
    }
    cleaned = clean_contract_inconsistencies(
        sections, {"tenancy_start_date": "1 December 2026"}, "english"
    )
    text = cleaned["Term and Termination"]
    assert "commences on 1 December 2026" in text
    assert "term on 1 December 2026" not in text
    assert "expiration of the eleven-month term" in text


def test_self_help_repossession_without_notice_is_neutralized() -> None:
    sections = {
        "Term and Termination": (
            "For unlawful use, the landlord may repossess the premises without being constrained "
            "by the standard notice period. Other remedies remain available."
        )
    }
    cleaned = clean_contract_inconsistencies(sections, {}, "english")
    text = cleaned["Term and Termination"]
    assert "repossess" not in text.casefold()
    assert "due process" in text.casefold()
    assert "Other remedies remain available" in text


def test_unsupported_ownership_recital_is_blocked_in_every_language() -> None:
    for language in SUPPORTED_WORKFLOW_LANGUAGES:
        cleaned = clean_contract_inconsistencies(
            {"Recitals": "The landlord is the lawful owner and absolute title holder."},
            {"rented_premises_address": "Flat 7B, Sample Residency"},
            language,
        )
        assert cleaned["Recitals"] == "Flat 7B, Sample Residency"


def test_supplied_ownership_basis_allows_the_recital_to_remain() -> None:
    recital = "The landlord states that title deed 42 supports the letting authority."
    cleaned = clean_contract_inconsistencies(
        {"Recitals": recital},
        {
            "rented_premises_address": "Flat 7B, Sample Residency",
            "ownership_basis": "Title deed 42",
        },
        "english",
    )
    assert cleaned["Recitals"] == recital


def test_invalid_hindi_amount_words_are_removed_but_numeric_amount_survives() -> None:
    text = "मासिक किराया Rs. 45,000/- (पॉइंट पैंतालीस हजार रुपये मात्र) देय है।"
    cleaned = clean_contract_inconsistencies({"Terms and Conditions": text}, {}, "hindi")[
        "Terms and Conditions"
    ]
    assert "45,000" in cleaned
    assert "पॉइंट" not in cleaned
