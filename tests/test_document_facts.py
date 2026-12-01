from app.drafting.document_facts import prepare_document_facts
from app.drafting.templates import get_template


def test_will_keeps_execution_as_a_future_event() -> None:
    template = get_template("last_will_and_testament")
    assert template is not None

    result = prepare_document_facts(
        template,
        {
            "Recitals": "This Will is executed by the Testator.",
            "Witness Attestation": "The witnesses have signed this Will.",
        },
        {
            "execution_date": "not decided",
            "witness1_name": "Asha Shah",
            "witness2_name": "Ravi Shah",
        },
        "english",
    )

    assert result["Date"] == "________"
    assert "executed" not in result["Recitals"].casefold()
    assert "are to sign below at execution" in result["Witness Attestation"]
    assert "have signed" not in result["Witness Attestation"]


def test_pleading_does_not_claim_unconfirmed_court_facts() -> None:
    template = get_template("civil_plaint")
    assert template is not None

    result = prepare_document_facts(
        template,
        {
            "Jurisdiction": "The court has jurisdiction.",
            "Valuation and Court Fee": "Court fee paid.",
            "Limitation": "Within limitation.",
            "Signature Block": "Yours faithfully,\n\nDate: not decided",
        },
        {"execution_date": "not decided"},
        "english",
    )

    assert "Jurisdiction" not in result
    assert "Valuation and Court Fee" not in result
    assert "Limitation" not in result
    assert "Yours faithfully" not in result["Signature Block"]
    assert "Date: ________" in result["Signature Block"]
    assert result["Verification"] == (
        "I verify that the factual statements in this plaint are true to my knowledge and belief."
    )
