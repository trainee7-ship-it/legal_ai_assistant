from app.drafting import public_localization
from app.drafting.high_risk_content import (
    contract_fallback_clauses,
    expanded_contract_clauses,
    expanded_localized_contract_clauses,
    expanded_testamentary_clauses,
    missing_required_clause_labels,
    required_clause_labels,
)


def test_contract_expansion_preserves_user_clause_and_covers_checklist() -> None:
    clauses = expanded_contract_clauses("service_agreement", ["Customer owns its data."])
    text = "\nSignatures\n".join(clauses)

    assert clauses[0] == "Customer owns its data."
    assert len(clauses) >= 10
    assert missing_required_clause_labels("service_agreement", text) == ()


def test_contract_expansion_uses_cached_native_fallback_clauses(monkeypatch) -> None:
    originals = contract_fallback_clauses("rent_agreement")
    translated = {
        ("telugu", "source:" + clause): f"తెలుగు నిబంధన {index}"
        for index, clause in enumerate(originals, start=1)
    }
    monkeypatch.setattr(public_localization, "_CACHE", translated)

    clauses = expanded_localized_contract_clauses(
        "rent_agreement", ["వినియోగదారు అందించిన నిబంధన"], "telugu"
    )

    assert clauses[0] == "వినియోగదారు అందించిన నిబంధన"
    assert clauses[1:] == list(translated.values())
    assert not any(clause.startswith("Each party") for clause in clauses)


def test_testamentary_expansion_covers_power_of_attorney_checklist() -> None:
    clauses = expanded_testamentary_clauses("general_power_of_attorney", ["Manage my account."])
    text = " ".join(clauses) + " Signed and executed before Witness 1 and Witness 2."

    assert clauses[0] == "Manage my account."
    assert missing_required_clause_labels("general_power_of_attorney", text) == ()


def test_validator_reports_missing_groups_for_sparse_high_risk_draft() -> None:
    missing = missing_required_clause_labels("nda_agreement", "Signatures")

    assert set(missing) == set(required_clause_labels("nda_agreement")) - {"signatures"}
