from app.drafting.semantic_loss import preserve_cleaned_agreement_content


def test_large_layout_loss_restores_unique_substantive_clause() -> None:
    unique = (
        "The provider shall maintain encrypted backups, test restoration quarterly, notify the client "
        "of a confirmed data incident without undue delay, and preserve the incident record."
    )
    repeated = (
        "The client shall pay each accepted milestone invoice within thirty days of its receipt."
    )
    before = {
        "Terms and Conditions": repeated + "\n\n" + unique,
        "Recitals": "The parties wish to record the agreed implementation and support arrangement.",
    }
    after = {"Terms and Conditions": repeated}

    result = preserve_cleaned_agreement_content(before, after, loss_threshold=0.01)

    assert unique in result.sections["Terms and Conditions"]
    assert result.sections["Terms and Conditions"].count(repeated) == 1
    assert result.restored_paragraphs == 1


def test_small_loss_does_not_fight_normal_layout_compaction() -> None:
    before = {"Terms and Conditions": "word " * 100}
    after = {"Terms and Conditions": "word " * 90}
    result = preserve_cleaned_agreement_content(before, after)
    assert result.restored_paragraphs == 0
    assert result.sections == after


def test_guard_never_restores_execution_or_party_boilerplate() -> None:
    before = {
        "Parties": "The first party and second party are described here with their respective addresses.",
        "Signatures": "Party A signature __________ Party B signature __________",
        "Terms and Conditions": "The fee is payable.",
    }
    result = preserve_cleaned_agreement_content(
        before, {"Terms and Conditions": "The fee is payable."}, loss_threshold=0
    )
    assert "Parties" not in result.sections
    assert "Signatures" not in result.sections
