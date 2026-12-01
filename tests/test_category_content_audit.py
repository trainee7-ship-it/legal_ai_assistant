from app.drafting.category_content_audit import audit_category_content
from app.drafting.engine import LegalDraftEngine


def _codes(category: str, sections: dict[str, str]) -> set[str]:
    return {issue.code for issue in audit_category_content(category, sections)}


def test_notice_rejects_court_prayer_register():
    sections = {
        "Recipient": "Recipient",
        "Subject": "Refund demand",
        "Facts of the Case": "Payment was made but no refund was received.",
        "Prayer": "The sender most respectfully prays that you pass such further order.",
        "Signature Block": "Sender signature",
    }
    assert "wrong_document_register" in _codes("Notice", sections)


def test_contract_requires_signatures_and_rejects_notice_language():
    sections = {
        "Parties": "A and B",
        "Terms and Conditions": "The parties agree.",
        "Term and Termination": "Eleven months.",
        "Recitals": "You are hereby called upon to pay.",
    }
    codes = _codes("Contract", sections)
    assert "mandatory_block_missing" in codes
    assert "wrong_document_register" in codes


def test_affidavit_accepts_its_own_minimum_structure():
    sections = {
        "Deponent Details": "A, adult, residing at X.",
        "Statements": "1. I state that the supplied fact is true.",
        "Verification": "Verified at X.",
        "Signature": "Deponent",
    }
    assert audit_category_content("Affidavit", sections) == []


def test_notice_fallback_prayer_uses_notice_register():
    prayer = LegalDraftEngine()._prayer_block(
        {"rented_premises_address": "12 QA Road"},
        "english",
        non_compliance=None,
        category="Notice",
    )
    assert "called upon to vacate" in prayer
    assert "most respectfully prays" not in prayer
