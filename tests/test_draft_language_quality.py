import pytest

from app.drafting.language_quality import audit_language_quality, narrative_matches_language
from app.drafting.matrix_qa import _NATIVE_QA_TEXT, ACCEPTED_DRAFT_LANGUAGES


def _codes(text: str, language: str) -> set[str]:
    return {finding.code for finding in audit_language_quality(text, language)}


def test_clean_hindi_allows_statute_names_citations_and_acronyms() -> None:
    text = (
        "यह आवेदन विधि के अनुसार प्रस्तुत किया जाता है। "
        "Negotiable Instruments Act, 1881 की Section 138, Code of Civil Procedure, 1908 तथा RBI के निर्देश लागू हैं। "
        "आवेदक उचित राहत प्रदान करने का अनुरोध करता है।"
    )
    assert not audit_language_quality(text, "hindi")


def test_hindi_english_sentence_is_reported() -> None:
    text = "यह आवेदन प्रस्तुत है। The applicant respectfully requests appropriate relief under the law. धन्यवाद।"
    assert "english_prose_leak" in _codes(text, "hindi")


def test_hindi_allows_domestic_violence_act_name_split_by_pdf_extractor() -> None:
    text = (
        "\u092f\u0939 \u0906\u0935\u0947\u0926\u0928 \u0935\u093f\u0927\u093f \u0915\u0947 \u0905\u0928\u0941\u0938\u093e\u0930 \u0939\u0948\u0964 "
        "Protection of Women from Domestic Violence\nAct, 2005 "
        "\u0915\u0947 \u0905\u0927\u0940\u0928 \u0930\u093e\u0939\u0924 \u092e\u093e\u0902\u0917\u0940 \u0917\u0908 \u0939\u0948\u0964"
    )
    assert not audit_language_quality(text, "hindi")


def test_official_intermediary_rules_name_survives_pdf_line_wrapping() -> None:
    text = (
        "આ અરજી કાયદા અનુસાર રજૂ કરવામાં આવે છે. "
        "Information Technology\n(Intermediary Guidelines and Digital Media Ethics Code)\n"
        "Rules, 2021 ની જોગવાઈઓ લાગુ પડે છે."
    )
    assert not audit_language_quality(text, "gujarati")


@pytest.mark.parametrize("language", ["santali", "manipuri", "assamese", "urdu"])
def test_native_title_over_english_body_is_not_a_pass(language: str) -> None:
    text = f"{_NATIVE_QA_TEXT[language]}\nThe applicant respectfully submits this legal document before the authority."
    codes = _codes(text, language)
    assert "english_prose_leak" in codes
    assert "target_script_ratio_low" in codes


def test_english_and_hinglish_are_not_subject_to_non_latin_gate() -> None:
    assert not audit_language_quality("The applicant requests relief.", "english")
    assert not audit_language_quality("Applicant relief maang raha hai.", "hinglish")


def test_long_pure_english_draft_is_rejected_as_hinglish() -> None:
    text = (
        "The tenant shall pay the monthly rent and comply with every term of this agreement. " * 15
    )
    assert "hinglish_register_missing" in _codes(text, "hinglish")


def test_sustained_roman_hindi_register_passes_hinglish_gate() -> None:
    text = (
        "Kirayedar har mahine kiraya bhugtan karega aur makan ka istemal sirf residence ke liye "
        "hoga. Agar koi vivad hota hai to parties pehle baat karke samjhauta karne ki koshish "
        "karenge. Notice email aur registered post se dena hoga. " * 6
    )
    assert not audit_language_quality(text, "hinglish")


def test_invalid_hindi_point_currency_wording_is_reported() -> None:
    text = "किराया Rs. 45,000/- (पॉइंट पैंतालीस हजार रुपये मात्र) प्रति माह देय है।"
    assert "invalid_hindi_currency_words" in _codes(text, "hindi")


def test_english_narrative_is_not_compatible_with_native_fallback() -> None:
    assert not narrative_matches_language(
        "The tenant shall use the property only for residential purposes.", "hindi"
    )
    assert narrative_matches_language("किरायेदार परिसर का आवासीय उपयोग करेगा।", "hindi")


def test_every_non_latin_matrix_language_has_native_qa_text() -> None:
    expected = set(ACCEPTED_DRAFT_LANGUAGES) - {"english", "hinglish"}
    assert set(_NATIVE_QA_TEXT) == expected
    for language in expected:
        assert not _codes(_NATIVE_QA_TEXT[language] * 4, language)
