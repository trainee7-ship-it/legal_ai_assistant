from app.drafting.engine import _target_word_count
from app.drafting.substantive_depth import (
    minimum_substantive_words,
    standard_for,
    target_substantive_words,
)


def test_category_page_standards_match_professional_document_ranges() -> None:
    assert (standard_for("Notice").minimum_pages, standard_for("Notice").typical_max_pages) == (
        3,
        5,
    )
    assert (standard_for("Contract").minimum_pages, standard_for("Contract").typical_max_pages) == (
        5,
        8,
    )
    assert (standard_for("Pleading").minimum_pages, standard_for("Pleading").typical_max_pages) == (
        6,
        12,
    )
    assert (
        standard_for("Testamentary").minimum_pages,
        standard_for("Testamentary").typical_max_pages,
    ) == (4, 7)


def test_routine_application_is_not_artificially_padded() -> None:
    standard = standard_for("Application", "employment_leave_application")

    assert (standard.minimum_pages, standard.typical_max_pages) == (1, 2)


def test_word_floor_is_script_aware() -> None:
    assert minimum_substantive_words("Contract", "service_agreement", "english") == 1500
    assert minimum_substantive_words("Contract", "service_agreement", "hindi") == 1100


def test_engine_prompt_target_uses_category_standard() -> None:
    assert _target_word_count({}, "english", "Notice", "legal_notice") == 900
    assert _target_word_count({}, "hindi", "Pleading", "civil_plaint") == 1320
    assert target_substantive_words("Contract", "service_agreement", "english", 1000) == 3000
