import asyncio

import pytest

from app.drafting.engine import LegalDraftEngine
from app.drafting.language_support import BODY_ONLY_LANGUAGES, FULLY_SUPPORTED_LANGUAGES
from app.drafting.matrix_qa import (
    ACCEPTED_DRAFT_LANGUAGES,
    EmptyLegalRetriever,
    MatrixCaseResult,
    OfflineDraftLLM,
    run_export_smoke,
    run_matrix_sync,
    synthetic_fields,
    synthetic_value,
    validate_case,
)
from app.drafting.templates import get_template, list_templates
from app.drafting.templates.base import DraftField
from app.schemas.drafting import DraftPreviewRequest


def test_synthetic_value_prefers_address_semantics_over_rent_token() -> None:
    address = DraftField(
        key="rented_premises_address", label="Premises", hindi_label="परिसर", required=True
    )
    rent = DraftField(key="monthly_rent_amount", label="Rent", hindi_label="किराया", required=True)
    response_days = DraftField(
        key="response_days", label="Response days", hindi_label="उत्तर अवधि", required=True
    )

    assert synthetic_value(address) == "12 QA Road, New Delhi - 110001"
    assert synthetic_value(rent) == "25000"
    assert synthetic_value(response_days) == "15"


def test_matrix_language_registry_covers_all_24_accepted_languages() -> None:
    assert len(ACCEPTED_DRAFT_LANGUAGES) == 24
    assert set(ACCEPTED_DRAFT_LANGUAGES) == FULLY_SUPPORTED_LANGUAGES | BODY_ONLY_LANGUAGES


def test_synthetic_field_factory_completes_every_registered_template() -> None:
    for language in ACCEPTED_DRAFT_LANGUAGES:
        for template in list_templates():
            fields = synthetic_fields(template, language)
            assert template.required_field_keys() <= {key for key, value in fields.items() if value}


def test_representative_category_language_matrix_has_no_structural_failures() -> None:
    template_ids = {
        "Notice": "legal_notice",
        "Complaint": "police_complaint",
        "Affidavit": "lost_document_affidavit",
        "Application": "rti_application",
        "Contract": "rent_agreement",
    }
    languages = ("english", "hindi", "tamil", "urdu", "assamese", "santali")
    engine = LegalDraftEngine()
    engine.llm = OfflineDraftLLM()
    engine.retriever = EmptyLegalRetriever()

    for category, template_id in template_ids.items():
        template = get_template(template_id)
        assert template is not None and template.category == category
        for language in languages:
            response = asyncio.run(
                engine.preview(
                    DraftPreviewRequest(
                        draft_id=template_id,
                        language=language,
                        fields=synthetic_fields(template, language),
                    )
                )
            )
            assert response.status == "complete"
            issues = validate_case(template, language, response.sections, response.full_text)
            structural = [issue for issue in issues if not issue.startswith("language_quality:")]
            assert not structural
            if language in {"assamese", "santali"}:
                assert any(issue.startswith("language_quality:") for issue in issues)


def test_full_registered_template_language_matrix_has_no_structural_failures() -> None:
    # Public interface labels for non-English languages are translated by a
    # model once and then cached on disk (`draft_locale_cache`). This offline
    # matrix has no model, so it can only run where every language is already
    # cached; elsewhere every template in an uncached language is rejected as
    # "localization incomplete", which says nothing about draft structure.
    from app.core.config import settings

    cache_dir = settings.operations_output_dir / "draft_locale_cache"
    cached = {path.stem for path in cache_dir.glob("*.json")} if cache_dir.exists() else set()
    uncached = sorted(set(ACCEPTED_DRAFT_LANGUAGES) - cached - {"english", "hinglish"})
    if uncached:
        pytest.skip(
            f"draft_locale_cache is not warmed for {len(uncached)} languages: {uncached[:5]}..."
        )
    results = run_matrix_sync(LegalDraftEngine())
    expected = len(list_templates()) * len(ACCEPTED_DRAFT_LANGUAGES)

    assert len(results) == expected
    structural_failures = [
        result.as_dict()
        for result in results
        if any(not issue.startswith("language_quality:") for issue in result.issues)
    ]
    assert not structural_failures, structural_failures[:20]
    hindi_failures = [
        result.as_dict()
        for result in results
        if result.language == "hindi" and result.status != "PASS"
    ]
    assert not hindi_failures, hindi_failures
    phase3_languages = {"tamil", "telugu", "bengali", "marathi"}
    phase3_failures = [
        result.as_dict()
        for result in results
        if result.language in phase3_languages and result.status != "PASS"
    ]
    assert not phase3_failures, phase3_failures
    assert not any(
        "resident of" in result.full_text.lower()
        for result in results
        if result.language in phase3_languages
    )
    # Phase 1 is an honest audit: known body-only output must fail instead of
    # being counted as a successful localized draft.
    assert any(
        result.language == "santali"
        and any(issue.startswith("language_quality:") for issue in result.issues)
        for result in results
    )


def test_export_smoke_checks_all_four_formats_without_pdf_font_skips(tmp_path) -> None:
    template = get_template("legal_notice")
    assert template is not None
    engine = LegalDraftEngine()
    engine.llm = OfflineDraftLLM()
    engine.retriever = EmptyLegalRetriever()
    cases = []
    for language in ("hindi", "santali"):
        response = asyncio.run(
            engine.preview(
                DraftPreviewRequest(
                    draft_id=template.draft_id,
                    language=language,
                    fields=synthetic_fields(template, language),
                )
            )
        )
        cases.append(
            MatrixCaseResult(
                template.draft_id,
                template.category,
                language,
                "full" if language == "hindi" else "body_only",
                "PASS",
                (),
                response.sections,
                response.full_text,
            )
        )

    reports = run_export_smoke(cases, tmp_path, full_visual_matrix=True)

    assert {(report.language, report.format) for report in reports} == {
        (language, fmt)
        for language in ("hindi", "santali")
        for fmt in ("txt", "rtf", "docx", "pdf")
    }
    assert not any(report.status in {"ERROR", "SKIP"} for report in reports)
    for report in reports:
        if report.language == "santali" and report.format in {"txt", "docx", "pdf"}:
            assert report.status == "FAIL"
            assert any(issue.startswith("language_quality:") for issue in report.issues)
