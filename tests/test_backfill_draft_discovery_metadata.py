from scripts.backfill_draft_discovery_metadata import (
    english_aliases,
    infer_domain,
    infer_issues,
    missing_metadata,
)


def test_metadata_inference_is_conservative_and_template_specific():
    assert infer_domain("rent_notice") == "property"
    assert infer_domain("cyber_crime_complaint") == "cyber"
    assert infer_issues("rent_notice") == ["rent_default"]
    assert infer_issues("nda_agreement") == ["confidentiality"]


def test_existing_values_are_never_overwritten():
    raw = {
        "draft_id": "rent_notice",
        "name": "Rent Notice",
        "category": "Notice",
        "trigger_phrases": ["rent notice", "tenant ko notice"],
        "document_family": "notice",
        "domain": "custom-domain",
        "supported_issues": ["custom_issue"],
        "aliases": {"english": ["custom alias"]},
    }
    assert missing_metadata(raw) == {}
    assert english_aliases(raw)[0] == "rent notice"
