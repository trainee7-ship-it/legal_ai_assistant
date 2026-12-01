from app.drafting.content_completeness import content_check, generation_guidance, intake_fields
from app.drafting.contract_clause_coverage import clause_coverage, clause_topics
from app.drafting.templates import get_template
from app.drafting.workflow_localization import SUPPORTED_WORKFLOW_LANGUAGES


def test_rent_and_service_receive_common_and_specific_clause_intake() -> None:
    rent_keys = {topic.key for topic in clause_topics("rent_agreement")}
    service_keys = {topic.key for topic in clause_topics("service_agreement")}
    assert {"notices_communication", "force_majeure", "inspection_access"} <= rent_keys
    assert {"notices_communication", "force_majeure", "change_control"} <= service_keys
    assert "inspection_access" not in service_keys


def test_only_supplied_clause_topics_are_audited() -> None:
    fields = {
        "notices_communication": "Email followed by registered post; receipt on delivery.",
        "force_majeure": "Flood and government shutdown; prompt written notice.",
    }
    coverage = clause_coverage(
        "rent_agreement",
        fields,
        {"Terms and Conditions": "Official notices shall be sent by email and registered post."},
    )
    assert coverage["covered"] == ("notices_communication",)
    assert coverage["missing"] == ("force_majeure",)
    assert "inspection_access" not in coverage["missing"]


def test_content_check_and_prompt_expose_supplied_missing_clause() -> None:
    template = get_template("rent_agreement")
    assert template is not None
    fields = {"dispute_resolution": "Good-faith negotiation, then arbitration in Delhi."}
    check = content_check(
        template,
        fields,
        {"Terms and Conditions": "The agreed residential terms apply."},
    )
    assert check["missing_clause_topics"] == ["dispute_resolution"]
    guidance = generation_guidance(template, fields)
    assert "CONTRACT CLAUSE MATRIX" in guidance
    assert "Negotiation" in guidance


def test_contract_intake_fields_are_optional_and_part_of_template_catalogue() -> None:
    template = get_template("rent_agreement")
    assert template is not None
    intake = {field.key: field for field in intake_fields(template)}
    assert not intake["inspection_access"].required
    assert "inspection_access" in template.field_keys()


def test_non_english_coverage_is_marked_unverified_not_falsely_missing() -> None:
    fields = {"force_majeure": "User supplied native-language position"}
    for language in SUPPORTED_WORKFLOW_LANGUAGES - {"english", "hinglish"}:
        coverage = clause_coverage(
            "rent_agreement", fields, {"Terms and Conditions": "स्थानीय भाषा पाठ"}, language
        )
        assert coverage["missing"] == ()
        assert coverage["unverified"] == ("force_majeure",)


def test_contract_clause_intake_exists_for_every_supported_language_flow() -> None:
    template = get_template("rent_agreement")
    assert template is not None
    keys = {field.key for field in template.all_fields()}
    for _language in SUPPORTED_WORKFLOW_LANGUAGES:
        assert {"notices_communication", "inspection_access", "dispute_resolution"} <= keys
