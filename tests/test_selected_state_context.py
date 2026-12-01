import pytest

from app.rag.kb_jurisdiction import STATE_UT_CODES
from app.rag.matter_context import resolve_matter_context


@pytest.mark.parametrize("code", sorted(STATE_UT_CODES))
def test_selected_state_resolves_state_sensitive_question(code):
    matter = resolve_matter_context(
        "What is the stamp duty?", {}, None, "Property Law", selected_state_code=code
    )
    assert matter.state_codes == [code]
    assert not matter.needs_clarification
    assert matter.context_source == "explicit_message"


def test_question_location_wins_over_selector_and_profile():
    matter = resolve_matter_context(
        "What is the stamp duty in Maharashtra?",
        {},
        "TN",
        "Property Law",
        selected_state_code="UP",
    )
    assert matter.state_codes == ["MH"]


def test_invalid_selector_does_not_suppress_clarification():
    matter = resolve_matter_context(
        "What is the stamp duty?",
        {},
        None,
        "Property Law",
        selected_state_code="invalid",
    )
    assert matter.state_codes == []
    assert matter.needs_clarification
