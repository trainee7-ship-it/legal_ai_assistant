"""AUD-014: an elliptical follow-up was answered from an unrelated section.

After "What is Section 303 of the Bharatiya Nyaya Sanhita?" the follow-up
"And what is the punishment if it is a second conviction?" was treated as a
standalone question (it has the content words "second" and "conviction"), so it
was retrieved on its own and answered from BNS s.294 (sale of obscene objects),
which also contains the phrase "second or subsequent conviction".

Ground truth, verified in the indexed official gazette text and in the First
Schedule on India Code: BNS s.303(2) - theft, second or subsequent conviction:
rigorous imprisonment of not less than one year, extendable to five years, and
fine.
"""

import pytest

from app.intent.followup_context import (
    deterministic_rewrite,
    find_context_anchor,
    is_context_dependent,
)


@pytest.mark.parametrize(
    "question",
    [
        "And what is the punishment if it is a second conviction?",
        "what if it is a repeat offence",
        "and if he does it again?",
        "second conviction ki saza?",
        "doosri baar pakde jaane par saza kya hai",
        "What about the second offence?",
        "aur agar dobara kare to?",
        "what if it is below 5000 rupees",
    ],
)
def test_elliptical_qualifier_questions_depend_on_an_earlier_turn(question: str) -> None:
    assert is_context_dependent(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "What is the punishment for theft?",
        "cheque bounce ki saza kya hai",
        "Can a repeat offender get anticipatory bail under BNSS 482?",
        "What is Section 303 of the Bharatiya Nyaya Sanhita?",
        "Explain the punishment for a second conviction under Section 294 BNS",
        "How do I file an RTI application?",
        "my landlord is refusing to return my security deposit",
        "what if my employer fires me without notice",
    ],
)
def test_standalone_questions_are_left_alone(question: str) -> None:
    assert is_context_dependent(question) is False


def test_the_follow_up_is_anchored_to_the_cited_section_not_to_itself() -> None:
    messages = [
        {"role": "user", "content": "What is Section 303 of the Bharatiya Nyaya Sanhita?"},
        {"role": "assistant", "content": "Theft is ..."},
        {"role": "user", "content": "And what is the punishment if it is a second conviction?"},
    ]
    anchor = find_context_anchor(messages, messages[-1]["content"])
    assert anchor is not None and anchor.section == "303" and anchor.act == "BNS"
    rewritten = deterministic_rewrite(anchor, messages[-1]["content"])
    assert "Section 303" in rewritten and "second conviction" in rewritten
