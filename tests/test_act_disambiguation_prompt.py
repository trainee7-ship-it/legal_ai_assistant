"""AUD-019: the "which Act do you mean?" prompt listed every same-numbered Act.

A bare "sec 2" answered with 390 alphabetically sorted options (14.8k characters),
many of them garbled metadata names ("Amended by Act", "AND THE CODE", "XVI Act"),
and Hindi / Hinglish users got the English wording because the language test
compared against "hi" while the pipeline's language values are "hindi" and
"hinglish".
"""

from app.services.chat_service import ChatService

service = ChatService.__new__(ChatService)  # the renderer uses no instance state


def test_short_lists_are_shown_in_full_and_unchanged() -> None:
    text = service._render_act_disambiguation_question(["A", "B"], "english")
    assert (
        text == "This section number exists in more than one Act. Which one do you mean?\n- A\n- B"
    )


def test_long_lists_are_capped_and_known_codes_come_first() -> None:
    acts = sorted([f"ZZ OBSCURE ACT {i}" for i in range(380)] + ["AMENDING ACT", "XVI Act"])
    acts += [
        "THE BHARATIYA NYAYA SANHITA",
        "THE BHARATIYA NAGARIK SURAKSHA SANHITA",
        "The Constitution of India",
        "Negotiable Instruments Act",
    ]
    text = service._render_act_disambiguation_question(acts, "english")
    lines = [line for line in text.splitlines() if line.startswith("- ")]
    assert len(lines) <= 10 and len(text) < 1500
    assert "BHARATIYA NYAYA SANHITA" in text and "Constitution of India" in text
    assert "more Acts" in text and "BNS" in text  # tells the user how to disambiguate


def test_hindi_and_hinglish_get_the_hinglish_prompt() -> None:
    for language in ("hi", "hindi", "hinglish"):
        text = service._render_act_disambiguation_question(["A", "B"], language)
        assert text.startswith("Yeh section number ek se zyada Acts"), language
