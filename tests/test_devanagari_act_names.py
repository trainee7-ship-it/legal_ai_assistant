"""AUD-008: Devanagari Act names were not recognised as an Act.

`बीएनएस की धारा 303 क्या है?` ("What is BNS section 303?") was classified as a
section lookup, but no Act was extracted, so retrieval stayed Act-agnostic and
the chat asked the user to choose between seven Acts that all have a Section 303
(BNS, BNSS, the Companies Act, three Maharashtra Acts ...) -- even though the user
had named the Act. The English `BNS 303` resolved correctly.
"""

import pytest

from app.intent.detector import parse_section_lookup, parse_section_lookup_act


@pytest.mark.parametrize(
    ("query", "section", "act"),
    [
        ("बीएनएस की धारा 303 क्या है?", "303", "BNS"),
        ("बीएनएसएस की धारा 482 अग्रिम जमानत के बारे में बताइए", "482", "BNSS"),
        ("बीएसए धारा 63 क्या है", "63", "BSA"),
        ("भारतीय न्याय संहिता की धारा 318 क्या है?", "318", "BNS"),
        ("भारतीय नागरिक सुरक्षा संहिता की धारा 35 क्या है?", "35", "BNSS"),
        ("भारतीय साक्ष्य अधिनियम की धारा 63 क्या है?", "63", "BSA"),
        # The old code is crosswalked to its BNS number, exactly like `IPC 420`.
        ("आईपीसी की धारा 420 क्या है?", "318", "BNS"),
        ("भारतीय दंड संहिता की धारा 420 क्या है?", "318", "BNS"),
    ],
)
def test_native_script_act_names_resolve_like_their_latin_forms(
    query: str, section: str, act: str
) -> None:
    assert parse_section_lookup(query) == section
    assert parse_section_lookup_act(query) == act


def test_latin_forms_are_unchanged() -> None:
    assert parse_section_lookup_act("BNS 318 kya hai") == "BNS"
    assert parse_section_lookup_act("Section 303") is None  # still no guessed Act


def test_a_hindi_question_without_an_act_name_stays_actless() -> None:
    assert parse_section_lookup("धारा 303 क्या है?") == "303"
    assert parse_section_lookup_act("धारा 303 क्या है?") is None


@pytest.mark.parametrize(
    ("query", "section"),
    [
        ("What is Section 420 of the Indian Penal Code?", "318"),
        ("Section 302 of the Indian Penal Code", "103"),
        ("Explain Indian Penal Code section 420", "318"),
    ],
)
def test_spelled_out_indian_penal_code_is_crosswalked_like_ipc(query: str, section: str) -> None:
    """AUD-009: only the abbreviation was crosswalked, so the full name looked
    up the literal IPC number in the BNS (BNS 420 is an unrelated appeal rule)."""
    assert parse_section_lookup(query) == section
    assert parse_section_lookup_act(query) == "BNS"


@pytest.mark.parametrize(
    "query",
    [
        "sec 14 of indian constitution",
        "Section 21 of the Constitution of India",
        "what is section 32 of Indian Constitution",
    ],
)
def test_the_constitution_is_a_named_act(query: str) -> None:
    """AUD-010: with no Act extracted, `sec 14 of indian constitution` retrieved
    Section 14 of every Act (SEBI, Maharashtra and UP statutes, the DV Act ...)
    and the chat answered "Which State does this matter concern?"."""
    assert parse_section_lookup_act(query) == "CONSTITUTION"


def test_constitution_act_key_is_registered_in_every_retriever_table() -> None:
    from app.rag.retriever import (
        _ACT_ABBREVIATION_TO_CANONICAL_NAME,
        _ACT_ABBREVIATION_TO_METADATA_NAMES,
    )

    assert "The Constitution of India" in _ACT_ABBREVIATION_TO_METADATA_NAMES["CONSTITUTION"]
    assert _ACT_ABBREVIATION_TO_CANONICAL_NAME["CONSTITUTION"] == "The Constitution of India"
