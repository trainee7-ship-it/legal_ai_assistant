"""AUD-012: an explicit "Act + section" inside a sentence was lost to a topic typo.

`punishment for cheating under bharatiya nyaya sanhita 318` worked only because
the topic word "cheating" has a concept rule; with the single typo "chating" the
explicit "Bharatiya Nyaya Sanhita 318" was ignored and the chat answered "no
verified document" (or general knowledge) for a provision the KB holds. The
citation is now resolved on its own, independently of the topic words.

Ambiguity is never resolved by guessing: a bare number with no Act, a year
("Bharatiya Nyaya Sanhita, 2023"), or an unknown Act yields no citation.
"""

import pytest

from app.rag.retriever import _named_section_citation


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("punishment for chating under bharatiya nyay sanhita 318", ("318", "BNS")),
        ("punishment for cheating under Bharatiya Nyaya Sanhita 318", ("318", "BNS")),
        ("chori ki saza bhartiya nyay sanhita 303 mein", ("303", "BNS")),
        ("anticpatory bail bharatiya nagarik suraksha sanhita 482 explan", ("482", "BNSS")),
        ("bnss 482 anticpatory bail explan", ("482", "BNSS")),
        ("what does bharatiya sakshya adhiniyam 63 say about emails", ("63", "BSA")),
        ("section 318 of bharatiya nyay sanhita chating punishment", ("318", "BNS")),
        ("sec 482 under bharatiya nagarik suraksha sanhita bail", ("482", "BNSS")),
    ],
)
def test_explicit_citation_is_resolved_despite_surrounding_typos(
    query: str, expected: tuple[str, str]
) -> None:
    assert _named_section_citation(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "Bharatiya Nyaya Sanhita 2023 theft punishment",
        "Bharatiya Nyaya Sanhita, 2023 kya hai",
        "punishment for chating",
        "section 318",  # no Act: stays unresolved, never guessed
        "Bharatiya Nyaya Sanhita",
        "318 chating",
        "Indian Galactic Property Act 12",
    ],
)
def test_ambiguous_or_incomplete_references_are_not_invented(query: str) -> None:
    result = _named_section_citation(query)
    assert result is None or result[1] not in {"BNS", "BNSS", "BSA"}, result
