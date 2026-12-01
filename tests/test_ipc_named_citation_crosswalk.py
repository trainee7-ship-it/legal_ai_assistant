"""QA pass 2026-10-05: "What is IPC Section 420?" matched `retriever.py`'s
`_named_section_citation` literally as (number="420", act="IPC") BEFORE the
already-crosswalk-aware `parse_section_lookup`/`parse_section_lookup_act`
(used later in the same function) ever got a chance to run -- that literal
pair then scoped the entire hybrid search to `section_number="420"`
regardless of Act, matching only OTHER unrelated Acts' own coincidentally
same-numbered sections (confirmed live: BNSS, the Companies Act, and the
Maharashtra Municipal Corporations Act each have an unrelated "420."),
while the actually-correct BNS Section 318 ("Cheating") was excluded by
that same filter and never retrieved at all -- confirmed live, the question
came back "No verified document ... in the Knowledge Base" despite
`query_rewriter.IPC_TO_BNS_CROSSWALK` already holding a verified mapping.
"""

from app.rag.retriever import _named_section_citation


def test_ipc_named_citation_uses_the_verified_crosswalk():
    assert _named_section_citation("What is IPC Section 420?") == ("318", "BNS")
    assert _named_section_citation("IPC Section 420") == ("318", "BNS")
    assert _named_section_citation("Section 420 IPC") == ("318", "BNS")
    assert _named_section_citation("Section 420 of IPC") == ("318", "BNS")


def test_ipc_named_citation_with_no_verified_crosswalk_falls_through_unchanged():
    """An IPC section with no verified BNS mapping is an explicit, disclosed
    gap (same policy as `IPC_TO_BNS_CROSSWALK`'s own "extend only with
    equally-verified entries" comment) -- it must return the literal pair
    unchanged, never a guessed one."""
    assert _named_section_citation("What is Section 999 of IPC?") == ("999", "IPC")


def test_non_ipc_named_citation_is_unaffected():
    """Regression guard: a citation that already names a current Act
    directly must be completely unaffected by the IPC-specific branch."""
    assert _named_section_citation("Section 318 of the Bharatiya Nyaya Sanhita") == (
        "318",
        "Bharatiya Nyaya Sanhita",
    )
