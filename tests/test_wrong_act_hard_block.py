"""Part 46 "Exact Act + Provision Resolution" regressions.

Root cause covered here: an explicitly named Act's exact-citation lookup
(`LegalRetriever.retrieve`'s `named_section` path) could still present a
COMPLETELY UNRELATED, unaudited Act's own same-numbered chunk as an answer
whenever the named Act's own document was unavailable (e.g. `needs_review`)
-- live-reproduced for "Explain Section 20 of BNS" (Bombay Wild Animals and
Wild Birds Protection Act), "Explain section 36 of BNSS" (UP Private
Universities Act) and "BSA Section 2 definitions explain" (Bombay Fodder and
Grain Control Act). `_reject_confirmed_wrong_act` (the pre-existing guard,
still used by the `CONCEPT_SECTION_RULES` topic path) is a DENYLIST -- it
only drops a chunk confirmed to belong to another Act this corpus has
separately, positively audited, so it does not help here: none of the three
wrong Acts above is registered anywhere in `_ACT_ABBREVIATION_TO_METADATA_
NAMES`. `_filter_to_named_act`/`_chunk_matches_named_act` are the new
ALLOWLIST this file exercises: keep a chunk only if it is a known variant of
the NAMED Act or its source identity tokens match, drop everything else,
regardless of similarity score.
"""

import asyncio
from typing import Any

import pytest

from app.rag.retriever import (
    _EXACT_SECTION_SCORE_FLOOR,
    LegalRetriever,
    _chunk_matches_named_act,
    _filter_to_named_act,
)
from app.rag.types import DocumentChunk
from app.rag.vector_store import VectorStore
from app.schemas.common import RetrievedChunk


class _FakeEmbeddings:
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


class _FakeVectorStore(VectorStore):
    """`search()` (the unscoped hybrid leg) always returns whatever the test
    configured, ignoring `filters` entirely -- exactly like the real Mongo
    hybrid search once the `act_name` filter is dropped for the Act-agnostic
    retry. `find_by_section_number` DOES honour the `act_name` filter, so a
    test can simulate "the named Act's own document is unavailable
    (needs_review/missing)" simply by leaving `section_matches` empty.
    """

    def __init__(
        self,
        search_results: list[RetrievedChunk],
        section_matches: list[RetrievedChunk] | None = None,
    ) -> None:
        self._search_results = search_results
        self._section_matches = section_matches or []

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        raise NotImplementedError

    async def search(
        self,
        query_embedding: list[float],
        query: str,
        top_k: int,
        filters: dict[str, Any],
        mode: str = "hybrid",
    ) -> list[RetrievedChunk]:
        return list(self._search_results)

    async def delete_by_source(self, source_document: str) -> int:
        raise NotImplementedError

    async def find_by_section_number(
        self, section_number: str, filters: dict[str, Any]
    ) -> list[RetrievedChunk]:
        act_filter = filters.get("act_name")
        matches = [
            chunk
            for chunk in self._section_matches
            if str(chunk.metadata.get("section_number")) == section_number
        ]
        if act_filter:
            return [chunk for chunk in matches if chunk.metadata.get("act_name") in act_filter]
        return matches


def _wrong_act_chunk(section: str, act_name: str, source_document: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{source_document}-{section}",
        text=f"{section}. Some unrelated provision text that happens to share this number.",
        score=0.55,
        metadata={
            "act_name": act_name,
            "section_number": section,
            "source_document": source_document,
        },
    )


@pytest.mark.parametrize(
    ("query", "section", "wrong_act_name", "wrong_source"),
    [
        (
            "Explain Section 20 of BNS",
            "20",
            "BOMBAY ACT",
            "MH_ACTS_1951.24_WILD-ANIMALS-AND-WILD-BIRDS-PROTECTION-ACT.PDF",
        ),
        (
            "Explain section 36 of BNSS",
            "36",
            "THE UTTAR PRADESH PRIVATE UNIVERSITIES ACT",
            "act_private_universities_2019.html",
        ),
        (
            "BSA Section 2 definitions explain",
            "2",
            "BOMBAY FODDER AND GRAIN CONTROL ACT",
            "mh_acts_1946.99_fodder-and-grain-control-act-bombay-1946.pdf",
        ),
    ],
)
def test_explicit_act_never_returns_unaudited_wrong_act_same_numbered_section(
    query: str,
    section: str,
    wrong_act_name: str,
    wrong_source: str,
) -> None:
    """The named Act's own document is unavailable (`section_matches=[]`
    simulates `needs_review`/missing), so the Act-agnostic hybrid leg is the
    ONLY thing that can return anything -- and here it returns nothing but an
    unrelated, never-audited Act's own same-numbered chunk. That chunk must
    never survive into `results`, at any score."""
    wrong_chunk = _wrong_act_chunk(section, wrong_act_name, wrong_source)
    fake_store = _FakeVectorStore(search_results=[wrong_chunk], section_matches=[])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=fake_store)

    _, results = asyncio.run(retriever.retrieve(query, top_k=8, filters={}))

    assert results == []


def test_rti_section_returns_section_and_correct_act_identity() -> None:
    """RTI is a real, named canonical Act this corpus indexes -- unlike the
    unaudited wrong Acts above, a correctly identified RTI chunk must be
    returned, floored, and carry the right Act identity."""
    rti_chunk = RetrievedChunk(
        chunk_id="rti-6",
        text="6. Request for obtaining information.—(1) A person who desires to obtain any information...",
        score=0.0,
        metadata={"act_name": "Right to Information Act", "section_number": "6"},
    )
    unrelated_chunk = _wrong_act_chunk(
        "6", "MUSLIM WOMEN PROTECTION RIGHTS MARRIAGE ACT", "muslim_women.pdf"
    )
    fake_store = _FakeVectorStore(search_results=[unrelated_chunk], section_matches=[rti_chunk])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=fake_store)

    _, results = asyncio.run(
        retriever.retrieve("RTI Act Section 6 application procedure", top_k=8, filters={})
    )

    assert len(results) == 1
    assert results[0].metadata.get("act_name") == "Right to Information Act"
    assert str(results[0].metadata.get("section_number")) == "6"
    assert results[0].score == _EXACT_SECTION_SCORE_FLOOR


@pytest.mark.parametrize(
    "query",
    [
        "RTI Act Section 6 application procedure",
        "RTI section 6 application procedure",
        "Explain Section 6 of Right to Information Act",
    ],
)
def test_rti_abbreviation_and_full_name_resolve_identically(query: str) -> None:
    rti_chunk = RetrievedChunk(
        chunk_id="rti-6",
        text="6. Request for obtaining information.—(1) A person who desires to obtain any information...",
        score=0.0,
        metadata={"act_name": "Right to Information Act", "section_number": "6"},
    )
    fake_store = _FakeVectorStore(search_results=[], section_matches=[rti_chunk])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=fake_store)

    _, results = asyncio.run(retriever.retrieve(query, top_k=8, filters={}))

    assert len(results) == 1
    assert results[0].metadata.get("act_name") == "Right to Information Act"
    assert results[0].score == _EXACT_SECTION_SCORE_FLOOR


@pytest.mark.parametrize(
    "query",
    [
        "BNS section 22 kya kehta hai?",
        "What does Section 26 of the BNS provide?",
        "BNS sec 27 ka meaning kya hai?",
    ],
)
def test_bns_abbreviation_first_and_explanatory_phrasing_also_hard_blocked(query: str) -> None:
    """Companion to the parametrized wrong-Act test above, covering query
    SHAPES that previously escaped `_named_section_citation` entirely (Act
    named BEFORE the number, or "of THE BNS" with the extra article) and so
    got NO Act-identity protection at all -- confirmed live for "What does
    Section 26 of the BNS provide?" (returned a Maharashtra Land Revenue Code
    chunk). Every one of these must still resolve to zero results rather than
    an unrelated Act's chunk once the named Act's own document is
    unavailable."""
    wrong_chunk = _wrong_act_chunk("999", "SOME UNRELATED ACT", "unrelated.pdf")
    # Use a section number the wrong chunk does NOT carry so a plain
    # metadata-equality leak cannot masquerade as a pass -- the real risk
    # proven live is the UNSCOPED hybrid leg returning it regardless of
    # section number equality.
    fake_store = _FakeVectorStore(search_results=[wrong_chunk], section_matches=[])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=fake_store)

    _, results = asyncio.run(retriever.retrieve(query, top_k=8, filters={}))

    assert wrong_chunk not in results


def test_chunk_matches_named_act_allows_known_variant() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        text="x",
        score=0.0,
        metadata={"act_name": "The Bharatiya Sakshya Adhiniyam", "section_number": "2"},
    )
    assert _chunk_matches_named_act(
        chunk, "Bharatiya Sakshya Adhiniyam", ["The Bharatiya Sakshya Adhiniyam"]
    )


def test_chunk_matches_named_act_allows_identity_token_match_despite_wrong_act_name_field() -> None:
    # Mirrors the documented IT-Act-mislabel rescue: the chunk's OWN
    # `act_name` field is unreliable/wrong, but its `source_document` still
    # names the requested Act.
    chunk = RetrievedChunk(
        chunk_id="c1",
        text="x",
        score=0.0,
        metadata={
            "act_name": "An Act",
            "source_document": "Information_Technology_Act_2000_Official.pdf",
            "section_number": "66",
        },
    )
    assert _chunk_matches_named_act(
        chunk, "Information Technology Act", ["THE INFORMATION TECHNOLOGY ACT"]
    )


def test_chunk_matches_named_act_rejects_unaudited_unrelated_act() -> None:
    chunk = RetrievedChunk(
        chunk_id="c1",
        text="x",
        score=0.0,
        metadata={
            "act_name": "BOMBAY ACT",
            "source_document": "MH_ACTS_1951.24_WILD-ANIMALS-AND-WILD-BIRDS-PROTECTION-ACT.PDF",
            "section_number": "20",
        },
    )
    known_variants = ["The Bharatiya Nyaya Sanhita", "BHARA TIY A NY A Y A SANHITA"]
    assert not _chunk_matches_named_act(chunk, "BHARA TIY A NY A Y A SANHITA", known_variants)


def test_filter_to_named_act_drops_only_confirmed_wrong_chunks() -> None:
    right = RetrievedChunk(
        chunk_id="right",
        text="x",
        score=0.0,
        metadata={"act_name": "The Bharatiya Sakshya Adhiniyam", "section_number": "2"},
    )
    wrong = RetrievedChunk(
        chunk_id="wrong",
        text="x",
        score=0.0,
        metadata={
            "act_name": "BOMBAY FODDER AND GRAIN CONTROL ACT",
            "source_document": "fodder.pdf",
            "section_number": "2",
        },
    )
    unlabeled_but_identity_matching = RetrievedChunk(
        chunk_id="unlabeled",
        text="x",
        score=0.0,
        metadata={"source_document": "The_Bharatiya_Sakshya_Adhiniyam.pdf", "section_number": "2"},
    )
    filtered = _filter_to_named_act(
        [right, wrong, unlabeled_but_identity_matching],
        "Bharatiya Sakshya Adhiniyam",
        ["The Bharatiya Sakshya Adhiniyam"],
    )
    assert right in filtered
    assert wrong not in filtered
    assert unlabeled_but_identity_matching in filtered


def test_cache_keys_do_not_collide_across_acts_sharing_a_section_number(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`retrieve()`'s cache key already embeds `filters` (which includes the
    resolved `act_name` list once a named Act is recognised) -- this asserts
    that guarantee directly rather than trusting it stayed true, since a
    future refactor of the cache-key string could silently drop it."""
    import app.rag.retriever as retriever_module

    seen_keys: list[str] = []

    async def _fake_get(cache_key: str, language: str | None = None) -> None:
        seen_keys.append(cache_key)

    async def _fake_set(cache_key: str, payload: dict, ttl_seconds: int) -> None:
        return None

    monkeypatch.setattr(retriever_module.retrieval_cache, "get", _fake_get)
    monkeypatch.setattr(retriever_module.retrieval_cache, "set", _fake_set)

    bns_chunk = RetrievedChunk(
        chunk_id="bns-318",
        text="318. Cheating.",
        score=0.0,
        metadata={"act_name": "The Bharatiya Nyaya Sanhita", "section_number": "318"},
    )
    bnss_chunk = RetrievedChunk(
        chunk_id="bnss-318",
        text="318. Record in High Court.",
        score=0.0,
        metadata={"act_name": "The Bharatiya Nagarik Suraksha Sanhita", "section_number": "318"},
    )
    fake_store = _FakeVectorStore(search_results=[], section_matches=[bns_chunk, bnss_chunk])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=fake_store)

    asyncio.run(retriever.retrieve("Section 318 of BNS", top_k=8, filters={}))
    asyncio.run(retriever.retrieve("Section 318 of BNSS", top_k=8, filters={}))

    assert len(seen_keys) == 2
    assert seen_keys[0] != seen_keys[1]
