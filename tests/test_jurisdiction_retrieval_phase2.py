"""Jurisdiction Routing (Phase 2): applicability/version eligibility at
retrieval time (`app.rag.kb_jurisdiction.jurisdiction_or_branches`,
`chunk_matches_jurisdiction`, `chunk_temporally_eligible`,
`filter_by_matter_context`), plus `LegalRetriever.retrieve`'s wiring of the
post-filter and the BM25 array-containment fix it depends on.
"""

import asyncio
from typing import Any
from unittest.mock import AsyncMock

from app.rag import kb_jurisdiction as kj
from app.rag.bm25_index import BM25Index
from app.rag.retriever import LegalRetriever
from app.schemas.common import RetrievedChunk


def _chunk(chunk_id: str, **metadata: Any) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text="Operative provision text long enough to count as real content.",
        score=0.9,
        metadata=metadata,
    )


# ---------------------------------------------------------------------------
# jurisdiction_or_branches / chunk_matches_jurisdiction
# ---------------------------------------------------------------------------


def test_mp_matter_excludes_unrelated_up_state_law() -> None:
    mp_chunk = _chunk("c1", applicability="specific_states", applicable_state_codes=["MP"])
    up_chunk = _chunk("c2", applicability="specific_states", applicable_state_codes=["UP"])
    assert kj.chunk_matches_jurisdiction(mp_chunk.metadata, ["MP"], None) is True
    assert kj.chunk_matches_jurisdiction(up_chunk.metadata, ["MP"], None) is False


def test_central_and_state_provisions_can_both_appear() -> None:
    central = _chunk("c1", applicability="all_india")
    state = _chunk("c2", applicability="specific_states", applicable_state_codes=["MP"])
    results = kj.filter_by_matter_context([central, state], ["MP"], None, None)
    assert {c.chunk_id for c in results} == {"c1", "c2"}


def test_unknown_applicability_is_never_an_unrestricted_fallback() -> None:
    unknown = _chunk("c1", applicability="unknown")
    assert kj.chunk_matches_jurisdiction(unknown.metadata, ["MP"], None) is False


def test_multi_state_matter_matches_either_state_not_forced_into_one() -> None:
    up_chunk = _chunk("c1", applicability="specific_states", applicable_state_codes=["UP"])
    mh_chunk = _chunk("c2", applicability="specific_states", applicable_state_codes=["MH"])
    ka_chunk = _chunk("c3", applicability="specific_states", applicable_state_codes=["KA"])
    results = kj.filter_by_matter_context([up_chunk, mh_chunk, ka_chunk], ["UP", "MH"], None, None)
    assert {c.chunk_id for c in results} == {"c1", "c2"}


def test_locality_branch_only_matches_when_locality_given() -> None:
    local_chunk = _chunk("c1", applicability="specific_states", applicable_localities=["Pune"])
    assert kj.chunk_matches_jurisdiction(local_chunk.metadata, ["MH"], None) is False
    assert kj.chunk_matches_jurisdiction(local_chunk.metadata, ["MH"], "Pune") is True


def test_no_state_resolved_applies_no_jurisdiction_constraint() -> None:
    assert kj.jurisdiction_or_branches([], None) == []
    state_only_chunk = _chunk("c1", applicability="specific_states", applicable_state_codes=["MH"])
    assert kj.filter_by_matter_context([state_only_chunk], [], None, None) == [state_only_chunk]


# ---------------------------------------------------------------------------
# chunk_temporally_eligible -- historical/current/future-effective
# ---------------------------------------------------------------------------


def test_future_effective_provision_excluded_from_current_law() -> None:
    future = _chunk("c1", effective_from="2027-01-01")
    assert kj.chunk_temporally_eligible(future.metadata, "2026-09-05") is False


def test_current_provision_with_no_end_date_is_eligible_today() -> None:
    current = _chunk("c1", effective_from="2020-01-01")
    assert kj.chunk_temporally_eligible(current.metadata, "2026-09-05") is True


def test_historical_question_retrieves_the_version_in_force_on_that_date() -> None:
    old_version = _chunk("c1", effective_from="2010-01-01", effective_to="2019-12-31")
    new_version = _chunk("c2", effective_from="2020-01-01", effective_to=None)
    assert kj.chunk_temporally_eligible(old_version.metadata, "2015-06-01") is True
    assert kj.chunk_temporally_eligible(new_version.metadata, "2015-06-01") is False
    assert kj.chunk_temporally_eligible(old_version.metadata, "2022-01-01") is False
    assert kj.chunk_temporally_eligible(new_version.metadata, "2022-01-01") is True


def test_missing_temporal_metadata_never_guessed_either_way() -> None:
    """Objective: "Dates/relationships insufficient hon toh...guess mat
    karo" -- absence of effective_from/effective_to is never treated as
    proof of eligibility OR ineligibility beyond what's actually known."""
    undated = _chunk("c1")
    assert kj.chunk_temporally_eligible(undated.metadata, "2026-09-05") is True
    assert kj.chunk_temporally_eligible(undated.metadata, "2015-01-01") is True


def test_old_versions_are_filtered_not_deleted() -> None:
    """A historical query about 2015 correctly excludes the 2020+ version
    from RESULTS -- `filter_by_matter_context` never mutates or drops the
    chunk from the corpus, only from this one query's eligible set."""
    old_version = _chunk("c1", effective_from="2010-01-01", effective_to="2019-12-31")
    new_version = _chunk("c2", effective_from="2020-01-01")
    results = kj.filter_by_matter_context([old_version, new_version], [], None, "2015-06-01")
    assert [c.chunk_id for c in results] == ["c1"]


def test_missing_temporal_coverage_returns_empty_not_a_wrong_version() -> None:
    """A historical date earlier than ANY version's effective_from means no
    verified version covers it -- the filter must return empty, never fall
    back to the current version as if it applied retroactively."""
    only_version = _chunk("c1", effective_from="2020-01-01")
    results = kj.filter_by_matter_context([only_version], [], None, "2005-01-01")
    assert results == []


def test_zero_results_never_silently_drops_the_filter() -> None:
    """Every candidate is state-mismatched -- the correct outcome is an
    EMPTY list, never a fallback to the unfiltered candidates."""
    wrong_state = _chunk("c1", applicability="specific_states", applicable_state_codes=["KA"])
    results = kj.filter_by_matter_context([wrong_state], ["MP"], None, None)
    assert results == []


# ---------------------------------------------------------------------------
# BM25Index._matches_filters -- array-containment fix
# ---------------------------------------------------------------------------


def test_bm25_matches_filters_treats_list_valued_metadata_as_membership() -> None:
    index = BM25Index()
    metadata = {"applicable_state_codes": ["MP", "UP"]}
    assert index._matches_filters(metadata, {"applicable_state_codes": "MP"}) is True
    assert index._matches_filters(metadata, {"applicable_state_codes": "KA"}) is False


def test_bm25_matches_filters_scalar_metadata_unaffected() -> None:
    index = BM25Index()
    assert (
        index._matches_filters({"source_document": "bns.pdf"}, {"source_document": "bns.pdf"})
        is True
    )
    assert (
        index._matches_filters({"source_document": "bns.pdf"}, {"source_document": "bnss.pdf"})
        is False
    )


# ---------------------------------------------------------------------------
# LegalRetriever.retrieve -- uniform enforcement across every internal path,
# private-document isolation preserved, cache keyed by matter context.
# ---------------------------------------------------------------------------


class _FakeEmbeddings:
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] for _ in texts]


def test_retrieve_applies_matter_filter_regardless_of_which_internal_path_matched() -> None:
    """Simulates the section-number-floor fallback path surfacing an
    out-of-state chunk alongside the normal fusion leg -- both must be
    filtered uniformly by the SAME post-filter before `retrieve` returns."""
    mp_chunk = _chunk(
        "mp1", section_number="12", applicability="specific_states", applicable_state_codes=["MP"]
    )
    up_chunk = _chunk(
        "up1", section_number="12", applicability="specific_states", applicable_state_codes=["UP"]
    )

    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[mp_chunk, up_chunk])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])

    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)
    _rewritten, results = asyncio.run(
        retriever.retrieve(
            "Section 12",
            top_k=5,
            matter_context={"state_codes": ["MP"], "locality": None, "as_of_date": None},
        )
    )
    assert [c.chunk_id for c in results] == ["mp1"]


def test_constitution_article_lookup_replaces_corrupt_nonempty_candidates() -> None:
    wrong = _chunk("state-act", article_number="14", instrument_type="constitution")
    correct = _chunk("constitution", section_number="14", applicability="all_india")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[wrong])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[correct])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(retriever.retrieve("Article 14 equality before law", top_k=5))

    assert [chunk.chunk_id for chunk in results] == ["constitution"]
    assert results[0].score >= 0.65


def test_attempt_to_murder_concept_forces_bns_section_109() -> None:
    section_109 = _chunk(
        "bns-109",
        section_number="109",
        act_name="BHARA TIY A NY A Y A SANHITA",
        source_document="The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf",
    )
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])

    async def by_section(number: str, filters: dict[str, Any]) -> list[RetrievedChunk]:
        assert "BHARA TIY A NY A Y A SANHITA" in filters.get("act_name", [])
        return [section_109] if number == "109" else []

    vector_store.find_by_section_number = AsyncMock(side_effect=by_section)
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)
    _rewritten, results = asyncio.run(
        retriever.retrieve("BNS ke tahat attempt to murder ki saza kya hai?", top_k=6)
    )
    assert [chunk.chunk_id for chunk in results] == ["bns-109"]
    assert results[0].score >= 0.65


def test_valid_contract_concept_forces_contract_act_section_10() -> None:
    section_10 = _chunk(
        "contract-10",
        section_number="10",
        act_name="THE INDIAN CONTRACT ACT",
        source_document="Indian_Contract_Act_1872_CAG_Official.pdf",
    )
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])

    async def by_section(number: str, filters: dict[str, Any]) -> list[RetrievedChunk]:
        assert "THE INDIAN CONTRACT ACT" in filters.get("act_name", [])
        return [section_10] if number == "10" else []

    vector_store.find_by_section_number = AsyncMock(side_effect=by_section)
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)
    _rewritten, results = asyncio.run(
        retriever.retrieve("Valid contract ke essential elements kya hain?", top_k=6)
    )
    assert [chunk.chunk_id for chunk in results] == ["contract-10"]


def test_snatching_concept_repairs_shifted_section_304_metadata() -> None:
    theft = _chunk("bns-303", section_number="303", act_name="BHARA TIY A NY A Y A SANHITA")
    snatching = _chunk("bns-shifted", section_number="305", act_name="BHARA TIY A NY A Y A SANHITA")
    snatching.text = (
        "304. (1) Theft is snatching if the offender suddenly or forcibly seizes property."
    )
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[theft, snatching])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    vector_store.find_by_section_number = AsyncMock(
        side_effect=lambda number, _filters: [theft] if number == "303" else []
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve("Snatching aur theft mein kanooni antar kya hai?", top_k=6)
    )

    assert {chunk.metadata.get("section_number") for chunk in results} == {"303", "304"}
    assert all(chunk.score >= 0.65 for chunk in results)


def test_breach_of_trust_comparison_forces_both_bns_provisions() -> None:
    chunks = {
        number: _chunk(
            f"bns-{number}", section_number=number, act_name="BHARA TIY A NY A Y A SANHITA"
        )
        for number in ("316", "318")
    }
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    vector_store.find_by_section_number = AsyncMock(
        side_effect=lambda number, _filters: [chunks[number]] if number in chunks else []
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve(
            "Criminal breach of trust aur cheating mein kya difference hai?", top_k=6
        )
    )

    assert {chunk.metadata.get("section_number") for chunk in results} == {"316", "318"}


def test_typoed_bns_section_lookup_uses_exact_act_scoped_retrieval() -> None:
    section_23 = _chunk(
        "bns-23",
        section_number="23",
        act_name="BHARA TIY A NY A Y A SANHITA",
        source_document="The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf",
    )
    section_23.text = "23. Nothing is an offence when the statutory conditions apply."
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[section_23])
    vector_store.find_named_section = AsyncMock(return_value=[section_23])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    vector_store.find_by_section_number = AsyncMock(return_value=[section_23])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve("explain secton 23 of bns", top_k=6, intent="SECTION_LOOKUP")
    )

    assert [chunk.metadata.get("section_number") for chunk in results] == ["23"]
    vector_store.search.assert_not_awaited()
    vector_store.find_named_section.assert_not_awaited()
    called_filters = vector_store.find_by_section_number.await_args.args[1]
    assert "BHARA TIY A NY A Y A SANHITA" in called_filters["act_name"]


def test_retrieve_private_document_metadata_is_never_jurisdiction_filtered() -> None:
    """A private per-user chunk has no `applicability` field at all --
    `matter_context` is a SHARED-corpus concept only; `retrieve`'s post-filter
    must never be applied to a caller that never resolved a State (verifies
    the empty-matter_context no-op path private retrieval relies on)."""
    private_chunk = _chunk("priv1", owner_user_id="user-1")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[private_chunk])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)
    _rewritten, results = asyncio.run(
        retriever.retrieve("my document", top_k=5, matter_context=None)
    )
    assert [c.chunk_id for c in results] == ["priv1"]


def test_retrieval_cache_key_differs_by_resolved_state() -> None:
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)
    asyncio.run(
        retriever.retrieve(
            "what about eviction",
            top_k=5,
            matter_context={"state_codes": ["MP"], "locality": None, "as_of_date": None},
        )
    )
    asyncio.run(
        retriever.retrieve(
            "what about eviction",
            top_k=5,
            matter_context={"state_codes": ["UP"], "locality": None, "as_of_date": None},
        )
    )
    # Each distinct matter context must cause its OWN vector search (a shared
    # cache entry would mean the second call short-circuits before reaching
    # `vector_store.search` at all).
    assert vector_store.search.await_count == 2


# ---------------------------------------------------------------------------
# QA pass 2026-09-28: Constitution topic routing, and new Act concept rules
# (TPA, Consumer Protection Act, Registration Act, Hindu Succession Act, BSA)
# ---------------------------------------------------------------------------


def test_preventive_detention_topic_routes_to_constitution_article_22_without_literal_citation() -> (
    None
):
    """No literal Article number appears in the question at all -- confirmed
    live (QA pass 2026-09-28), this used to fall through to a full
    corpus-wide hybrid search and typically landed on GLK/no-verified-context
    instead of the deterministic Article this topic always means."""
    article_22 = _chunk("const-22", article_number="22", instrument_type="constitution")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(
        side_effect=lambda number, _filters: [article_22] if number == "22" else []
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve(
            "Preventive detention aur normal arrest mein kya difference hai?", top_k=6
        )
    )

    assert [chunk.chunk_id for chunk in results] == ["const-22"]
    assert results[0].score >= 0.65


def test_habeas_corpus_topic_routes_to_constitution_articles_32_and_226() -> None:
    article_32 = _chunk("const-32", article_number="32", instrument_type="constitution")
    article_226 = _chunk("const-226", article_number="226", instrument_type="constitution")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(
        side_effect=lambda number, _filters: {"32": [article_32], "226": [article_226]}.get(
            number, []
        )
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve(
            "Illegal detention ke khilaf habeas corpus petition kaun file kar sakta hai?", top_k=6
        )
    )

    assert {chunk.chunk_id for chunk in results} == {"const-32", "const-226"}


def test_writ_jurisdiction_comparison_retrieves_both_named_articles() -> None:
    """Both Articles are named literally in the question. The pre-fix code
    only ever resolved article_match's single FIRST captured number (32),
    silently dropping 226 from a comparison question that explicitly asks
    for the difference between the two."""
    article_32 = _chunk("const-32", article_number="32", instrument_type="constitution")
    article_226 = _chunk("const-226", article_number="226", instrument_type="constitution")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(
        side_effect=lambda number, _filters: {"32": [article_32], "226": [article_226]}.get(
            number, []
        )
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve(
            "Article 32 aur Article 226 ki writ jurisdiction mein kya antar hai?", top_k=6
        )
    )

    assert {chunk.chunk_id for chunk in results} == {"const-32", "const-226"}


def test_sale_deed_vs_agreement_concept_forces_tpa_section_54() -> None:
    section_54 = _chunk("tpa-54", section_number="54", act_name="THE TRANSFER OF PROPERTY ACT")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])

    async def by_section(number: str, filters: dict[str, Any]) -> list[RetrievedChunk]:
        assert "THE TRANSFER OF PROPERTY ACT" in filters.get("act_name", [])
        return [section_54] if number == "54" else []

    vector_store.find_by_section_number = AsyncMock(side_effect=by_section)
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)
    _rewritten, results = asyncio.run(
        retriever.retrieve(
            "Property sale agreement aur sale deed mein kya difference hai?", top_k=6
        )
    )
    assert [chunk.chunk_id for chunk in results] == ["tpa-54"]


def test_consumer_complaint_filing_concept_forces_section_35() -> None:
    sections = {
        number: _chunk(
            f"consumer-{number}", section_number=number, act_name="THE CONSUMER PROTECTION ACT"
        )
        for number in ("34", "35", "38")
    }
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    vector_store.find_by_section_number = AsyncMock(
        side_effect=lambda number, _filters: [sections[number]] if number in sections else []
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve("Defective product ki consumer complaint kaise file karun?", top_k=6)
    )

    assert {chunk.metadata.get("section_number") for chunk in results} == {"34", "35", "38"}


def test_hindu_male_intestate_concept_forces_only_section_10_not_missing_8_or_9() -> None:
    """Sections 8/9 are a genuine, confirmed content gap (see
    app/rag/coverage_gaps.py) -- this must resolve Section 10 (what IS
    present) and must NOT be made to require 8/9, which do not exist in the
    corpus at all and would force an empty/misleading result."""
    section_10 = _chunk("hsa-10", section_number="10", act_name="THE HINDU SUCCESSION ACT")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    vector_store.find_by_section_number = AsyncMock(
        side_effect=lambda number, _filters: [section_10] if number == "10" else []
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve(
            "Hindu male bina will ke mar jaye to property ka distribution kaise hota hai?", top_k=6
        )
    )

    assert [chunk.metadata.get("section_number") for chunk in results] == ["10"]


def test_electronic_evidence_admissibility_concept_forces_bsa_section_63() -> None:
    section_63 = _chunk("bsa-63", section_number="63", act_name="Bharatiya Sakshya Adhiniyam")
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    vector_store.find_by_section_number = AsyncMock(
        side_effect=lambda number, _filters: [section_63] if number == "63" else []
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve("Electronic evidence court mein admissible kaise hota hai?", top_k=6)
    )

    assert [chunk.metadata.get("section_number") for chunk in results] == ["63"]


def test_registered_vs_unregistered_document_forces_registration_act_sections() -> None:
    sections = {
        number: _chunk(f"reg-{number}", section_number=number, act_name="THE REGISTRATION ACT")
        for number in ("17", "18", "49")
    }
    vector_store = AsyncMock()
    vector_store.search = AsyncMock(return_value=[])
    vector_store.find_named_section = AsyncMock(return_value=[])
    vector_store.find_constitution_article = AsyncMock(return_value=[])
    vector_store.find_by_section_number = AsyncMock(
        side_effect=lambda number, _filters: [sections[number]] if number in sections else []
    )
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=vector_store)

    _rewritten, results = asyncio.run(
        retriever.retrieve(
            "Registered will aur unregistered will mein kya difference hai?", top_k=6
        )
    )

    assert {chunk.metadata.get("section_number") for chunk in results} == {"17", "18", "49"}
