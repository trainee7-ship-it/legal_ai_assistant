"""Regression for the 2026-10-07 live QA findings on "BNSS 35".

1. `BNSS 35` / `Explain BNSS Section 35` were refused although s.35 was found.
   The exact-citation path relabels a matched chunk's `act_name` to the stored
   OCR-split spelling ("THE BHARA TIY A NAGARIK SURAKSHA SANHITA"); the
   filename-identity guard only knew the properly spaced spelling, so it called
   the SAME Act a conflict and the relevance gate dropped the only candidate.
   The full-name phrasing skipped the relabel and passed -- which is why only
   the acronym failed.
2. The only candidate came from a document flagged as a redundant duplicate
   scan; the Act's official copy (its s.35 heading sits mid-chunk under a stale
   tag) was never considered. Trusted copies must be recovered and preferred.
3. The refusal path's second retrieval was untimed and unbounded.

No special-casing of BNSS/35: every assertion below is stated for the general
mechanism (spacing-garbled Act names, flagged duplicates, bounded disclosure).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.rag.relevance import chunk_identity_conflict, is_relevant_chunk
from app.rag.reranker import LegalReranker
from app.rag.retriever import LegalRetriever
from app.rag.source_trust import is_flagged_duplicate_source, prefer_trusted_sources
from app.rag.types import DocumentChunk
from app.rag.vector_store import VectorStore
from app.schemas.common import RetrievedChunk
from app.services import chat_service
from app.services.chat_service import ChatService, _request_timings

GARBLED_BNSS = "THE BHARA TIY A NAGARIK SURAKSHA SANHITA"
DUP_FILE = "Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf"
OFFICIAL_FILE = "BNSS_2023_Official_Gazette.pdf"


def _chunk(chunk_id: str, source: str, act_name: str, *, score: float = 0.65, **meta: Any):
    return RetrievedChunk(
        chunk_id=chunk_id,
        score=score,
        text="35. (1) Any police officer may without an order from a Magistrate arrest any person",
        metadata={
            "act_name": act_name,
            "section_number": "35",
            "source_document": source,
            **meta,
        },
    )


class TestSpacingGarbledActNamesAreNotIdentityConflicts:
    def test_properly_spaced_filename_with_ocr_split_act_name_is_the_same_act(self) -> None:
        assert not chunk_identity_conflict(_chunk("a", DUP_FILE, GARBLED_BNSS))

    def test_bns_ocr_split_spelling_is_still_accepted(self) -> None:
        chunk = _chunk("a", "Bharatiya_Nyaya_Sanhita_2023.pdf", "BHARA TIY A NY A Y A SANHITA")
        assert not chunk_identity_conflict(chunk)

    def test_a_genuinely_different_act_under_that_filename_is_still_a_conflict(self) -> None:
        assert chunk_identity_conflict(_chunk("a", DUP_FILE, "Negotiable Instruments Act"))

    def test_exact_citation_candidate_with_relabelled_act_clears_the_relevance_gate(self) -> None:
        for query in ("BNSS 35", "Explain BNSS Section 35"):
            assert is_relevant_chunk(
                query, query, _chunk("a", DUP_FILE, GARBLED_BNSS), intent="SECTION_LOOKUP"
            )

    def test_explicit_act_guard_still_rejects_a_different_act(self) -> None:
        ni_chunk = _chunk(
            "n", "Negotiable_Instruments_Act_1881_Complete_Act.pdf", "Negotiable Instruments Act"
        )
        assert not is_relevant_chunk("BNSS 35", "BNSS 35", ni_chunk, intent="SECTION_LOOKUP")


class TestFlaggedDuplicateSources:
    @pytest.mark.parametrize(
        "metadata",
        [
            {"document_key": "bharatiya-nagarik-suraksha-sanhita-2023-dup"},
            {"version_label": "Redundant duplicate scan of the BNSS, 2023"},
        ],
    )
    def test_flagged(self, metadata: dict[str, str]) -> None:
        assert is_flagged_duplicate_source(metadata)

    @pytest.mark.parametrize(
        "metadata",
        [{}, {"document_key": None}, {"document_key": "bns-2023"}, {"version_label": "Official"}],
    )
    def test_not_flagged(self, metadata: dict[str, str | None]) -> None:
        assert not is_flagged_duplicate_source(metadata)

    def test_prefer_trusted_sources_is_a_stable_reorder(self) -> None:
        dup = _chunk("dup", DUP_FILE, GARBLED_BNSS, document_key="x-dup")
        first = _chunk("t1", OFFICIAL_FILE, GARBLED_BNSS)
        second = _chunk("t2", OFFICIAL_FILE, GARBLED_BNSS)
        assert [c.chunk_id for c in prefer_trusted_sources([dup, first, second])] == [
            "t1",
            "t2",
            "dup",
        ]

    def test_reranker_breaks_a_near_tie_in_favour_of_the_trusted_copy(self) -> None:
        dup = _chunk("dup", DUP_FILE, GARBLED_BNSS, score=0.66, document_key="x-dup")
        trusted = _chunk("trusted", OFFICIAL_FILE, GARBLED_BNSS, score=0.65)
        ranked = asyncio.run(LegalReranker().rerank("BNSS 35", [dup, trusted], top_k=2))
        assert ranked[0].chunk_id == "trusted"


class _FakeEmbeddings:
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


class _ExactPathStore(VectorStore):
    """Metadata equality finds only the flagged duplicate (the official copy's
    chunk carries a stale tag); the text-heading scan finds the official one."""

    def __init__(self, metadata_matches, heading_scan) -> None:
        self._metadata_matches = metadata_matches
        self._heading_scan = heading_scan
        self.heading_scan_calls = 0

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        raise NotImplementedError

    async def search(self, query_embedding, query, top_k, filters, mode="hybrid"):
        raise AssertionError("an exact citation must not fall through to hybrid search")

    async def delete_by_source(self, source_document: str) -> int:
        raise NotImplementedError

    async def find_by_section_number(self, section_number, filters):
        return [c.model_copy(deep=True) for c in self._metadata_matches]

    async def find_named_section(self, section_number, act_name, filters, known_variants=None):
        self.heading_scan_calls += 1
        found = [c.model_copy(deep=True) for c in self._heading_scan]
        for chunk in found:  # the real store relabels a heading-confirmed chunk
            chunk.metadata["section_number"] = section_number
            chunk.metadata["section_number_provenance"] = "heading"
        return found


def _retrieve(store: _ExactPathStore, query: str = "BNSS 35"):
    retriever = LegalRetriever(embeddings=_FakeEmbeddings(), vector_store=store)
    return asyncio.run(retriever.retrieve(query, top_k=5, filters={}, intent="SECTION_LOOKUP"))


class TestExactCitationPrefersTrustedCopy:
    def test_official_copy_is_recovered_and_listed_before_the_duplicate(self) -> None:
        dup = _chunk(
            "dup", DUP_FILE, "The Bharatiya Nagarik Suraksha Sanhita", document_key="k-dup"
        )
        official = _chunk("official", OFFICIAL_FILE, GARBLED_BNSS, section_number="326")
        store = _ExactPathStore([dup], [official])
        _rewritten, results = _retrieve(store)
        assert [c.chunk_id for c in results] == ["official", "dup"]
        assert results[0].metadata["section_number"] == "35"  # heading-confirmed, not the stale tag
        assert store.heading_scan_calls == 1

    def test_scan_is_skipped_when_a_trusted_copy_already_matched(self) -> None:
        official = _chunk("official", OFFICIAL_FILE, GARBLED_BNSS)
        dup = _chunk(
            "dup", DUP_FILE, "The Bharatiya Nagarik Suraksha Sanhita", document_key="k-dup"
        )
        store = _ExactPathStore([dup, official], [])
        _rewritten, results = _retrieve(store)
        assert [c.chunk_id for c in results] == ["official", "dup"]
        assert store.heading_scan_calls == 0

    def test_duplicate_alone_is_still_returned_when_no_trusted_copy_exists(self) -> None:
        dup = _chunk(
            "dup", DUP_FILE, "The Bharatiya Nagarik Suraksha Sanhita", document_key="k-dup"
        )
        store = _ExactPathStore([dup], [])
        _rewritten, results = _retrieve(store)
        assert [c.chunk_id for c in results] == ["dup"]


class TestRefusalTimingIsReported:
    def _run(self, fake_self, timings: dict[str, float]):
        token = _request_timings.set(timings)
        try:
            return asyncio.run(
                ChatService._no_verified_context_answer(
                    fake_self, "an unanswerable question", "english"
                )
            )
        finally:
            _request_timings.reset(token)

    def _fake_self(self, disclosure):
        return SimpleNamespace(_unverified_candidate_disclosure=disclosure)

    def test_disclosure_time_lands_in_stage_timings(self) -> None:
        async def slow_disclosure(question: str, language: str) -> None:
            await asyncio.sleep(0.05)

        timings: dict[str, float] = {}
        self._run(self._fake_self(slow_disclosure), timings)
        assert timings["refusal_disclosure_ms"] >= 45

    def test_timings_are_untouched_outside_a_chat_request(self) -> None:
        asyncio.run(
            ChatService._no_verified_context_answer(
                self._fake_self(AsyncMock(return_value=None)), "q", "english"
            )
        )
        assert _request_timings.get() is None

    def test_a_stalled_disclosure_retrieval_is_cut_off_and_flagged(self, monkeypatch) -> None:
        monkeypatch.setattr(chat_service.settings, "chat_unverified_disclosure_enabled", True)
        monkeypatch.setattr(
            chat_service.settings, "chat_unverified_disclosure_timeout_seconds", 0.05
        )

        async def stalled(*_args: Any, **_kwargs: Any):
            await asyncio.sleep(5)

        fake_self = SimpleNamespace(retriever=SimpleNamespace(retrieve=stalled))
        timings: dict[str, float] = {}
        token = _request_timings.set(timings)
        try:
            result = asyncio.run(
                ChatService._unverified_candidate_disclosure(fake_self, "anything", "english")
            )
        finally:
            _request_timings.reset(token)
        assert result is None
        assert timings["refusal_disclosure_timed_out"] == 1.0
