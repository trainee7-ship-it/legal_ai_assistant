"""A question that explicitly spans two Acts must retrieve both.

2026-10-31: "Can I get a protection order under the domestic violence act and
also file for divorce under the Hindu Marriage Act?" returned the Hindu Marriage
Act alone -- `retrieve` routed only the FIRST matching `CONCEPT_SECTION_RULES`
entry and its fast path returned before the second Act was looked up.
"""

import asyncio
from typing import Any

from app.rag.query_rewriter import CONCEPT_SECTION_RULES
from app.rag.retriever import (
    LegalRetriever,
    _additional_concept_rules,
    _merge_multi_act_results,
)
from app.rag.types import DocumentChunk
from app.rag.vector_store import VectorStore
from app.schemas.common import RetrievedChunk

BOTH = (
    "Can I get a protection order under the domestic violence act and also file for "
    "divorce under the Hindu Marriage Act?"
)
DV_ONLY = "My husband beats me daily, what can I do under the domestic violence law?"


def _primary(query: str):
    return next(((a, s) for p, a, s, _ in CONCEPT_SECTION_RULES if p.search(query)), None)


def test_second_act_rule_is_found_only_when_the_raw_query_matches_it() -> None:
    primary = _primary(BOTH)
    extras = _additional_concept_rules(BOTH, primary)
    assert primary is not None
    assert {primary[0], *(act for act, _ in extras)} >= {"HINDU MARRIAGE", "DV ACT"}
    assert _additional_concept_rules(DV_ONLY, _primary(DV_ONLY)) == []
    assert _additional_concept_rules("anything", None) == []


def _chunk(cid: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, text=cid, score=0.5, metadata={})


def test_merge_reserves_slots_for_the_extra_act_and_never_exceeds_top_k() -> None:
    primary = [_chunk(f"p{i}") for i in range(8)]
    extra = [_chunk(f"e{i}") for i in range(6)]
    merged = _merge_multi_act_results(primary, [extra], 8)
    assert len(merged) == 8
    assert [c.chunk_id for c in merged[-3:]] == ["e0", "e1", "e2"]
    assert merged[0].chunk_id == "p0"
    assert _merge_multi_act_results(primary, [[]], 8) == primary
    assert _merge_multi_act_results(primary, [primary[:2]], 8) == primary  # duplicates ignored


class _Embeddings:
    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] for _ in texts]


class _Store(VectorStore):
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    async def upsert_chunks(self, chunks: list[DocumentChunk]) -> None:
        raise NotImplementedError

    async def search(self, query_embedding, query, top_k, filters, mode="hybrid"):
        return []

    async def delete_by_source(self, source_document: str) -> int:
        raise NotImplementedError

    async def find_by_section_number(
        self, section_number: str, filters: dict[str, Any]
    ) -> list[RetrievedChunk]:
        names = filters.get("act_name")
        return [
            c
            for c in self._chunks
            if str(c.metadata.get("section_number")) == section_number
            and (not names or c.metadata.get("act_name") in names)
        ]


def _act_chunk(act: str, section: str, source: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"{source}-{section}",
        text=f"{section}. Operative text of section {section} of {act}.",
        score=0.4,
        metadata={"act_name": act, "section_number": section, "source_document": source},
    )


def _store() -> _Store:
    dv = "THE PROTECTION OF WOMEN FROM DOMESTIC VIOLENCE ACT"
    return _Store(
        [_act_chunk(dv, s, "dv.pdf") for s in ("12", "17", "18", "19", "20", "22")]
        + [_act_chunk("Hindu Marriage Act", s, "hma.pdf") for s in ("13", "13A", "13B")]
    )


def test_question_naming_both_acts_retrieves_both() -> None:
    retriever = LegalRetriever(embeddings=_Embeddings(), vector_store=_store())
    _, results = asyncio.run(retriever.retrieve(BOTH, top_k=8, filters={}))
    acts = {chunk.metadata["act_name"] for chunk in results}
    assert acts == {"Hindu Marriage Act", "THE PROTECTION OF WOMEN FROM DOMESTIC VIOLENCE ACT"}
    assert len(results) <= 8


def test_single_act_question_is_unchanged() -> None:
    retriever = LegalRetriever(embeddings=_Embeddings(), vector_store=_store())
    _, results = asyncio.run(retriever.retrieve(DV_ONLY, top_k=8, filters={}))
    assert {chunk.metadata["act_name"] for chunk in results} == {
        "THE PROTECTION OF WOMEN FROM DOMESTIC VIOLENCE ACT"
    }
