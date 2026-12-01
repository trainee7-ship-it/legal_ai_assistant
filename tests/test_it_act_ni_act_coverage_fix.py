"""Part 29 (2026-09-29/30) focused regression tests: the NI Act s.143A / IT
Act ss.43,66,67,66C,66D coverage fix, end to end against the live corpus.

Two layers, mirroring `tests/test_bns_bsa_repair_regression.py`'s own split:
- Plain Mongo reads (always run, no embedding model/network needed): hash,
  review_status, document_status, page-citation and principal-vs-amendment
  identity checks against the actual repaired/staged/newly-sourced documents
  in the running corpus.
- `LegalRetriever`-level checks (construct a real `EmbeddingProvider`, a
  genuine network/GPU call) gated behind `LEGAL_AI_RUN_BENCHMARK=1`, the
  same opt-in this codebase's other live-retrieval tests already use.
"""

from __future__ import annotations

import asyncio
import os

import pytest

pytestmark = pytest.mark.kb_required  # asserts facts about the seeded KB

from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.retriever import LegalRetriever
from app.rag.vector_store import MongoVectorStore

requires_benchmark_env = pytest.mark.skipif(
    not os.getenv("LEGAL_AI_RUN_BENCHMARK"),
    reason="set LEGAL_AI_RUN_BENCHMARK=1 to run live retrieval checks (needs MongoDB + the embedding model)",
)

IT_ACT_PRINCIPAL_UNAMENDED_SOURCE = "IT_Act_2000_India_Code.pdf"
IT_ACT_AMENDED_SOURCE = "IT_Act_2000_Amended_India_Code.pdf"
NI_ACT_SOURCE = "Negotiable_Instruments_Act_1881_Complete_Act.pdf"
STAGED_SPLIT_CANDIDATE_DOCUMENT_ID = "1069bc84-9657-47dd-b024-8da31d93d092"
AMENDED_SOURCE_DOCUMENT_ID = "cdcf7d3d-512d-41c9-b136-3ea247a09063"


def _run(coro):
    return asyncio.run(coro)


def test_article_21_lookup_excludes_schedule_paragraphs():
    async def _go():
        await mongodb.connect()
        try:
            results = await MongoVectorStore().find_constitution_article("21", {})
            assert results
            assert all("Protection of life and personal liberty" in item.text for item in results)
            assert all("Amendment of the Schedule" not in item.text for item in results)
        finally:
            await mongodb.close()

    _run(_go())


# --------------------------------------------------------------------------- NI Act s.143A: fixed, approved, retrievable


def test_ni_act_143a_is_approved_active_and_correctly_paged():
    async def _go():
        await mongodb.connect()
        try:
            coll = mongodb.db[EMBEDDINGS_METADATA]
            doc = await coll.find_one(
                {
                    "metadata.source_document": NI_ACT_SOURCE,
                    "metadata.section_number": "143A",
                    "metadata.document_status": "active",
                }
            )
            assert doc is not None, "NI Act Section 143A: no active, correctly-tagged chunk found."
            md = doc["metadata"]
            assert md["review_status"] == "approved"
            # "content_verified_repair" was a hand repair; since the 2026-10-12 re-chunk the
            # chunker tags the section from its own heading.
            assert md["section_number_provenance"] in {"content_verified_repair", "heading"}
            assert "Power to direct interim compensation" in doc["text"]
            assert "act_name" in md and "Negotiable" in md["act_name"]
        finally:
            await mongodb.close()

    _run(_go())


@requires_benchmark_env
def test_ni_act_143a_now_resolves_through_live_retrieval():
    async def _go():
        await mongodb.connect()
        try:
            retriever = LegalRetriever()
            _, results = await retriever.retrieve(
                "Section 143A of the Negotiable Instruments Act", top_k=8
            )
            approved_143a = [
                c
                for c in results
                if c.metadata.get("section_number") == "143A"
                and c.metadata.get("review_status") == "approved"
            ]
            assert approved_143a, (
                "Section 143A did not resolve through live retrieval after the fix."
            )
        finally:
            await mongodb.close()

    _run(_go())


# --------------------------------------------------------------------------- IT Act ss.43/66: fixed, approved, retrievable, correctly paged


@pytest.mark.parametrize(
    ("section", "expected_page", "expected_text"),
    [
        ("43", 15, "Penalty for damage to computer"),
        ("66", 20, "Hacking with computer system"),
    ],
)
def test_it_act_principal_section_is_approved_active_and_correctly_paged(
    section, expected_page, expected_text
):
    async def _go():
        await mongodb.connect()
        try:
            coll = mongodb.db[EMBEDDINGS_METADATA]
            doc = await coll.find_one(
                {
                    "metadata.source_document": IT_ACT_PRINCIPAL_UNAMENDED_SOURCE,
                    "metadata.section_number": section,
                    "metadata.document_status": "active",
                }
            )
            assert doc is not None, (
                f"IT Act Section {section}: no active, correctly-tagged chunk found."
            )
            md = doc["metadata"]
            assert md["review_status"] == "approved"
            # The approved re-chunk derives these values directly from the
            # repaired headings; the superseded v1 used a metadata backfill.
            assert md["section_number_provenance"] == "heading"
            assert md["page_number"] == expected_page
            assert md["act_name"] == "THE INFORMATION TECHNOLOGY ACT"
            assert expected_text in doc["text"]
        finally:
            await mongodb.close()

    _run(_go())


@requires_benchmark_env
@pytest.mark.parametrize("section", ["43", "66"])
def test_it_act_principal_section_now_resolves_through_live_retrieval(section):
    async def _go():
        await mongodb.connect()
        try:
            retriever = LegalRetriever()
            _, results = await retriever.retrieve(f"IT Act Section {section}", top_k=8)
            approved = [
                c
                for c in results
                if c.metadata.get("section_number") == section
                and c.metadata.get("review_status") == "approved"
                and c.metadata.get("act_name") == "THE INFORMATION TECHNOLOGY ACT"
            ]
            assert approved, (
                f"Section {section} did not resolve through live retrieval after the fix."
            )
        finally:
            await mongodb.close()

    _run(_go())


# --------------------------------------------------------------------------- IT Act s.67: split candidate approved and active


def test_it_act_section_67_split_candidate_is_approved_and_active():
    async def _go():
        await mongodb.connect()
        try:
            coll = mongodb.db[EMBEDDINGS_METADATA]
            doc = await coll.find_one(
                {
                    "document_id": STAGED_SPLIT_CANDIDATE_DOCUMENT_ID,
                    "metadata.section_number": "67",
                }
            )
            assert doc is not None, "Section 67 split candidate chunk not found."
            md = doc["metadata"]
            assert md["document_status"] == "active"
            assert md["review_status"] == "approved"
            assert "Publishing of information which is obscene" in doc["text"]
            active_count = await coll.count_documents(
                {
                    "document_id": STAGED_SPLIT_CANDIDATE_DOCUMENT_ID,
                    "metadata.document_status": "active",
                }
            )
            assert active_count == 91
        finally:
            await mongodb.close()

    _run(_go())


@requires_benchmark_env
def test_it_act_section_67_resolves_through_live_retrieval_after_approval():
    async def _go():
        await mongodb.connect()
        try:
            retriever = LegalRetriever()
            _, results = await retriever.retrieve("IT Act Section 67", top_k=8)
            approved = [
                c
                for c in results
                if c.metadata.get("section_number") == "67"
                and c.metadata.get("document_status") == "active"
                and c.metadata.get("review_status") == "approved"
            ]
            assert approved, "Approved Section 67 did not resolve through live retrieval."
        finally:
            await mongodb.close()

    _run(_go())


# --------------------------------------------------------------------------- IT Act ss.66C/66D: sourced, approved, and retrievable


@pytest.mark.parametrize("section", ["66C", "66D"])
def test_it_act_66c_66d_sourced_from_amended_text_and_approved(section):
    async def _go():
        await mongodb.connect()
        try:
            coll = mongodb.db[EMBEDDINGS_METADATA]
            doc = await coll.find_one(
                {
                    "document_id": AMENDED_SOURCE_DOCUMENT_ID,
                    "metadata.section_number": section,
                }
            )
            assert doc is not None, (
                f"Section {section}: no chunk found in the newly-sourced amended text."
            )
            md = doc["metadata"]
            assert md["source_document"] == IT_ACT_AMENDED_SOURCE
            assert md["review_status"] == "approved"
            assert md["verification_status"] == "verified"
            assert md["page_number"] == 24
            assert (
                md["act_name"] == "THE INFORMATION TECHNOLOGY ACT"
            )  # principal Act, not the Amendment Act
        finally:
            await mongodb.close()

    _run(_go())


def test_it_act_66c_66d_confirmed_absent_from_the_unamended_principal_source():
    """Principal-vs-amendment separation, the other direction: the ORIGINAL,
    still-active, unamended `IT_Act_2000_India_Code.pdf` must NOT carry any
    chunk claiming to be 66C/66D -- those sections were inserted by the 2008
    Amendment and never existed in this specific 2000-era text. A future
    careless fix must never backfill 66C/66D onto the wrong document."""

    async def _go():
        await mongodb.connect()
        try:
            coll = mongodb.db[EMBEDDINGS_METADATA]
            for section in ("66C", "66D"):
                count = await coll.count_documents(
                    {
                        "metadata.source_document": IT_ACT_PRINCIPAL_UNAMENDED_SOURCE,
                        "metadata.section_number": section,
                    }
                )
                assert count == 0, (
                    f"Section {section} incorrectly tagged onto the unamended principal-Act document."
                )
        finally:
            await mongodb.close()

    _run(_go())


@requires_benchmark_env
@pytest.mark.parametrize(
    "query",
    [
        "Section 66C of the IT Act",
        "Section 66D of the IT Act",
    ],
)
def test_it_act_66c_66d_resolve_through_live_retrieval_after_approval(query):
    async def _go():
        await mongodb.connect()
        try:
            retriever = LegalRetriever()
            _, results = await retriever.retrieve(query, top_k=8)
            expected = query.split("Section ", 1)[1].split(" ", 1)[0]
            approved = [
                c
                for c in results
                if c.metadata.get("review_status") == "approved"
                and c.metadata.get("section_number") == expected
            ]
            assert approved, f"Approved Section {expected} did not resolve through live retrieval."
        finally:
            await mongodb.close()

    _run(_go())
