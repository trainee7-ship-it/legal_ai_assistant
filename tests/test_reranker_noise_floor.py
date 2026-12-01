"""Regression for the "wife remarrying" wrong-source bug (2026-09-29):
"Meri wife doosri shaadi kar rahi hai, iska main kya karu?" (no Act named, no
curated `LegalReranker._topic_bonus` pattern covers bigamy/second-marriage)
confirmed live: every genuine candidate's raw fused score was ~0.015-0.016 --
pure noise. `legal_bonus` (+0.08, fires for ANY chunk with a populated
`act_name`/`section_number`/`article`) and `domain_bonus` (+0.10, fires on
any coincidental `legal_category` string match) have no topical precondition
of their own, unlike every `_topic_bonus` branch. Stacked with a spurious
single-token `overlap` hit (a PDF word-wrap artifact split "merit" into
"meri t"; "meri" is also the Hindi word for "my"), these two content-blind
bonuses alone lifted a completely unrelated Maharashtra university admissions
chunk from ~0.016 raw to a false 0.6 "verified" answer via the extractive-
fallback path (which fires once a chunk clears `_STRONG_GROUNDING_RETRY_
SCORE`, 0.30, in `app/services/chat_service.py`).

Fix: both bonuses are now gated behind `_MIN_RAW_SCORE_FOR_GENERIC_BONUS`
(0.05) on the chunk's own pre-bonus fused score -- NOT `overlap`, which the
"meri"/"merit" coincidence itself would also clear -- so they can only
amplify an already-somewhat-relevant candidate, never manufacture relevance
out of pure noise. This file pins that gate directly and confirms every
genuinely relevant case elsewhere in this test suite (`test_rag_relevance.py`,
`test_retrieval_relevance.py`, the live-gated `test_legal_benchmark.py`) kept
passing unmodified.
"""

from __future__ import annotations

import asyncio

from app.rag.reranker import _MIN_RAW_SCORE_FOR_GENERIC_BONUS, LegalReranker
from app.schemas.common import RetrievedChunk


def _rerank(
    query: str, chunks: list[RetrievedChunk], legal_category: str | None = None
) -> list[RetrievedChunk]:
    return asyncio.run(
        LegalReranker().rerank(query, chunks, top_k=len(chunks), legal_category=legal_category)
    )


def test_a_noise_score_chunk_never_clears_the_strong_grounding_floor_via_bonuses_alone() -> None:
    # Mirrors the real live repro: a completely unrelated chunk, a populated
    # `section_number` (so `legal_bonus` is eligible), a `legal_category`
    # that happens to match the query's classified domain (so `domain_bonus`
    # is eligible), and one spurious single-token lexical overlap -- at a
    # near-zero raw fused score.
    noise_chunk = RetrievedChunk(
        chunk_id="unrelated-university-chunk",
        text=(
            "49. Admission.-- Subject to the reservation policy of the State Government, "
            "admissions to all courses in the university departments and affiliated colleges "
            "shall be made on the basis of competitive meri t in accordance with the rules."
        ),
        score=0.016,
        metadata={"section_number": "49", "legal_category": "General Law"},
    )
    ranked = _rerank(
        "Meri wife doosri shaadi kar rahi hai, iska main kya karu?",
        [noise_chunk],
        legal_category="General Law",
    )
    assert ranked[0].score < 0.30, (
        f"noise chunk scored {ranked[0].score} -- would trigger the extractive-fallback path"
    )


def test_legal_bonus_and_domain_bonus_still_apply_above_the_relevance_floor() -> None:
    # The gate must not suppress these bonuses for a candidate that already
    # has genuine relevance -- their original purpose (amplifying, not
    # manufacturing, a real match) must be preserved.
    relevant_chunk = RetrievedChunk(
        chunk_id="real-match",
        text="138. Dishonour of cheque for insufficiency of funds in the account.",
        score=_MIN_RAW_SCORE_FOR_GENERIC_BONUS + 0.01,
        metadata={
            "section_number": "138",
            "act_name": "Negotiable Instruments Act",
            "legal_category": "Financial Law",
        },
    )
    below_floor_twin = RetrievedChunk(
        chunk_id="same-text-below-floor",
        text=relevant_chunk.text,
        score=_MIN_RAW_SCORE_FOR_GENERIC_BONUS - 0.01,
        metadata=dict(relevant_chunk.metadata),
    )
    ranked_above = _rerank("cheque bounce", [relevant_chunk], legal_category="Financial Law")
    ranked_below = _rerank("cheque bounce", [below_floor_twin], legal_category="Financial Law")
    # Both get the same `topic_bonus` (text is identical and on-topic), but
    # only the above-floor one also gets `legal_bonus` (+0.08) and
    # `domain_bonus` (+0.10) -- so it must score meaningfully higher despite
    # a lower raw `overlap`/base contribution being the only other input
    # that differs (both start from a `chunk.score` within 0.02 of each
    # other, dwarfed by the 0.18 combined bonus gap).
    assert ranked_above[0].score - ranked_below[0].score > 0.15


def test_gate_reads_the_chunks_own_pre_bonus_score_not_overlap() -> None:
    # A chunk with ZERO lexical overlap but a solid raw fused score must
    # still receive `legal_bonus`/`domain_bonus` -- the gate is on
    # `raw_score`, deliberately not on `overlap` (see this file's module
    # docstring for why `overlap` alone cannot distinguish noise).
    no_overlap_but_relevant = RetrievedChunk(
        chunk_id="no-lexical-overlap",
        text="Some chunk whose words never literally appear in the query at all.",
        score=_MIN_RAW_SCORE_FOR_GENERIC_BONUS + 0.05,
        metadata={"section_number": "1", "legal_category": "General Law"},
    )
    original_raw_score = no_overlap_but_relevant.score
    # `rerank()` mutates `chunk.score` in place -- capture the pre-rerank
    # value above before it's overwritten.
    ranked = _rerank(
        "completely different wording here", [no_overlap_but_relevant], legal_category="General Law"
    )
    # base = 0.75 * raw score (no overlap, no topic match) + legal_bonus (0.08) + domain_bonus (0.10)
    expected_floor = 0.75 * original_raw_score + 0.08 + 0.10 - 0.01
    assert ranked[0].score >= expected_floor
