"""Q22 regression (2026-09-29): "Explain section 36 of BNSS" returned BNS's
own Section 36 instead of BNSS's, even though both Acts are fully repaired,
approved, and each has its own clean, correctly-tagged Section 36 chunk.

Root cause, confirmed live via a direct, uncached `LegalRetriever.retrieve()`
call for the exact failing query (which returned the correct BNSS chunk in
isolation, proving the retriever itself was never wrong): `ResponseCache.
_keys()`'s SECTION_LOOKUP bucket was scoped by section number alone (fixed
once already for the "Section 420 IPC" bug -- see
`test_section_lookup_bucket_key_is_scoped_to_parsed_section_number` in
`tests/test_response_cache.py`), but not by which Act was EXPLICITLY named.
"Explain Section 36 BNS" (an earlier question in the same 50-question run)
and "Explain section 36 of BNSS" both parse to `section_number="36"` and are
>0.90 cosine similar on the real embedding model, so once the first was
answered and cached, the second's semantic-cache lookup silently replayed
the first's (wrong-Act) cached answer.

A second, narrower gap was hardened defensively while diagnosing this (not
itself the live failure, since BNS's and BNSS's real `act_name` identity
tokens never actually overlapped enough to collide today): `_chunk_matches_
named_act`'s loose token-overlap fallback could, in principle, treat a
confirmed-different REGISTERED Act's chunk as a match purely because both
Acts' names share words ("Bharatiya", "Sanhita"). Hardened to hard-reject any
chunk whose own `act_name` is a confirmed variant of a different registered
Act once the query's Act resolved to a known abbreviation, while preserving
the OCR-mislabeled/no-act-name recovery path unchanged (see `tests/
test_wrong_act_hard_block.py`'s own `test_filter_to_named_act_drops_only_
confirmed_wrong_chunks`, which this file does not duplicate).

Two layers, mirroring `tests/test_bns_bsa_repair_regression.py`'s own split:
- Unit (no DB): pins the parser, the cache bucket key, and the hardened
  allowlist check directly.
- Integration (live DB + embedding model, gated behind LEGAL_AI_RUN_
  BENCHMARK=1): exercises the real end-to-end retriever for every phrasing
  the ticket requires, including the same-session no-leakage case.
"""

from __future__ import annotations

import asyncio
import os
from typing import ClassVar

import pytest

from app.cache.response_cache import ResponseCache
from app.intent.detector import parse_section_lookup, parse_section_lookup_act
from app.rag.retriever import _KNOWN_ACT_NAME_TO_KEY, _chunk_matches_named_act
from app.schemas.common import RetrievedChunk

requires_benchmark_env = pytest.mark.skipif(
    not os.getenv("LEGAL_AI_RUN_BENCHMARK"),
    reason="set LEGAL_AI_RUN_BENCHMARK=1 to run live retrieval checks (needs MongoDB + the embedding model)",
)


class TestActAbbreviationParsingUnit:
    """No DB. Pins `parse_section_lookup_act`'s behavior for every phrasing
    the ticket names, including the negative (still-ambiguous) case."""

    @pytest.mark.parametrize(
        ("question", "expected_act"),
        [
            ("Explain section 36 of BNSS", "BNSS"),
            ("BNSS Section 36", "BNSS"),
            ("Section 36 of the BNSS", "BNSS"),
            ("Explain section 36 of BNS", "BNS"),
            ("BNS Section 36", "BNS"),
            ("Explain Section 36 of the Bharatiya Nagarik Suraksha Sanhita", "BNSS"),
            ("Explain Section 36 of the Bharatiya Nyaya Sanhita", "BNS"),
        ],
    )
    def test_parses_the_correct_act_for_every_required_phrasing(
        self, question: str, expected_act: str
    ) -> None:
        assert parse_section_lookup_act(question) == expected_act

    def test_bare_section_number_remains_ambiguous(self) -> None:
        # Requirement: bare "Section 36" must not silently choose an Act.
        assert parse_section_lookup_act("Section 36") is None
        assert parse_section_lookup_act("Explain section 36") is None


class TestExplainLeadVerbPhrasingUnit:
    """2026-09-30 QA pass: 18 of 21 failures in a 100-question multilingual
    benchmark used the shape "Explain <Act> <section> in simple words." (the
    explanatory cue word BEFORE the citation, not after) or, in seven
    languages, a native "explain" verb with no English/Hindi cue word at
    all. `parse_section_lookup`'s fallback previously only ever checked
    TRAILING text for a recognized filler word -- "in simple words" and the
    native forms below matched none of the (then-English/Hindi-only) filler
    vocabulary, so every one of these returned `None` despite the corpus
    holding the exact section, which skipped Act-scoped retrieval filtering
    entirely and let the wrong Act's chunks win on unscoped similarity
    (confirmed live in Mongo: BNS/BNSS/BSA/Contract Act all have the exact
    sections these questions name, `review_status="approved"`).
    """

    @pytest.mark.parametrize(
        ("question", "expected_act", "expected_section"),
        [
            ("Explain Bharatiya Nyaya Sanhita 63 in simple words.", "BNS", "63"),
            ("Explain Bharatiya Nagarik Suraksha Sanhita 35 in simple words.", "BNSS", "35"),
            ("Explain Indian Contract Act Section 10 in simple words.", "CONTRACT", "10"),
            # Same-number cross-Act collision, same phrasing shape as above --
            # both Acts have their own real Section 63; each must resolve to
            # ITS Act, never the other's, exactly like the bare-abbreviation
            # collision case `TestActAbbreviationParsingUnit` already pins.
            # (The BNS row is the first case above; it is not repeated.)
            ("Explain Bharatiya Sakshya Adhiniyam 63 in simple words.", "BSA", "63"),
            # Native "explain" verb, no English/Hindi cue word anywhere --
            # the seven-language gap `_EXPLANATORY_FILLER_RE` closes.
            ("Bharatiya Nyaya Sanhita 63 எளிய தமிழில் விளக்கவும்.", "BNS", "63"),
            ("Bharatiya Nyaya Sanhita 303 সহজ বাংলায় ব্যাখ্যা করুন।", "BNS", "303"),
            ("Bharatiya Nyaya Sanhita 318 सोप्या मराठीत समजावून सांगा.", "BNS", "318"),
            ("Bharatiya Nyaya Sanhita 64 ను సులభమైన తెలుగులో వివరించండి.", "BNS", "64"),
            ("Bharatiya Nyaya Sanhita 80 સરળ ગુજરાતીમાં સમજાવો.", "BNS", "80"),
            ("Bharatiya Sakshya Adhiniyam 63 ಅನ್ನು ಸರಳ ಕನ್ನಡದಲ್ಲಿ ವಿವರಿಸಿ.", "BSA", "63"),
            ("Bharatiya Sakshya Adhiniyam 104 کو آسان اردو میں سمجھائیں۔", "BSA", "104"),
            ("Bharatiya Nagarik Suraksha Sanhita 482 সহজ বাংলায় ব্যাখ্যা করুন।", "BNSS", "482"),
            ("Bharatiya Nagarik Suraksha Sanhita 530 सोप्या मराठीत समजावून सांगा.", "BNSS", "530"),
        ],
    )
    def test_explain_phrasing_resolves_to_the_correct_act_and_section(
        self,
        question: str,
        expected_act: str,
        expected_section: str,
    ) -> None:
        assert parse_section_lookup_act(question) == expected_act
        assert parse_section_lookup(question) == expected_section


class TestResponseCacheBucketSeparationUnit:
    """No DB (Redis on loopback only, exempted by `conftest.py`'s network
    guard). Pins the actual root cause directly: the answer-cache bucket key
    must differ for BNS Section 36 vs BNSS Section 36."""

    @staticmethod
    def _bucket_for(question: str) -> str:
        cache = ResponseCache()
        normalized = cache.normalize(question)
        bucket_key, _ = asyncio.run(cache._keys("english", "SECTION_LOOKUP", normalized))
        return bucket_key

    def test_bns_and_bnss_section_36_never_share_a_bucket(self) -> None:
        assert self._bucket_for("Explain section 36 of BNSS") != self._bucket_for(
            "Explain Section 36 BNS"
        )

    def test_every_required_bnss_phrasing_shares_one_bucket(self) -> None:
        buckets = {
            self._bucket_for(question)
            for question in (
                "Explain section 36 of BNSS",
                "BNSS Section 36",
                "Section 36 of the BNSS",
            )
        }
        assert len(buckets) == 1

    def test_full_act_name_forms_bucket_the_same_as_their_abbreviation(self) -> None:
        assert self._bucket_for(
            "Explain Section 36 of the Bharatiya Nagarik Suraksha Sanhita"
        ) == self._bucket_for("Explain section 36 of BNSS")
        assert self._bucket_for(
            "Explain Section 36 of the Bharatiya Nyaya Sanhita"
        ) == self._bucket_for("Explain section 36 of BNS")

    def test_bare_section_number_keeps_the_original_shared_bucket_behavior(self) -> None:
        # No Act named -> unaffected by this fix: still one shared bucket,
        # the pre-existing "Section 420 IPC" same-provision-paraphrase
        # behavior (see `tests/test_response_cache.py`).
        assert self._bucket_for("Section 36") == self._bucket_for("Explain section 36")

    def test_bns_and_bnss_entry_keys_also_never_collide(self) -> None:
        cache = ResponseCache()
        _, bnss_entry = asyncio.run(
            cache._keys("english", "SECTION_LOOKUP", cache.normalize("Explain section 36 of BNSS"))
        )
        _, bns_entry = asyncio.run(
            cache._keys("english", "SECTION_LOOKUP", cache.normalize("Explain Section 36 BNS"))
        )
        assert bnss_entry != bns_entry


class TestChunkMatchesNamedActHardeningUnit:
    """No DB. Pins the `_chunk_matches_named_act` hardening against REAL
    BNS/BNSS `act_name` metadata variants (not synthetic unregistered Acts,
    which `tests/test_wrong_act_hard_block.py` already covers)."""

    _KNOWN_BNSS_VARIANTS: ClassVar[list[str]] = [
        "The Bharatiya Nagarik Suraksha Sanhita",
        "Bharatiya Nagarik Suraksha Sanhita",
        "Suraksha Sanhita",
        "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
        "Chapter XIII of the Bharatiya Nagarik Suraksha Sanhita",
    ]
    _KNOWN_BNS_VARIANTS: ClassVar[list[str]] = [
        "The Bharatiya Nyaya Sanhita",
        "Bharatiya Nyaya Sanhita",
        "Bhartiya Nyay Sanhita",
        "BHARATIYA NYAYA SANHITA",
        "BHARA TIY A NY A Y A SANHITA",
    ]

    def test_a_confirmed_bns_chunk_is_rejected_for_a_bnss_scoped_check_despite_shared_name_tokens(
        self,
    ) -> None:
        bns_chunk = RetrievedChunk(
            chunk_id="bns-36",
            text="36. Nothing is an offence...",
            score=0.65,
            metadata={
                "act_name": "Bharatiya Nyaya Sanhita",
                "section_number": "36",
                "source_document": "The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf",
            },
        )
        assert (
            _chunk_matches_named_act(
                bns_chunk,
                "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
                self._KNOWN_BNSS_VARIANTS,
            )
            is False
        )

    def test_a_confirmed_bnss_chunk_is_rejected_for_a_bns_scoped_check(self) -> None:
        bnss_chunk = RetrievedChunk(
            chunk_id="bnss-36",
            text="36. Every police officer while making an arrest...",
            score=0.65,
            metadata={
                "act_name": "THE BHARA TIY A NAGARIK SURAKSHA SANHITA",
                "section_number": "36",
                "source_document": "BNSS_2023_Official_Gazette.pdf",
            },
        )
        assert (
            _chunk_matches_named_act(
                bnss_chunk,
                "BHARA TIY A NY A Y A SANHITA",
                self._KNOWN_BNS_VARIANTS,
            )
            is False
        )

    def test_an_unlabeled_chunk_is_still_recovered_via_identity_tokens(self) -> None:
        # The OCR-mislabel/no-act-name recovery path this hardening must not
        # break -- mirrors `tests/test_wrong_act_hard_block.py`'s own
        # `test_filter_to_named_act_drops_only_confirmed_wrong_chunks`.
        unlabeled = RetrievedChunk(
            chunk_id="unlabeled-36",
            text="36. Every police officer...",
            score=0.5,
            metadata={
                "source_document": "Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf",
                "section_number": "36",
            },
        )
        assert (
            _chunk_matches_named_act(
                unlabeled,
                "Bharatiya Nagarik Suraksha Sanhita",
                self._KNOWN_BNSS_VARIANTS,
            )
            is True
        )

    def test_the_real_bns_and_bnss_act_name_variants_are_mutually_registered_but_distinct(
        self,
    ) -> None:
        # Guards the premise every test above depends on.
        assert _KNOWN_ACT_NAME_TO_KEY["bharatiya nyaya sanhita"] == "BNS"
        assert _KNOWN_ACT_NAME_TO_KEY["the bhara tiy a nagarik suraksha sanhita"] == "BNSS"


@requires_benchmark_env
class TestLiveRetrievalIntegration:
    """Live DB + embedding model. Exercises the real
    `LegalRetriever.retrieve()` end to end."""

    def test_every_required_phrasing_resolves_to_the_correct_act(self) -> None:
        from app.database.mongodb import mongodb
        from app.rag.retriever import LegalRetriever

        # BNS's own corpus `act_name` is a garbled, letter-spaced OCR variant
        # ("BHARA TIY A NY A Y A SANHITA") that does not contain "NYAYA" as a
        # contiguous substring -- "NAGARIK" (BNSS's distinguishing word,
        # present intact in both Acts' real variants) is the reliable signal
        # used throughout this file instead.
        cases = [
            ("Explain section 36 of BNSS", True),
            ("BNSS Section 36", True),
            ("Section 36 of the BNSS", True),
            ("Explain section 36 of BNS", False),
        ]

        async def _run() -> None:
            await mongodb.connect()
            try:
                retriever = LegalRetriever()
                for question, expect_nagarik in cases:
                    _, results = await retriever.retrieve(question, top_k=8)
                    assert results, f"{question!r}: no results at all"
                    for chunk in results:
                        act_name = str(chunk.metadata.get("act_name", "")).upper()
                        assert ("NAGARIK" in act_name) is expect_nagarik, (
                            f"{question!r}: expected 'NAGARIK' in act_name to be {expect_nagarik}, got "
                            f"{chunk.metadata.get('act_name')!r} (source={chunk.metadata.get('source_document')!r})"
                        )
            finally:
                await mongodb.close()

        asyncio.run(_run())

    def test_bns_then_bnss_in_the_same_session_does_not_leak_context(self) -> None:
        # The real live repro shape: asking BNS Section 36 first (which
        # populates the response/retrieval caches) must never contaminate a
        # follow-up BNSS Section 36 question, even within the same process.
        from app.database.mongodb import mongodb
        from app.rag.retriever import LegalRetriever

        async def _run() -> None:
            await mongodb.connect()
            try:
                retriever = LegalRetriever()
                _, bns_results = await retriever.retrieve("Explain Section 36 BNS", top_k=8)
                _, bnss_results = await retriever.retrieve("Explain section 36 of BNSS", top_k=8)
                assert bns_results, "BNS Section 36: no results"
                assert bnss_results, "BNSS Section 36: no results"
                for chunk in bns_results:
                    assert "NAGARIK" not in str(chunk.metadata.get("act_name", "")).upper()
                for chunk in bnss_results:
                    assert "NAGARIK" in str(chunk.metadata.get("act_name", "")).upper()
            finally:
                await mongodb.close()

        asyncio.run(_run())
