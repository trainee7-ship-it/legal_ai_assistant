"""2026-10-07 live QA follow-ups: section-parser robustness and legacy-code
crosswalk routing.

* "BNSS s.187 explained" / "BNSS section 187 explained" / "BNSS Section No. 187"
  were refused because the strict citation shapes did not allow ``s.`` or
  ``No.`` and the explanatory fallback did not know "explained".
* "Section 420 equivalent in BNS" was read as BNS Section 420 (which does not
  exist) instead of "the BNS counterpart of the legacy Section 420".
"""

from __future__ import annotations

import asyncio

import pytest

from app.intent.detector import (
    SECTION_CITATION_INTENTS,
    IntentDetector,
    parse_section_lookup,
    parse_section_lookup_act,
)
from app.intent.legal_crosswalk import (
    crosswalk_unavailable_message,
    parse_legal_crosswalk,
)


class TestSectionParserHandlesNaturalPhrasing:
    @pytest.mark.parametrize(
        "query",
        [
            "BNSS 187",
            "BNSS Section 187",
            "BNSS section 187 explained",
            "Explain BNSS Section 187",
            "BNSS s.187",
            "BNSS s.187 explained",
            "What is BNSS 187?",
            "Explain section 187 of BNSS",
            "BNSS Section No. 187",
            "BNSS Sec 187",
        ],
    )
    def test_every_phrasing_resolves_to_bnss_187(self, query: str) -> None:
        assert parse_section_lookup(query) == "187"
        assert parse_section_lookup_act(query) == "BNSS"

    @pytest.mark.parametrize(
        "query",
        [
            "BNSS 18abc7",
            "BNSS section xyz",
            "BNSS section 18abc7",
            "BNSS 18abc7 explained",
            "I paid 187 rupees to the BNSS office yesterday",
        ],
    )
    def test_malformed_numbers_never_become_a_section(self, query: str) -> None:
        assert parse_section_lookup(query) is None

    def test_lettered_sections_keep_their_suffix(self) -> None:
        assert parse_section_lookup("Section 143A of NI Act explained") == "143A"

    def test_parser_is_generic_across_acts(self) -> None:
        assert parse_section_lookup("BNS section 318 explained") == "318"
        assert parse_section_lookup_act("BNS section 318 explained") == "BNS"
        assert parse_section_lookup("BSA s.63 explained") == "63"


class TestCrosswalkIsNotALiteralLookup:
    @pytest.mark.parametrize(
        "query",
        [
            "What is Section 420 equivalent in BNS for cheating?",
            "Section 420 equivalent in BNS",
            "IPC 420 equivalent in BNS",
            "What replaced Section 420 of IPC in BNS?",
            "IPC 420 ab BNS ki kaunsi dhara hai?",
        ],
    )
    def test_verified_ipc_mapping_resolves_to_the_bns_provision(self, query: str) -> None:
        request = parse_legal_crosswalk(query)
        assert request is not None
        assert (request.legacy_code, request.legacy_section, request.target_act) == (
            "IPC",
            "420",
            "BNS",
        )
        assert request.target_section == "318"
        assert parse_section_lookup(query) == "318"
        assert parse_section_lookup_act(query) == "BNS"
        assert asyncio.run(IntentDetector().detect(query, "english")).intent == "LEGAL_CROSSWALK"

    def test_the_legacy_code_is_reported_as_assumed_only_when_not_named(self) -> None:
        assumed = parse_legal_crosswalk("Section 420 equivalent in BNS")
        named = parse_legal_crosswalk("IPC 420 equivalent in BNS")
        assert assumed is not None and assumed.legacy_code_assumed
        assert named is not None and not named.legacy_code_assumed

    @pytest.mark.parametrize(
        ("query", "legacy_code", "target"),
        [
            ("IPC 498A equivalent in BNS", "IPC", "BNS"),
            ("Section 41 CrPC equivalent in BNSS", "CrPC", "BNSS"),
        ],
    )
    def test_an_unmapped_section_is_recognised_but_resolves_to_nothing(
        self, query: str, legacy_code: str, target: str
    ) -> None:
        request = parse_legal_crosswalk(query)
        assert request is not None
        assert (request.legacy_code, request.target_act) == (legacy_code, target)
        assert request.target_section is None
        # Never fall back to looking the legacy number up in the current code.
        assert parse_section_lookup(query) is None
        assert parse_section_lookup_act(query) is None
        assert asyncio.run(IntentDetector().detect(query, "english")).intent == "LEGAL_CROSSWALK"

    @pytest.mark.parametrize(
        "query",
        [
            "What is BNS Section 420?",
            "Explain BNS Section 318",
            "Section 318 of BNS",
            "BNS 318 equivalent in IPC",  # reverse direction: number belongs to BNS
            "IPC 420",
            "Section 420 IPC",
        ],
    )
    def test_ordinary_citations_are_not_crosswalk_requests(self, query: str) -> None:
        assert parse_legal_crosswalk(query) is None

    def test_a_literal_bns_420_is_still_a_literal_lookup(self) -> None:
        assert parse_section_lookup("What is BNS Section 420?") == "420"
        assert asyncio.run(IntentDetector().detect("BNS 420", "english")).intent == "SECTION_LOOKUP"

    def test_crosswalk_intent_gets_every_exact_citation_safeguard(self) -> None:
        assert {"SECTION_LOOKUP", "LEGAL_CROSSWALK"} <= SECTION_CITATION_INTENTS


class TestCrosswalkUnavailableMessage:
    def test_declines_to_guess_and_names_what_was_assumed(self) -> None:
        request = parse_legal_crosswalk("Section 41 equivalent in BNSS")
        assert request is not None
        message = crosswalk_unavailable_message(request, "english")
        assert "won't guess" in message
        assert "CrPC Section 41" in message
        assert "assumed" in message

    def test_curated_mapping_is_offered_only_as_an_unverified_lead(self) -> None:
        request = parse_legal_crosswalk("IPC 498A equivalent in BNS")
        assert request is not None
        message = crosswalk_unavailable_message(
            request, "english", curated=("BNS", "85", "Cruelty by husband or relative.")
        )
        assert "not verified against the knowledge base" in message
        assert "BNS Section 85" in message

    def test_hinglish_variant(self) -> None:
        request = parse_legal_crosswalk("IPC 498A equivalent in BNS")
        assert request is not None
        assert "andaza nahi" in crosswalk_unavailable_message(request, "hinglish")
