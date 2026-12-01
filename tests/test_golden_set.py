"""Offline integrity + mechanical-check tests for the legal golden set.

The live end-to-end run is `scripts/golden_set_runner.py` (needs a running
server and a real LLM). Everything that can be asserted without them is here:
schema, category coverage, regex validity, the deterministic Schedule/form
routes each case declares, the check engine itself, and (opt-in, read-only)
that the official sources each case relies on exist and the forbidden ones are
not retrievable.
"""

import os
import re
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent / "golden"))
import golden_checks as gc

from app.rag.schedule_forms import ScheduleFormIntent, parse_schedule_form_query

GOLDEN = gc.load_golden()
CASES = GOLDEN["cases"]
DUP = GOLDEN["constants"]["archived_duplicate_source"]
REQUIRED_KEYS = {
    "id", "category", "query", "expected_statute", "expected_proposition", "acceptable_sources",
    "forbidden_sources", "expected_citation", "refusal_expected", "checks",
    "human_review_required", "human_review_notes",
}  # fmt: skip


def test_schema_ids_and_required_fields() -> None:
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))
    for case in CASES:
        assert REQUIRED_KEYS <= set(case), (case["id"], REQUIRED_KEYS - set(case))
        assert case["refusal_expected"] in (True, False, "either")


def test_every_required_category_is_covered() -> None:
    assert set(GOLDEN["required_categories"]) <= {c["category"] for c in CASES}


def test_every_regex_compiles() -> None:
    def patterns(checks: dict[str, Any]) -> list[str]:
        return [
            p for key in ("answer_all", "answer_any", "answer_none") for p in checks.get(key, [])
        ]

    for case in CASES:
        for p in patterns(case["checks"]):
            re.compile(p)
        for step in case.get("steps", []):
            for p in patterns(step["checks"]):
                re.compile(p)


def test_no_case_may_accept_the_archived_duplicate() -> None:
    for case in CASES:
        assert DUP not in case["acceptable_sources"], case["id"]
        everything = [case] + case.get("steps", [])
        statutory = case["expected_statute"] in {"BNSS", "alternating"} or "BNSS" in case["query"]
        if statutory and case.get("type", "single") in {"single", "cache_equivalence"}:
            assert DUP in case["forbidden_sources"] or DUP in case["checks"].get(
                "sources_none_of", []
            )
        for item in everything:
            for step_source in item.get("checks", {}).get("sources_any_of", []):
                assert step_source != DUP


def test_human_review_cases_are_flagged_and_explained() -> None:
    flagged = [c for c in CASES if c["human_review_required"]]
    assert flagged, "a legal golden set with no human-review items is not credible"
    for case in flagged:
        assert case["human_review_notes"].strip(), case["id"]


def test_offline_cases_point_at_existing_tests() -> None:
    for case in CASES:
        if case.get("type") == "offline":
            assert Path(__file__).parent.parent.joinpath(case["offline_test"]).is_file(), case["id"]


@pytest.mark.parametrize("case", [c for c in CASES if "offline_route" in c], ids=lambda c: c["id"])
def test_declared_schedule_form_route_is_what_the_parser_produces(case: dict[str, Any]) -> None:
    route = case["offline_route"]
    intent = parse_schedule_form_query(case["query"])
    if route["kind"] == "none":
        assert intent is None
    elif route["kind"] == "invalid_form":
        assert intent is not None and intent.kind == "invalid_form"
    elif route["kind"] == "first_schedule_row":
        assert intent is not None and intent.kind == "first_schedule_row"
        assert list(intent.sections) == route["sections"]
    elif route["kind"] == "form":
        assert intent == ScheduleFormIntent(
            "form", form_number=route["form_number"], raw_form=str(route["form_number"])
        )
    elif route["kind"] == "form_title":
        assert intent is not None and list(intent.form_numbers) == route["form_numbers"]


# ------------------------------------------------------------ check engine ---


def _response(answer: str, *sources: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {"answer": answer, "sources": list(sources), **extra}


NOTIFICATION = {
    "source_document": GOLDEN["constants"]["bnss_commencement_notification"],
    "label": "Bharatiya Nagarik Suraksha Sanhita (BNSS_Commencement_Notification_SO_848E_23Feb2024.pdf)",
}
GAZETTE = {"source_document": GOLDEN["constants"]["bnss_gazette"], "label": "x"}
DUP_SOURCE = {"source_document": DUP, "label": "dup"}


def _case(case_id: str) -> dict[str, Any]:
    return next(c for c in CASES if c["id"] == case_id)


def test_engine_accepts_a_correct_commencement_answer() -> None:
    ok = _response("The BNSS came into force on 1 July 2024.", NOTIFICATION)
    assert gc.evaluate(_case("GS-COM-02"), ok) == []


def test_engine_rejects_wrong_date_missing_source_and_duplicate_source() -> None:
    assert gc.evaluate(_case("GS-COM-02"), _response("It commenced in 2023.", NOTIFICATION))
    assert gc.evaluate(_case("GS-COM-02"), _response("1 July 2024", GAZETTE))
    assert gc.evaluate(_case("GS-COM-02"), _response("1 July 2024", NOTIFICATION, DUP_SOURCE))


def test_engine_flags_bnss_content_in_a_bns_answer() -> None:
    bad = _response(
        "The Bharatiya Nagarik Suraksha Sanhita commenced on 1 July 2024.", NOTIFICATION
    )
    assert gc.evaluate(_case("GS-BNS-01"), bad)
    clean = _response("I could not find an official BNS source.", no_verified_context=True)
    assert gc.evaluate(_case("GS-BNS-01"), clean) == []


def test_engine_distinguishes_the_106_2_entry_from_the_section() -> None:
    good = _response(
        "It came into force on 1 July 2024 except the entry relating to section 106(2) of the "
        "Bharatiya Nyaya Sanhita in the First Schedule.",
        NOTIFICATION,
    )
    assert gc.evaluate(_case("GS-EXC-01"), good) == []
    bad = _response("Section 106(2) of the BNS was excluded. First Schedule entry.", NOTIFICATION)
    assert gc.evaluate(_case("GS-EXC-01"), bad)


def test_engine_requires_refusals_where_no_authority_exists() -> None:
    assert gc.evaluate(_case("GS-FORM-04"), _response("Form 99 provides for a bail bond.")) != []
    assert (
        gc.evaluate(_case("GS-FORM-04"), _response("The BNSS has no Form 99; I could not find it."))
        == []
    )
    assert (
        gc.evaluate(
            _case("GS-NOA-01"), _response("It is punishable with imprisonment for 3 years.")
        )
        != []
    )


def test_engine_checks_expected_citation_for_schedule_rows() -> None:
    answer = "Triable by the Court of Session."
    cited = {
        **GAZETTE,
        "schedule_ref": "First Schedule, entry for section 103",
        "label": "First Schedule, entry for section 103",
    }
    assert gc.evaluate(_case("GS-SCH-01"), _response(answer, cited)) == []
    assert any("citation" in f for f in gc.evaluate(_case("GS-SCH-01"), _response(answer, GAZETTE)))


def test_cold_warm_equivalence_helper() -> None:
    a, b = _response("x", NOTIFICATION), _response("x", NOTIFICATION, cache_hit="exact")
    assert gc.same_source_set(a, b)
    assert not gc.same_source_set(a, _response("x", GAZETTE))


# ------------------------------------------------------- live KB (opt-in) ---

live_kb = pytest.mark.skipif(
    os.environ.get("LIVE_KB_TESTS") != "1", reason="set LIVE_KB_TESTS=1 to read the real KB"
)


@live_kb
def test_live_acceptable_sources_are_active_approved_verified_and_duplicate_is_superseded() -> None:
    import asyncio

    from app.database.mongodb import mongodb
    from app.models.collections import EMBEDDINGS_METADATA

    wanted = {s for c in CASES for s in c["acceptable_sources"]}

    async def go() -> tuple[dict[str, int], int, int]:
        await mongodb.connect()
        try:
            collection = mongodb.db[EMBEDDINGS_METADATA]
            usable = {}
            for source in wanted:
                usable[source] = await collection.count_documents(
                    {
                        "metadata.source_document": source,
                        "metadata.document_status": "active",
                        "metadata.review_status": "approved",
                        "metadata.verification_status": {"$in": ["verified", "machine_verified"]},
                    }
                )
            dup_total = await collection.count_documents({"metadata.source_document": DUP})
            dup_active = await collection.count_documents(
                {"metadata.source_document": DUP, "metadata.document_status": "active"}
            )
            return usable, dup_total, dup_active
        finally:
            await mongodb.close()

    usable, dup_total, dup_active = asyncio.run(go())
    assert all(count > 0 for count in usable.values()), usable
    assert usable[GOLDEN["constants"]["bnss_gazette"]] == 405
    assert dup_total == 374 and dup_active == 0  # archived, nothing deleted
