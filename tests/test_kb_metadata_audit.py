"""Regression tests for the NI Act s.143A / IT Act ss.43,66,67 metadata
repairs in `scripts/kb_metadata_audit.py` (Part 29, 2026-09-29).

These four repairs are content-verified backfills onto chunks that were
already `review_status="approved"` before this script ever ran -- they must
never touch review_status, document_hash, or any other already-verified
field, must be idempotent, must never mutate a chunk outside the exact
source_document + content-anchor they were verified against, and must never
"repair" a different Act's own same-numbered section (e.g. some other Act's
own Section 43/66/67/143A).
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from typing import Any

import pytest

from scripts.kb_metadata_audit import (
    IT_ACT_SOURCE,
    IT_ACT_UNTAGGED_SECTION_ANCHORS,
    NI_ACT_143A_SECTION_NUMBER,
    NI_ACT_SOURCE,
    AuditReport,
    _audit_it_act_untagged_sections,
    _audit_ni_act_143a_mistagged,
    _repair_it_act_untagged_sections,
    _repair_ni_act_143a_mistagged,
)


@dataclass
class _UpdateResult:
    modified_count: int


@dataclass
class _Doc:
    _id: str
    metadata: dict[str, Any]
    text: str

    def as_mongo(self) -> dict[str, Any]:
        return {"_id": self._id, "metadata": dict(self.metadata), "text": self.text}


@dataclass
class _FakeCollection:
    """Enough of the Motor/PyMongo async collection surface for the four
    NI/IT repair functions: `find_one`, `update_one`, `count_documents`,
    each supporting exact `metadata.<field>` equality (including matching a
    literal `None` against a field that is either absent or explicitly
    `None`, mirroring real MongoDB `{"field": null}` semantics) and a
    `text: {"$regex": ...}` substring/pattern search.
    """

    docs: list[_Doc] = field(default_factory=list)
    update_one_calls: list[dict[str, Any]] = field(default_factory=list)

    def _matches(self, doc: _Doc, query: dict[str, Any]) -> bool:
        for key, condition in query.items():
            if key == "text":
                pattern = condition["$regex"]
                if not re.search(pattern, doc.text):
                    return False
            elif key.startswith("metadata."):
                field_name = key.removeprefix("metadata.")
                actual = doc.metadata.get(field_name)
                if isinstance(condition, dict) and "$exists" in condition:
                    if bool(field_name in doc.metadata) != condition["$exists"]:
                        return False
                elif actual != condition:
                    return False
            else:  # pragma: no cover - unused by these four functions
                raise AssertionError(f"unsupported query key in fake collection: {key}")
        return True

    async def find_one(
        self, query: dict[str, Any], _projection: dict[str, Any] | None = None
    ) -> dict[str, Any] | None:
        for doc in self.docs:
            if self._matches(doc, query):
                return doc.as_mongo()
        return None

    async def count_documents(self, query: dict[str, Any]) -> int:
        return sum(1 for doc in self.docs if self._matches(doc, query))

    async def update_one(self, query: dict[str, Any], update: dict[str, Any]) -> _UpdateResult:
        self.update_one_calls.append({"query": query, "update": update})
        for doc in self.docs:
            if not self._matches(doc, query):
                continue
            # Mirrors real MongoDB: `matched_count` is 1 as soon as the query
            # matches, but `modified_count` is 0 if applying $set/$unset would
            # not actually change any field value -- a same-value `$set` (the
            # idempotent-rerun case) is a no-op, not a "modification".
            changed = False
            for field_key, value in update.get("$set", {}).items():
                name = field_key.removeprefix("metadata.")
                if doc.metadata.get(name) != value:
                    doc.metadata[name] = value
                    changed = True
            for field_key in update.get("$unset", {}):
                name = field_key.removeprefix("metadata.")
                if name in doc.metadata:
                    doc.metadata.pop(name)
                    changed = True
            return _UpdateResult(modified_count=1 if changed else 0)
        return _UpdateResult(modified_count=0)


def _ni_act_143a_chunk(section_number: str = "shall") -> _Doc:
    return _Doc(
        "ni-143a",
        {
            "source_document": NI_ACT_SOURCE,
            "review_status": "approved",
            "document_hash": "fcdc5f55" + "0" * 56,
            "act_name": "Negotiable Instruments Act",
            "section_number": section_number,
        },
        "the manner provided by the said Code.\n"
        "2[143A. Power to direct interim compensation. –(1) Notwithstanding anything contained "
        "in the Code of Criminal Procedure, 1973, the Court trying an offence under section 138 may "
        "order the drawer of the cheque to pay interim compensation to the complainant—",
    )


def _ni_act_143a_toc_chunk() -> _Doc:
    """The Chapter table-of-contents listing line -- contains "143A. Power to
    direct interim compensation." too, but WITHOUT the "2[" amendment-insertion
    marker, so it must never be mistaken for the operative chunk."""
    return _Doc(
        "ni-toc",
        {"source_document": NI_ACT_SOURCE, "review_status": "approved", "section_number": "138"},
        "power to try cases summarily. 143A. Power to direct interim compensation. "
        "144. Mode of service of summons.",
    )


def _ni_act_s148_chunk() -> _Doc:
    """Section 148 merely cross-references "under section 143A" in passing
    while providing for the appellate deposit -- a different provision, must
    stay untouched."""
    return _Doc(
        "ni-148",
        {"source_document": NI_ACT_SOURCE, "review_status": "approved", "section_number": "138"},
        "the amount required to be deposited by the appellant under section 143A. (2) The amount "
        "referred to in sub-section (1) shall be deposited within sixty days from the date of the order.",
    )


def _other_act_143a_chunk() -> _Doc:
    """A different, unrelated document that happens to also carry a
    section_number="shall" garbled tag -- must never be touched by the
    NI-Act-scoped repair."""
    return _Doc(
        "other-shall",
        {
            "source_document": "SOME_OTHER_ACT.pdf",
            "review_status": "approved",
            "section_number": "shall",
        },
        "2[143A. Power to direct interim compensation. –(1) Notwithstanding anything...",
    )


def _it_act_chunk(section: str, anchor: str, section_number: Any = None) -> _Doc:
    return _Doc(
        f"it-{section}",
        {
            "source_document": IT_ACT_SOURCE,
            "review_status": "approved",
            "document_hash": "48399d92" + "0" * 56,
            "act_name": "THE INFORMATION TECHNOLOGY ACT",
            "section_number": section_number,
        },
        f"CHAPTER IX\nPENALTIES\n{section}.  {anchor}\nOperative text of section {section} follows.",
    )


def _other_act_same_number_chunk(section: str, anchor: str) -> _Doc:
    """A different Act's own same-numbered, untagged section -- must never
    be swept in by the IT-Act-scoped repair."""
    return _Doc(
        f"other-{section}",
        {
            "source_document": "SOME_OTHER_ACT.pdf",
            "review_status": "approved",
            "section_number": None,
        },
        f"{section}.  {anchor}\nSome unrelated Act's own provision.",
    )


def _run(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- NI Act s.143A


def test_ni_act_143a_audit_finds_the_mistagged_chunk():
    coll = _FakeCollection(
        docs=[_ni_act_143a_chunk(), _ni_act_143a_toc_chunk(), _ni_act_s148_chunk()]
    )
    report = AuditReport()
    _run(_audit_ni_act_143a_mistagged(coll, report))
    finding = next(
        f for f in report.findings if f.category == "ni_act_143a_reachable_but_mistagged"
    )
    assert finding.count == 1
    assert finding.sample[0]["current_section_number"] == "shall"


def test_ni_act_143a_repair_retags_only_the_operative_chunk():
    coll = _FakeCollection(
        docs=[_ni_act_143a_chunk(), _ni_act_143a_toc_chunk(), _ni_act_s148_chunk()]
    )
    report = AuditReport()
    _run(_repair_ni_act_143a_mistagged(coll, report))

    by_id = {doc._id: doc for doc in coll.docs}
    assert by_id["ni-143a"].metadata["section_number"] == NI_ACT_143A_SECTION_NUMBER
    assert by_id["ni-143a"].metadata["section_number_provenance"] == "content_verified_repair"
    # The TOC line and the Section 148 cross-reference must be untouched.
    assert by_id["ni-toc"].metadata["section_number"] == "138"
    assert "section_number_provenance" not in by_id["ni-toc"].metadata
    assert by_id["ni-148"].metadata["section_number"] == "138"
    assert "section_number_provenance" not in by_id["ni-148"].metadata


def test_ni_act_143a_repair_preserves_review_status_and_hash():
    coll = _FakeCollection(docs=[_ni_act_143a_chunk()])
    _run(_repair_ni_act_143a_mistagged(coll, AuditReport()))
    doc = coll.docs[0]
    assert doc.metadata["review_status"] == "approved"
    assert doc.metadata["document_hash"] == "fcdc5f55" + "0" * 56
    assert doc.metadata["act_name"] == "Negotiable Instruments Act"


def test_ni_act_143a_repair_is_idempotent():
    coll = _FakeCollection(docs=[_ni_act_143a_chunk()])
    _run(_repair_ni_act_143a_mistagged(coll, AuditReport()))
    first_pass_metadata = dict(coll.docs[0].metadata)

    second_report = AuditReport()
    _run(_repair_ni_act_143a_mistagged(coll, second_report))
    assert coll.docs[0].metadata == first_pass_metadata
    assert "on 1 chunk(s)" not in second_report.repairs_applied[0]
    assert "on 0 chunk(s)" in second_report.repairs_applied[0]


def test_ni_act_143a_repair_scoped_to_exact_source_document():
    coll = _FakeCollection(docs=[_ni_act_143a_chunk(), _other_act_143a_chunk()])
    _run(_repair_ni_act_143a_mistagged(coll, AuditReport()))
    by_id = {doc._id: doc for doc in coll.docs}
    assert by_id["ni-143a"].metadata["section_number"] == "143A"
    # A different document's own garbled "shall" tag is not this repair's business.
    assert by_id["other-shall"].metadata["section_number"] == "shall"


def test_ni_act_143a_audit_and_repair_no_op_when_already_correct():
    coll = _FakeCollection(docs=[_ni_act_143a_chunk(section_number="143A")])
    report = AuditReport()
    _run(_audit_ni_act_143a_mistagged(coll, report))
    finding = next(
        f for f in report.findings if f.category == "ni_act_143a_reachable_but_mistagged"
    )
    assert finding.sample[0]["current_section_number"] == "143A"
    _run(_repair_ni_act_143a_mistagged(coll, report))
    assert coll.docs[0].metadata["section_number"] == "143A"


# --------------------------------------------------------------------------- IT Act ss.43/66/67


@pytest.mark.parametrize("section", sorted(IT_ACT_UNTAGGED_SECTION_ANCHORS))
def test_it_act_section_audit_finds_the_untagged_chunk(section):
    anchor = IT_ACT_UNTAGGED_SECTION_ANCHORS[section]
    coll = _FakeCollection(docs=[_it_act_chunk(section, anchor)])
    report = AuditReport()
    _run(_audit_it_act_untagged_sections(coll, report))
    findings = [f for f in report.findings if f.category == "it_act_section_reachable_but_untagged"]
    target = next(f for f in findings if f.sample[0]["section"] == section)
    assert target.count == 1
    assert target.sample[0]["current_section_number"] is None


@pytest.mark.parametrize("section", sorted(IT_ACT_UNTAGGED_SECTION_ANCHORS))
def test_it_act_section_repair_backfills_only_that_chunk(section):
    anchor = IT_ACT_UNTAGGED_SECTION_ANCHORS[section]
    other_sections = [s for s in IT_ACT_UNTAGGED_SECTION_ANCHORS if s != section]
    docs = [_it_act_chunk(section, anchor)]
    docs += [_it_act_chunk(s, IT_ACT_UNTAGGED_SECTION_ANCHORS[s]) for s in other_sections]
    coll = _FakeCollection(docs=docs)
    _run(_repair_it_act_untagged_sections(coll, AuditReport()))
    by_id = {doc._id: doc for doc in coll.docs}
    assert by_id[f"it-{section}"].metadata["section_number"] == section
    assert by_id[f"it-{section}"].metadata["section_number_provenance"] == "content_verified_repair"


def test_it_act_repair_backfills_all_three_sections_independently():
    docs = [
        _it_act_chunk(s, IT_ACT_UNTAGGED_SECTION_ANCHORS[s])
        for s in IT_ACT_UNTAGGED_SECTION_ANCHORS
    ]
    coll = _FakeCollection(docs=docs)
    _run(_repair_it_act_untagged_sections(coll, AuditReport()))
    tagged = {doc.metadata["section_number"] for doc in coll.docs}
    assert tagged == set(IT_ACT_UNTAGGED_SECTION_ANCHORS)


def test_it_act_repair_does_not_overwrite_a_chunk_already_tagged_a_different_section():
    """Mirrors the real corpus finding: ss.66 and 67 share one physical
    chunk. Once that chunk is tagged "66" by an earlier pass in the same
    run, the "67" backfill must report zero modifications rather than
    stealing the tag back -- never a silent overwrite either way."""
    shared_anchor_66 = IT_ACT_UNTAGGED_SECTION_ANCHORS["66"]
    shared_anchor_67 = IT_ACT_UNTAGGED_SECTION_ANCHORS["67"]
    shared_chunk = _Doc(
        "it-66-67-shared",
        {
            "source_document": IT_ACT_SOURCE,
            "review_status": "approved",
            "act_name": "THE INFORMATION TECHNOLOGY ACT",
            "section_number": None,
        },
        f"65.  Tampering.\n...\n66.  {shared_anchor_66}\n...\n67.  {shared_anchor_67}\n...",
    )
    coll = _FakeCollection(docs=[shared_chunk])
    report = AuditReport()
    _run(_repair_it_act_untagged_sections(coll, report))
    # Whichever ran first (dict insertion order: 43, 66, 67) claims it; the
    # other finds section_number no longer None and reports 0 modified.
    assert coll.docs[0].metadata["section_number"] == "66"
    modified_counts = [
        int(re.search(r"on (\d+) content-verified", line).group(1))
        for line in report.repairs_applied
        if "it_act: backfilled" in line
    ]
    assert modified_counts == [0, 1, 0]  # 43: no match, 66: claimed, 67: already taken


def test_it_act_repair_preserves_review_status_and_hash():
    coll = _FakeCollection(docs=[_it_act_chunk("43", IT_ACT_UNTAGGED_SECTION_ANCHORS["43"])])
    _run(_repair_it_act_untagged_sections(coll, AuditReport()))
    doc = coll.docs[0]
    assert doc.metadata["review_status"] == "approved"
    assert doc.metadata["document_hash"] == "48399d92" + "0" * 56
    assert doc.metadata["act_name"] == "THE INFORMATION TECHNOLOGY ACT"


def test_it_act_repair_is_idempotent():
    coll = _FakeCollection(docs=[_it_act_chunk("43", IT_ACT_UNTAGGED_SECTION_ANCHORS["43"])])
    _run(_repair_it_act_untagged_sections(coll, AuditReport()))
    first_pass = dict(coll.docs[0].metadata)
    second_report = AuditReport()
    _run(_repair_it_act_untagged_sections(coll, second_report))
    assert coll.docs[0].metadata == first_pass
    assert all("on 0 content-verified" in line for line in second_report.repairs_applied)


def test_it_act_repair_scoped_to_exact_source_document():
    section = "43"
    anchor = IT_ACT_UNTAGGED_SECTION_ANCHORS[section]
    coll = _FakeCollection(
        docs=[_it_act_chunk(section, anchor), _other_act_same_number_chunk(section, anchor)]
    )
    _run(_repair_it_act_untagged_sections(coll, AuditReport()))
    by_id = {doc._id: doc for doc in coll.docs}
    assert by_id[f"it-{section}"].metadata["section_number"] == section
    # A different Act's own untagged Section 43 is not this repair's business.
    assert by_id[f"other-{section}"].metadata["section_number"] is None


def test_it_act_66c_66d_reported_as_genuine_gap_not_repaired():
    coll = _FakeCollection(
        docs=[
            _it_act_chunk(s, IT_ACT_UNTAGGED_SECTION_ANCHORS[s])
            for s in IT_ACT_UNTAGGED_SECTION_ANCHORS
        ]
    )
    report = AuditReport()
    _run(_audit_it_act_untagged_sections(coll, report))
    gap_finding = next(
        f for f in report.findings if f.category == "it_act_66c_66d_genuine_content_gap"
    )
    assert gap_finding.count == 0  # no "identity theft"/"cheating by personation" text present
