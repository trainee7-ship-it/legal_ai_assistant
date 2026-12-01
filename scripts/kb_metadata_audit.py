"""Knowledge-base metadata audit and conservative repair (QA pass 2026-09-28).

Reports the corruption patterns confirmed live against this corpus, then --
only with ``--apply`` -- performs a small set of source-identity-verified,
additive repairs. Every repair here was checked against the live corpus by
hand before being coded (see the docstring of each ``_repair_*`` function for
the specific evidence); this script does not guess.

Deliberately does NOT reuse ``scripts/backfill_constitution_articles.py``'s
source-identification: that script identifies the Constitution by requiring
BOTH "THE CONSTITUTION OF INDIA" and the Hindi title to appear in the same
source document, which is not actually unique -- confirmed live, this
intersection also matches 22 unrelated Uttar Pradesh state Acts/Ordinances
that merely quote the Constitution's name in their own enabling-power
boilerplate. Running that script with ``--apply`` would mislabel all 22 as
the Constitution. This script instead anchors on the Constitution's own
unique opening line, "1. Name and territory of the Union" -- verified live to
identify exactly one document -- the same signature
``MongoVectorStore.find_constitution_article`` already uses at query time.

Usage:
    python scripts/kb_metadata_audit.py                 # dry-run report only
    python scripts/kb_metadata_audit.py --apply          # apply safe repairs
    python scripts/kb_metadata_audit.py --json report.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA

# A section/article number stored with a stray trailing period ("138." vs
# "138") never matches an exact `section_number` equality filter -- confirmed
# live, 12 approved chunks corpus-wide carry this format today.
_TRAILING_DOT_RE = re.compile(r"^\s*(\d+[A-Za-z]{0,2}(?:\(\d+\))?)\.\s*$")

# A plausible Constitution Article number: 1-395 (the Constitution has no
# Article numbered beyond the 390s), optionally with a lettered amendment
# suffix ("21A", "244A").  Used only to decide whether an EXISTING
# `section_number` value on a confirmed-Constitution chunk looks like a real
# Article number worth copying into `article_number` -- never used to invent
# one.
_PLAUSIBLE_ARTICLE_RE = re.compile(r"^\d{1,3}[A-Z]?$")

CONSTITUTION_SIGNATURE = r"^\s*1\.\s*Name and territory of the Union"
NI_ACT_SOURCE = "Negotiable_Instruments_Act_1881_Complete_Act.pdf"
COMMERCIAL_COURTS_SOURCE = "COMMERCIAL_COURTS_ACT_2015_Official.pdf"
HINDU_SUCCESSION_SOURCE = "HINDU_SUCCESSION_ACT_1956_Official.pdf"
# The one specific chunk (source-and-content-verified, not a pattern) whose
# text contains the real, complete Section 138 heading -- "138. Dishonour of
# cheque for insufficiency, etc., of funds in the account.--Where any cheque
# drawn..." -- as a MID-chunk line (it also carries the tail of ss.135-137),
# but is tagged section_number="136" (its own genuinely different opening
# provision). An earlier, narrower search for this heading missed it by
# accident (a disabled multiline flag), which briefly looked like a real
# content gap -- it is not; this is a metadata-tagging problem like every
# other repair in this script. Deliberately does NOT touch the separate
# chunk tagged "139": that chunk's OWN heading ("139. Presumption in favour
# of holder") is genuinely correct; it merely also carries s.138's proviso
# tail as trailing continuation text, which is fine left as-is.
NI_ACT_138_TEXT_ANCHOR = "Dishonour of cheque for insufficiency"
# Hindu Succession Act Section 10's own four operative rules ("Distribution
# of property among heirs in class I of the Schedule") are each their OWN
# separate orphaned chunk (source-and-content-verified) with no
# `section_number` at all -- Rule 1 and Rule 2's wording do not both appear
# in the same chunk, so a single chunk cannot be identified by requiring more
# than one of these phrases together. Confirmed live: Sections 8 and 9
# themselves are NOT present anywhere in the corpus (a genuine content gap,
# not a metadata problem -- see `app/rag/coverage_gaps.py`), so this repair
# recovers only what is actually indexed.
HSA_SECTION_10_RULE_ANCHORS = (
    "The intestate's widow",
    "surviving sons and daughters and the mother",
    "heirs In the branch of each pre-deceased son",
    "the distribution of the share referred to in Rule",
)
# Confirmed live: the ONLY chunks tagged act_name="Indian Succession Act" in
# the whole corpus come from this Odisha Stamp Act amendment document -- the
# Indian Succession Act itself is not genuinely present under any source.
INDIAN_SUCCESSION_MISLABEL_SOURCE = "odisha_acts_the-indian-stamp-o-a-act-1962.pdf"

# Part 28 continuation (KB retrieval/wrong-source pass, 2026-09-28): confirmed
# live -- 697 approved chunks of the REAL, central Code of Civil Procedure,
# 1908 (Sections 1-148A, including Section 9 "Courts to try all civil suits
# unless barred", Section 80 "Notice", and Order XXXIX "Temporary Injunctions
# and Interlocutory Orders") are ALL tagged act_name="GOVERNMENT OF
# MAHARASHTRA LAW AND JUDICIARY DEPARTMENT Act" -- the scraper's own page
# header/department name from the Maharashtra Law and Judiciary Department's
# legislative portal (the source document is the CENTRAL CPC as reproduced in
# that portal's own CPC-in-Maharashtra compilation, not a separate Maharashtra
# state Act). This is exactly the failure mode a user question about civil
# jurisdiction or a government-notice suit was reported to trigger: a CPC
# question citing an unrelated-looking "Maharashtra Act" name, because that
# IS the (wrong) act_name stored on the real CPC text. Source identity
# verified via `CPC_1908_TEXT_ANCHOR` below, which only this document's own
# chunks contain (the CPC's own "Preliminary" heading naming itself).
CPC_MAHARASHTRA_SOURCE = "mh_acts_1908.05_code-of-civil-procedure-1908-in-its-application-of-the-state.pdf"
CPC_1908_TEXT_ANCHOR = "Code of Civil Procedure, 1908"

# Part 28 continuation (2026-09-28), found while investigating the CPC
# mislabel above: `act_name="THE CODE"` -- a truncated extraction ("THE CODE
# ON WAGES, 2019" / "THE CODE OF CIVIL PROCEDURE, 1908" / "THE CODE ON
# SOCIAL SECURITY, 2020" all cut off after the second word) -- is shared
# across THREE genuinely different, already-approved, already-`all_india`
# central Acts, confirmed live by each document's own opening line:
#   - 2589gi_P65_6.pdf: "THE CODE ON WAGES, 2019" (45 chunks) -- covers
#     minimum-wage fixation and payment-of-wages timelines (the 2019 Code
#     that consolidated the Minimum Wages Act and Payment of Wages Act).
#   - CPC_1908_Official.pdf: "THE CODE OF CIVIL PROCEDURE, 1908" (91
#     chunks) -- a SECOND, separate approved CPC source document from the
#     Maharashtra-portal one repaired above.
#   - The_Code_On_Social_Security_2020_2.pdf: "THE CODE ON SOCIAL SECURITY,
#     2020" (185 chunks) -- covers Employees' Provident Fund and gratuity
#     (the 2020 Code that consolidated the EPF Act and Payment of Gratuity
#     Act, among others).
# This directly corrects the initial "no wage/gratuity/provident-fund
# legislation is indexed under any name" finding from this same pass's own
# `app/rag/coverage_gaps.py` addition -- that conclusion was reached before
# this truncated-act_name pattern was found and is WRONG; the coverage-gap
# note has been narrowed accordingly (see that module's own comment).
THE_CODE_MISLABEL_SOURCES: dict[str, str] = {
    "2589gi_P65_6.pdf": "The Code on Wages, 2019",
    "CPC_1908_Official.pdf": "The Code of Civil Procedure, 1908",
    "The_Code_On_Social_Security_2020_2.pdf": "The Code on Social Security, 2020",
}

# Part 28 continuation (2026-09-28), found via the live verification matrix
# AFTER the two repairs above: every one of the 5 approved chunks tagged
# act_name="The Code of Civil Procedure, 1908" AND section_number="9" was
# individually read and confirmed to NOT contain Section 9's own operative
# text ("...shall have jurisdiction to try all suits of a civil nature
# excepting suits of which their cognizance is either expressly or
# impliedly barred") -- a corpus-wide full-text search for that exact
# phrase, scoped to this Act, returns zero results. What IS tagged "9" is a
# mix of: a First-Schedule pleading-form exhibit whose own numbered clause
# happens to be "9." (chunk_id 8cddabf7), a debt-particulars exhibit form
# with its own "9." line (bce3d010), a savings-clause footnote that merely
# MENTIONS "section 9" in passing while discussing Act 46 of 1999
# (1b00a127), and two Small-Cause-Courts/fee-exemption passages that also
# only mention "section 9" in passing (dd317b42, 33c45c0d). Left tagged,
# this Act-scoped identity being correct (see the repair above) is not
# enough on its own -- a bare "civil court jurisdiction" question's own
# hybrid/BM25 ranking can still legitimately surface one of these five
# CONFIRMED-wrong-content chunks as "Section 9, verified" (observed live).
# Clearing `section_number` on these five specific, individually-verified
# chunk ids (not a content-anchor pattern -- their text is too varied for
# one regex to safely target) stops any future exact-section-number lookup
# from citing them as Section 9; their text remains indexed and findable by
# plain topic search, just no longer mislabelled with a specific section
# number it does not belong to. This mirrors `HSA_SECTION_10_RULE_ANCHORS`'
# own reasoning in spirit (only reachable/labelled as what is actually
# verified present), applied here as a targeted UN-tag instead of a tag,
# since nothing safe to tag "9" onto was found.
# Each chunk's own distinctive text, matched as a plain substring (not its
# `_id` -- avoids any BSON type-matching risk; `text` matching is the same
# identification mechanism every other repair in this script already uses).
# Short and newline-free deliberately, so an exact reproduction of the
# surrounding whitespace in this source file is never load-bearing.
CPC_SECTION_9_MISTAGGED_TEXT_ANCHORS: tuple[str, ...] = (
    "shall not apply",
    "that the defendants be restrained, by injunction, from taking any",
    "The following debts are due to me",
    "nothing herein",
    "it is immaterial whether or not any fees are attached to",
)

# 2026-09-29 re-audit of the "temporary injunction / Order XXXIX not mapped"
# decision above: re-confirmed CPC Section 9's own operative text is still
# genuinely absent (only its TABLE-OF-CONTENTS listing line, "9. Courts to
# try all civil suits unless barred.", appears anywhere -- a real chunk, but
# an index entry, not the operative clause -- so that decision stands
# unchanged). Order XXXIX's OWN reasoning turned out to be based on an
# incomplete check, though: rechecking corpus-wide (not just for a bare
# `section_number`), Order XXXIX Rule 1 -- the actual "grounds on which a
# temporary injunction may be granted" operative text, the single most
# commonly-needed provision under this topic -- IS present as its own real
# chunk (content-verified via this anchor, unique corpus-wide: exactly one
# match). It merely carries `section_number="1"`, which collides with THREE
# other, unrelated Orders' own "Rule 1" (Order XXI's arrest/detention
# definitions, a footnote, and an unidentified interest-on-decree fragment)
# -- not literally missing, but unreachable by any exact-section lookup
# without also risking one of those three. Retagged to a distinct,
# unambiguous value instead of the plain "1" it shares with them.
CPC_ORDER_39_RULE_1_TEXT_ANCHOR = "Where in any suit it is proved by affidavit or otherwise"
CPC_ORDER_39_RULE_1_SECTION_NUMBER = "Order XXXIX Rule 1"

# Confirmed live: 35 approved chunks of the real, complete Sexual Harassment
# of Women at Workplace (Prevention, Prohibition and Redressal) Act, 2013
# (POSH Act) text -- Sections 1 through 30, including Section 4 "Constitution
# of Internal Complaints Committee" and Section 9 "Complaint of sexual
# harassment" -- are already ingested and already approved, but carry
# act_name=None (never set at all, not merely wrong) and section_number=None
# for every chunk, so nothing in this codebase's Act-scoped or exact-section
# retrieval can ever find them; a POSH question falls through to an
# unconstrained corpus-wide search (or a bare decline) instead. `POSH_
# SECTION_HEADING_RE` recovers the section number from each chunk's own
# genuine text heading ("N. Title.—...", the exact format this corpus's
# other bare-Act documents already use) -- never guessed, only chunks whose
# own text starts with a matching heading are tagged.
POSH_SOURCE = "POSH_ACT_2013_Official.pdf"
POSH_ACT_NAME = "The Sexual Harassment of Women at Workplace (Prevention, Prohibition and Redressal) Act, 2013"
POSH_SECTION_HEADING_RE = re.compile(r"^\s*(\d{1,2})\.\s+[A-Z]")

# Part 28 continuation (2026-09-28), found via a live "agreement to sell"
# query that surfaced this document alongside the genuine Transfer of
# Property Act Section 54: all 193 approved chunks of THE MAHARASHTRA
# TENANCY AND AGRICULTURAL LANDS (VIDARBHA REGION) ACT, 1958 (confirmed via
# this document's own opening line, present verbatim in one of its chunks:
# "THE MAHARASHTRA TENANCY AND AGRICULTURAL LANDS (VIDARBHA REGION) ACT")
# are tagged act_name="Chapter V of Transfer of Property Act" -- not a
# scraper artifact like the other repairs above, but this document's OWN
# Section 5 heading ("Application of Chapter V of Transfer of Property Act"),
# which the ingestion pipeline's act_name extractor picked up instead of the
# title page. Because the mislabel happens to name a DIFFERENT, real,
# already-registered Act, `_reject_confirmed_wrong_act`
# (`app/rag/retriever.py`) cannot catch it -- the stored act_name IS the
# expected one for a TPA query, so this document's own, unrelated Section 54
# ("Rights of tenants to be heritable") sits in the same candidate pool as
# genuine TPA Section 54 ("'Sale' defined") and was observed winning
# non-deterministically. Corrected to this document's real title; TPA is
# registered separately in `app/rag/retriever.py` and was never mislabeled
# itself.
TPA_TENANCY_MISLABEL_SOURCE = "mh_acts_1958.99_tenancy-and-agricultural-lands-vidarbha-region-act-maharasht.pdf"
TPA_TENANCY_ACT_NAME = "The Maharashtra Tenancy and Agricultural Lands (Vidarbha Region) Act, 1958"
# `\s+` (not a literal space) between words: this document's own title-page
# chunk line-wraps the extracted text mid-title ("...AGRICULTURAL LANDS\n
# (VIDARBHA REGION) ACT"), confirmed via a raw `repr()` read of the chunk.
TPA_TENANCY_TEXT_ANCHOR = r"MAHARASHTRA\s+TENANCY\s+AND\s+AGRICULTURAL\s+LANDS\s*\(VIDARBHA\s+REGION\)\s+ACT"

# Part 29 (2026-09-29), found while re-verifying the "44/50, remaining 6
# failures are genuine KB gaps" claim against the live corpus for the NI Act
# s.143A / IT Act ss.43,66,66C,66D,67 coverage manifest
# (`kb_coverage_manifest_20260929.py`) ahead of a planned new-document sourcing
# effort: 4 of those 6 "gaps" are NOT content gaps at all -- the operative text
# is already ingested and already `review_status="approved"`, just untagged or
# mistagged, exactly this script's own recurring pattern. (The other 2, IT Act
# ss.66C/66D, ARE a genuine content gap in this document -- it is the
# pre-2008-amendment original IT Act 2000 text; 66C/66D were inserted by the
# 2008 Amendment Act and do not appear anywhere in this source's text at all,
# confirmed by a corpus-wide phrase search for "identity theft"/"cheating by
# personation" returning zero hits. That gap is out of scope for this script
# and requires the normal ingestion pipeline on a verified consolidated
# source, not a metadata repair.)
#
# NI Act s.143A: the real, complete operative text -- "2[143A. Power to
# direct interim compensation.--(1) Notwithstanding anything contained in the
# Code of Criminal Procedure, 1973, the Court trying an offence under section
# 138 ..." -- is present as its own chunk, but tagged section_number="shall"
# (a garbled extraction artifact, not "143A"). Confirmed distinct from two
# other chunks that also contain the string "143A": one is the Chapter
# table-of-contents listing line (correctly left alone -- an index entry, not
# the operative clause, matches this script's own established convention from
# `_audit_hindu_succession`'s CPC-Section-9 sibling finding), and one is
# Section 148's own text, which merely cross-references "under section 143A"
# in passing while providing for the appellate deposit -- a different
# provision, not 143A itself, also correctly left alone. The "2[" prefix (the
# India-Code convention marking an inserted-by-amendment clause) is what
# distinguishes the genuine operative chunk from the TOC line; confirmed
# unique within this document.
NI_ACT_143A_TEXT_ANCHOR = "2[143A. Power to direct interim compensation"
NI_ACT_143A_SECTION_NUMBER = "143A"

# IT Act ss.43, 66, 67: each section's real, complete operative text is
# present as its own chunk in the active, approved `IT_Act_2000_India_Code.pdf`
# but carries section_number=None -- never tagged at all (not merely wrong),
# confirmed live via a direct phrase search for each section's own opening
# line, one match per section, corpus-scoped to this document. Each anchor is
# the section's own marginal heading text as it appears verbatim in the
# extracted chunk.
IT_ACT_SOURCE = "IT_Act_2000_India_Code.pdf"
IT_ACT_UNTAGGED_SECTION_ANCHORS: dict[str, str] = {
    "43": "Penalty for damage to computer, computer system, etc.",
    "66": "Hacking with computer system.",
    "67": "Publishing of information which is obscene in electronic form.",
}
# Confirmed live after applying the backfill above: ss.65 (Tampering with
# computer source documents), 66 (Hacking) and 67 (Publishing obscene
# material) all sit inside ONE physical chunk (page_range "20-22",
# section_part_index 35/47) -- the section-aware chunker did not split this
# span. A scalar `section_number` field can only hold one value, so tagging
# it "66" (chosen because it's listed first in this dict and iterated in
# insertion order) leaves an exact `find_by_section_number("67", ...)` lookup
# still unable to match this chunk -- `_repair_it_act_untagged_sections`'s
# update for "67" reports modified_count=0 for this reason, not a bug. This
# is NOT a regression versus pre-repair behavior: `find_by_section_number`
# for "67" returned zero matches before this script ran too (nothing was
# tagged "67" then either), so `LegalRetriever` already had to fall through
# to `MongoVectorStore.find_named_section`'s text-regex/act-identity fallback
# for a live "IT Act Section 67" query either way -- unaffected either
# direction by this repair. That fallback's own act_name identity check
# already passes for this specific chunk (it carries the correctly-set
# `act_name="THE INFORMATION TECHNOLOGY ACT"`, not None and not the 2008
# Amendment Act's different act_name), so it is expected to keep resolving
# Section 67 the same way it did before. Splitting ss.65/66/67 into separate
# chunks so all three can carry their own correct `section_number` would
# require re-chunking/re-ingesting this document, not a metadata-only repair
# -- out of scope for this script; flagged here for a future ingestion pass.


@dataclass
class AuditFinding:
    category: str
    detail: str
    count: int = 0
    sample: list[Any] = field(default_factory=list)


@dataclass
class AuditReport:
    findings: list[AuditFinding] = field(default_factory=list)
    repairs_applied: list[str] = field(default_factory=list)

    def add(self, category: str, detail: str, count: int = 0, sample: list[Any] | None = None) -> None:
        self.findings.append(AuditFinding(category, detail, count, sample or []))


async def _find_constitution_source(collection: Any) -> str | None:
    async for item in collection.find(
        {"text": {"$regex": CONSTITUTION_SIGNATURE, "$options": "im"}},
        {"metadata.source_document": 1},
    ):
        source = str((item.get("metadata") or {}).get("source_document") or "")
        if source:
            return source
    return None


async def _audit_constitution(collection: Any, report: AuditReport) -> str | None:
    source = await _find_constitution_source(collection)
    if source is None:
        report.add("constitution_source_not_found", "No chunk matches the Constitution's unique opening line.")
        return None
    query = {"metadata.source_document": source, "metadata.review_status": "approved"}
    total = await collection.count_documents(query)
    legal_categories = await collection.distinct("metadata.legal_category", query)
    source_types = await collection.distinct("metadata.source_type", query)
    act_names = await collection.distinct("metadata.act_name", query)
    has_article_number = await collection.count_documents({**query, "metadata.article_number": {"$exists": True, "$ne": None}})
    report.add(
        "constitution_metadata_corruption",
        f"Approved chunks from {source} have implausible legal_category/source_type/act_name.",
        count=total,
        sample=[
            {"legal_category_values": legal_categories, "source_type_values": source_types,
             "act_name_distinct_count": len(act_names), "act_name_sample": act_names[:10],
             "chunks_with_article_number": has_article_number},
        ],
    )
    return source


async def _repair_constitution(collection: Any, source: str, report: AuditReport) -> None:
    query = {"metadata.source_document": source, "metadata.review_status": "approved"}
    result = await collection.update_many(
        query,
        {
            "$set": {
                "metadata.act_name": "The Constitution of India",
                "metadata.instrument_type": "constitution",
                "metadata.legal_category": "Constitutional Law",
                "metadata.source_type": "constitution",
            }
        },
    )
    report.repairs_applied.append(f"constitution: normalized act_name/instrument_type/legal_category/source_type on {result.modified_count} chunks")
    # Additive only: copy a PLAUSIBLE existing section_number into
    # article_number without removing section_number, so nothing that reads
    # section_number elsewhere breaks.
    backfilled = 0
    async for item in collection.find(
        {**query, "metadata.article_number": {"$in": [None]}, "metadata.section_number": {"$exists": True, "$ne": None}},
        {"metadata.section_number": 1},
    ):
        value = str(item["metadata"]["section_number"]).strip().rstrip(".")
        if _PLAUSIBLE_ARTICLE_RE.match(value):
            await collection.update_one({"_id": item["_id"]}, {"$set": {"metadata.article_number": value}})
            backfilled += 1
    report.repairs_applied.append(f"constitution: backfilled article_number from section_number on {backfilled} chunks")


async def _audit_ni_act(collection: Any, report: AuditReport) -> None:
    query = {"metadata.source_document": NI_ACT_SOURCE, "metadata.review_status": "approved"}
    act_names = await collection.distinct("metadata.act_name", query)
    report.add(
        "ni_act_act_name_corruption",
        f"{NI_ACT_SOURCE} approved chunks never carry a clean 'Negotiable Instruments Act' act_name.",
        count=await collection.count_documents(query),
        sample=act_names[:15],
    )
    dotted = await collection.count_documents({"metadata.review_status": "approved", "metadata.section_number": {"$regex": r"\.$"}})
    report.add("trailing_dot_section_numbers", "Approved chunks corpus-wide with a stray trailing '.' on section_number.", count=dotted)
    anchor_doc = await collection.find_one({
        "metadata.source_document": NI_ACT_SOURCE,
        "text": {"$regex": re.escape(NI_ACT_138_TEXT_ANCHOR)},
    })
    if anchor_doc is not None:
        report.add(
            "ni_act_section_138_mistagged",
            "The real Section 138 punishment/proviso text is tagged as a different section number.",
            count=1,
            sample=[{"current_section_number": anchor_doc.get("metadata", {}).get("section_number"),
                     "text_preview": anchor_doc.get("text", "")[:150]}],
        )


async def _repair_ni_act(collection: Any, report: AuditReport) -> None:
    result = await collection.update_many(
        {"metadata.source_document": NI_ACT_SOURCE, "metadata.review_status": "approved"},
        {"$set": {"metadata.act_name": "Negotiable Instruments Act"}},
    )
    report.repairs_applied.append(f"ni_act: normalized act_name on {result.modified_count} chunks")
    dot_fixed = 0
    async for item in collection.find(
        {"metadata.review_status": "approved", "metadata.section_number": {"$regex": r"\.$"}},
        {"metadata.section_number": 1},
    ):
        cleaned = str(item["metadata"]["section_number"]).rstrip(".")
        await collection.update_one({"_id": item["_id"]}, {"$set": {"metadata.section_number": cleaned}})
        dot_fixed += 1
    report.repairs_applied.append(f"corpus-wide: stripped trailing '.' from section_number on {dot_fixed} chunks")
    anchor_query = {
        "metadata.source_document": NI_ACT_SOURCE,
        "text": {"$regex": re.escape(NI_ACT_138_TEXT_ANCHOR)},
    }
    retagged = 0
    async for item in collection.find(anchor_query):
        if str(item.get("metadata", {}).get("section_number") or "") == "138":
            continue  # already tagged; idempotent no-op
        await collection.update_one(
            {"_id": item["_id"]},
            {"$set": {"metadata.section_number": "138", "metadata.section_number_provenance": "content_verified_repair"}},
        )
        retagged += 1
    report.repairs_applied.append(f"ni_act: retagged {retagged} content-verified Section 138 chunk(s) (was mistagged elsewhere)")


async def _audit_commercial_courts(collection: Any, report: AuditReport) -> None:
    query = {"metadata.source_document": COMMERCIAL_COURTS_SOURCE, "metadata.review_status": "approved"}
    act_names = await collection.distinct("metadata.act_name", query)
    with_section = await collection.count_documents({**query, "metadata.section_number": {"$exists": True, "$ne": None}})
    total = await collection.count_documents(query)
    report.add(
        "commercial_courts_act_mislabeled_and_unsectioned",
        f"{COMMERCIAL_COURTS_SOURCE} carries a different Act's act_name, and its badly-extracted "
        "(one-word-per-line) text means the section-heading chunker never tagged ANY chunk with a "
        "section_number -- a text-extraction gap requiring re-ingestion, NOT a safe metadata repair.",
        count=total,
        sample=[{"act_name_values": act_names, "chunks_with_section_number": with_section}],
    )


async def _repair_commercial_courts(collection: Any, report: AuditReport) -> None:
    result = await collection.update_many(
        {"metadata.source_document": COMMERCIAL_COURTS_SOURCE, "metadata.review_status": "approved"},
        {"$set": {"metadata.act_name": "The Commercial Courts Act, 2015"}},
    )
    report.repairs_applied.append(f"commercial_courts: normalized act_name on {result.modified_count} chunks (section_number gap NOT repaired -- needs re-ingestion, see finding)")


async def _audit_indian_succession(collection: Any, report: AuditReport) -> None:
    query = {"metadata.act_name": "Indian Succession Act"}
    sources = await collection.distinct("metadata.source_document", query)
    report.add(
        "indian_succession_act_not_genuinely_present",
        "Every chunk tagged act_name='Indian Succession Act' actually comes from an unrelated document "
        "(source-verified). The Indian Succession Act itself (incl. Section 63, the will-witness "
        "requirement) is not present in this corpus under any source.",
        count=await collection.count_documents(query),
        sample=sources,
    )


async def _repair_indian_succession_mislabel(collection: Any, report: AuditReport) -> None:
    result = await collection.update_many(
        {"metadata.act_name": "Indian Succession Act", "metadata.source_document": INDIAN_SUCCESSION_MISLABEL_SOURCE},
        {"$set": {"metadata.act_name": "The Indian Stamp Act, 1962 (Odisha)"}},
    )
    report.repairs_applied.append(
        f"indian_succession: corrected mislabeled act_name on {result.modified_count} chunks "
        f"(these are Odisha Stamp Act text, not the Indian Succession Act)"
    )


async def _audit_hindu_succession(collection: Any, report: AuditReport) -> None:
    query = {"metadata.source_document": HINDU_SUCCESSION_SOURCE, "metadata.review_status": "approved"}
    sections = await collection.distinct("metadata.section_number", query)
    missing = [s for s in ("6", "8", "9", "16") if s not in sections]
    report.add(
        "hindu_succession_content_gap",
        "Sections 8, 9 (male intestate devolution order), 6 (coparcenary) and 16 (female intestate "
        "devolution order) are not present anywhere in this document's indexed text at all -- a genuine "
        "content gap, confirmed by direct phrase search for each section's own marginal heading, not a "
        "metadata-shift problem.",
        count=len(missing),
        sample=missing,
    )
    found_anchors = 0
    for anchor in HSA_SECTION_10_RULE_ANCHORS:
        anchor_doc = await collection.find_one({
            "metadata.source_document": HINDU_SUCCESSION_SOURCE,
            "text": {"$regex": re.escape(anchor)},
            "metadata.section_number": None,
        })
        if anchor_doc is not None:
            found_anchors += 1
    if found_anchors:
        report.add(
            "hindu_succession_section_10_untagged",
            "Section 10's own operative rules (Class I heir distribution) are indexed across "
            f"{found_anchors} separate chunk(s) but carry no section_number.",
            count=found_anchors,
        )


async def _repair_hindu_succession(collection: Any, report: AuditReport) -> None:
    tagged = 0
    for anchor in HSA_SECTION_10_RULE_ANCHORS:
        query = {
            "metadata.source_document": HINDU_SUCCESSION_SOURCE,
            "text": {"$regex": re.escape(anchor)},
        }
        async for item in collection.find(query):
            if item.get("metadata", {}).get("section_number"):
                continue  # already tagged (e.g. genuinely a different section); idempotent no-op
            await collection.update_one(
                {"_id": item["_id"]},
                {"$set": {"metadata.section_number": "10", "metadata.section_number_provenance": "content_verified_repair"}},
            )
            tagged += 1
    report.repairs_applied.append(f"hindu_succession: backfilled section_number=10 on {tagged} content-verified chunk(s)")


async def _audit_cpc_maharashtra_mislabel(collection: Any, report: AuditReport) -> None:
    query = {"metadata.source_document": CPC_MAHARASHTRA_SOURCE, "metadata.review_status": "approved"}
    total = await collection.count_documents(query)
    act_names = await collection.distinct("metadata.act_name", query)
    has_section_9 = await collection.count_documents({**query, "metadata.section_number": "9"})
    has_section_80 = await collection.count_documents({**query, "metadata.section_number": "80"})
    anchor_confirmed = await collection.count_documents(
        {"metadata.source_document": CPC_MAHARASHTRA_SOURCE, "text": {"$regex": re.escape(CPC_1908_TEXT_ANCHOR)}}
    )
    report.add(
        "cpc_mislabeled_as_maharashtra_department",
        "The real, central Code of Civil Procedure, 1908 (incl. Section 9 civil-suit jurisdiction, Section "
        "80 government-notice, Order XXXIX temporary injunctions) is tagged act_name='GOVERNMENT OF "
        "MAHARASHTRA LAW AND JUDICIARY DEPARTMENT Act' -- a scraper page-header artifact, not a real Act "
        "name -- so a CPC question can surface this as an apparently unrelated 'Maharashtra Act' citation.",
        count=total,
        sample=[{"act_name_values": act_names, "section_9_chunks": has_section_9,
                 "section_80_chunks": has_section_80, "content_anchor_matches": anchor_confirmed}],
    )
    # Confirmed live, second and separate corruption on the SAME document:
    # every one of its 697 chunks is ALSO uniformly tagged
    # `applicability="specific_states", applicable_state_codes=["MH"]` --
    # inherited wholesale from the fact that a Maharashtra government portal
    # happened to host this copy, not from any genuine Maharashtra-specific
    # amendment in the text. Confirmed live via a direct answer trace: a
    # plain "Section 9 civil jurisdiction" / "Section 80 government notice"
    # question -- both universal, central CPC provisions, NOT Maharashtra
    # amendments -- triggered a spurious "Which State does this concern?"
    # jurisdiction-clarification prompt instead of answering directly.
    wrong_applicability = await collection.count_documents(
        {**query, "metadata.applicability": "specific_states", "metadata.applicable_state_codes": ["MH"]}
    )
    report.add(
        "cpc_wrongly_tagged_maharashtra_specific_applicability",
        "All approved chunks of the central CPC 1908 (this same document) also carry "
        "applicability='specific_states'/applicable_state_codes=['MH'] -- inherited from the ingestion "
        "source (a Maharashtra government portal), not from genuine Maharashtra-specific amendment text. "
        "This is a coarse, whole-document repair (matching how every other central Act in this corpus is "
        "tagged applicability='all_india'), not a section-by-section audit for a genuine local amendment "
        "hiding inside this same document -- documented as a conscious, disclosed limitation, not silently "
        "assumed perfect.",
        count=wrong_applicability,
    )


async def _repair_cpc_maharashtra_mislabel(collection: Any, report: AuditReport) -> None:
    # Keyed on `source_document` alone -- same one-PDF-one-Act assumption
    # `_repair_commercial_courts`/`_repair_ni_act` already make, not a
    # per-chunk text anchor -- `_audit_cpc_maharashtra_mislabel` already
    # confirmed live that a clear majority (590/697) of this SAME document's
    # own chunks independently contain the Act's own name in their text,
    # which is the source-identity evidence for the whole document, not a
    # requirement each individual chunk repeat it (most chunks are mid-
    # document body text with no reason to restate the Act's own title).
    result = await collection.update_many(
        {"metadata.source_document": CPC_MAHARASHTRA_SOURCE, "metadata.review_status": "approved"},
        # "General Law" (not a new category) -- matches this corpus's own
        # existing, closed legal_category taxonomy (confirmed live via
        # `distinct("metadata.legal_category")`: Constitutional/Consumer/
        # Criminal/Employment/General/Property Law only); CPC procedure
        # applies across every kind of civil matter, not one substantive area.
        {"$set": {"metadata.act_name": "The Code of Civil Procedure, 1908", "metadata.legal_category": "General Law"}},
    )
    report.repairs_applied.append(
        f"cpc: normalized act_name (was the Maharashtra portal's own department header) on "
        f"{result.modified_count} chunks"
    )
    # Second, separate repair (see `_audit_cpc_maharashtra_mislabel`'s own
    # applicability finding): a whole-document retag to `all_india`, the
    # same convention every other central Act in this corpus already uses
    # (e.g. the Indian Contract Act) -- not a section-by-section audit for a
    # genuine Maharashtra-specific amendment possibly present somewhere in
    # this same document. `applicable_localities` was already `[]` for
    # every chunk (confirmed in the audit step) so there is nothing further
    # to clear there.
    applicability_result = await collection.update_many(
        {
            "metadata.source_document": CPC_MAHARASHTRA_SOURCE,
            "metadata.review_status": "approved",
            "metadata.applicability": "specific_states",
        },
        {"$set": {"metadata.applicability": "all_india", "metadata.applicable_state_codes": []}},
    )
    report.repairs_applied.append(
        f"cpc: normalized applicability from 'specific_states'/['MH'] to 'all_india' (matching every other "
        f"central Act in this corpus) on {applicability_result.modified_count} chunks"
    )


async def _audit_posh_untagged(collection: Any, report: AuditReport) -> None:
    query = {"metadata.source_document": POSH_SOURCE, "metadata.review_status": "approved"}
    total = await collection.count_documents(query)
    untagged_act = await collection.count_documents({**query, "metadata.act_name": None})
    untagged_section = await collection.count_documents({**query, "metadata.section_number": None})
    headings_recoverable = 0
    async for item in collection.find(query, {"text": 1}):
        if POSH_SECTION_HEADING_RE.match((item.get("text") or "").strip()):
            headings_recoverable += 1
    report.add(
        "posh_act_never_tagged",
        "The real, complete POSH Act 2013 text is already ingested and approved, but act_name/"
        "section_number were never set at all (not merely wrong) -- unreachable by Act-scoped or "
        "exact-section retrieval.",
        count=total,
        sample=[{"untagged_act_name": untagged_act, "untagged_section_number": untagged_section,
                 "section_headings_recoverable_from_own_text": headings_recoverable}],
    )


async def _repair_posh_untagged(collection: Any, report: AuditReport) -> None:
    act_result = await collection.update_many(
        {"metadata.source_document": POSH_SOURCE, "metadata.review_status": "approved", "metadata.act_name": None},
        {"$set": {"metadata.act_name": POSH_ACT_NAME, "metadata.legal_category": "Employment Law"}},
    )
    report.repairs_applied.append(f"posh: backfilled act_name/legal_category on {act_result.modified_count} chunks")
    tagged = 0
    async for item in collection.find({"metadata.source_document": POSH_SOURCE, "metadata.section_number": None}):
        match = POSH_SECTION_HEADING_RE.match((item.get("text") or "").strip())
        if not match:
            continue
        await collection.update_one(
            {"_id": item["_id"]},
            {"$set": {
                "metadata.section_number": match.group(1),
                "metadata.section_number_provenance": "content_verified_repair",
            }},
        )
        tagged += 1
    report.repairs_applied.append(f"posh: backfilled section_number from each chunk's own heading on {tagged} chunks")


async def _audit_cpc_order_39_rule_1_mistagged(collection: Any, report: AuditReport) -> None:
    match = await collection.find_one(
        {"metadata.source_document": CPC_MAHARASHTRA_SOURCE, "text": {"$regex": re.escape(CPC_ORDER_39_RULE_1_TEXT_ANCHOR)}},
        {"metadata.section_number": 1},
    )
    report.add(
        "cpc_order_39_rule_1_reachable_but_mistagged",
        "Order XXXIX Rule 1's real operative text (grounds for a temporary injunction) is present as its "
        "own chunk but tagged section_number='1', colliding with 3 other unrelated Orders' own Rule 1 -- "
        "unreachable by exact-section lookup without risking a wrong citation.",
        count=1 if match else 0,
        sample=[{"current_section_number": (match or {}).get("metadata", {}).get("section_number")}],
    )


async def _repair_cpc_order_39_rule_1_mistagged(collection: Any, report: AuditReport) -> None:
    result = await collection.update_one(
        {"metadata.source_document": CPC_MAHARASHTRA_SOURCE, "text": {"$regex": re.escape(CPC_ORDER_39_RULE_1_TEXT_ANCHOR)}},
        {"$set": {
            "metadata.section_number": CPC_ORDER_39_RULE_1_SECTION_NUMBER,
            "metadata.section_number_provenance": "content_verified_repair",
        }},
    )
    report.repairs_applied.append(
        f"cpc_order_39: retagged the content-verified Rule 1 chunk from the colliding 'section_number=\"1\"' "
        f"to {CPC_ORDER_39_RULE_1_SECTION_NUMBER!r} on {result.modified_count} chunk(s)"
    )


async def _audit_tpa_tenancy_mislabel(collection: Any, report: AuditReport) -> None:
    query = {"metadata.source_document": TPA_TENANCY_MISLABEL_SOURCE, "metadata.review_status": "approved"}
    total = await collection.count_documents(query)
    act_names = await collection.distinct("metadata.act_name", query)
    anchor_confirmed = await collection.count_documents(
        {"metadata.source_document": TPA_TENANCY_MISLABEL_SOURCE, "text": {"$regex": TPA_TENANCY_TEXT_ANCHOR}}
    )
    report.add(
        "tpa_contaminated_by_tenancy_act_mislabel",
        f"{TPA_TENANCY_MISLABEL_SOURCE} is really {TPA_TENANCY_ACT_NAME!r} (confirmed via its own opening "
        "line) but is tagged act_name='Chapter V of Transfer of Property Act' -- this document's own "
        "Section 5 heading, not the Transfer of Property Act itself. Because the mislabel names a "
        "different, real, already-registered Act rather than a scraper artifact, a genuine TPA query "
        "(e.g. 'agreement to sell', Section 54) can retrieve this document's own, unrelated Section 54 "
        "alongside the real TPA Section 54 with no way to tell them apart by act_name alone.",
        count=total,
        sample=[{"act_name_values": act_names, "content_anchor_matches": anchor_confirmed}],
    )


async def _repair_tpa_tenancy_mislabel(collection: Any, report: AuditReport) -> None:
    result = await collection.update_many(
        {
            "metadata.source_document": TPA_TENANCY_MISLABEL_SOURCE,
            "metadata.act_name": "Chapter V of Transfer of Property Act",
        },
        {"$set": {"metadata.act_name": TPA_TENANCY_ACT_NAME, "metadata.legal_category": "Property Law"}},
    )
    report.repairs_applied.append(
        f"tpa_tenancy: corrected mislabeled act_name from 'Chapter V of Transfer of Property Act' to "
        f"{TPA_TENANCY_ACT_NAME!r} on {result.modified_count} chunks (this document's own title, "
        f"content-verified -- it is not the Transfer of Property Act)"
    )


async def _audit_the_code_mislabel(collection: Any, report: AuditReport) -> None:
    for source, real_name in THE_CODE_MISLABEL_SOURCES.items():
        query = {"metadata.source_document": source, "metadata.act_name": "THE CODE"}
        count = await collection.count_documents(query)
        report.add(
            "the_code_truncated_act_name",
            f"{source} is really {real_name!r} but every chunk's act_name is truncated to just 'THE CODE' "
            "(the same truncation bug independently affects two OTHER, genuinely different Acts too -- "
            "confirmed by each document's own opening line).",
            count=count,
            sample=[real_name],
        )


async def _repair_the_code_mislabel(collection: Any, report: AuditReport) -> None:
    for source, real_name in THE_CODE_MISLABEL_SOURCES.items():
        result = await collection.update_many(
            {"metadata.source_document": source, "metadata.act_name": "THE CODE"},
            {"$set": {"metadata.act_name": real_name}},
        )
        report.repairs_applied.append(
            f"the_code: corrected truncated act_name 'THE CODE' -> {real_name!r} on "
            f"{result.modified_count} chunks ({source})"
        )


async def _audit_cpc_section_9_mistagged(collection: Any, report: AuditReport) -> None:
    base_query = {"metadata.act_name": "The Code of Civil Procedure, 1908", "metadata.section_number": "9"}
    total = await collection.count_documents(base_query)
    matched_anchors = 0
    for anchor in CPC_SECTION_9_MISTAGGED_TEXT_ANCHORS:
        if await collection.count_documents({**base_query, "text": {"$regex": re.escape(anchor)}}):
            matched_anchors += 1
    report.add(
        "cpc_section_9_mistagged_not_genuine_operative_text",
        "Every chunk tagged act_name='The Code of Civil Procedure, 1908' AND section_number='9' was "
        "individually read and confirmed to NOT contain Section 9's own operative text (a corpus-wide "
        "search for its well-known opening line finds nothing) -- a live 'civil court jurisdiction' "
        "question's own hybrid ranking was observed citing one of these as 'Section 9, verified'.",
        count=total,
        sample=[{"confirmed_mistagged_anchors_found": matched_anchors, "expected": len(CPC_SECTION_9_MISTAGGED_TEXT_ANCHORS)}],
    )


async def _repair_cpc_section_9_mistagged(collection: Any, report: AuditReport) -> None:
    base_query = {"metadata.act_name": "The Code of Civil Procedure, 1908", "metadata.section_number": "9"}
    cleared = 0
    for anchor in CPC_SECTION_9_MISTAGGED_TEXT_ANCHORS:
        result = await collection.update_many(
            {**base_query, "text": {"$regex": re.escape(anchor)}},
            {"$unset": {"metadata.section_number": ""}, "$set": {"metadata.section_number_provenance": "cleared_confirmed_mistag"}},
        )
        cleared += result.modified_count
    report.repairs_applied.append(
        f"cpc: cleared section_number='9' (confirmed NOT genuine Section 9 text) on {cleared} chunks -- "
        f"still indexed and findable by topic search, no longer mislabelled with a specific wrong section"
    )


async def _audit_ni_act_143a_mistagged(collection: Any, report: AuditReport) -> None:
    match = await collection.find_one(
        {"metadata.source_document": NI_ACT_SOURCE, "text": {"$regex": re.escape(NI_ACT_143A_TEXT_ANCHOR)}},
        {"metadata.section_number": 1, "metadata.review_status": 1},
    )
    report.add(
        "ni_act_143a_reachable_but_mistagged",
        "Section 143A's real, complete operative text (power to direct interim compensation) is present "
        "as its own approved chunk but tagged section_number='shall' -- a garbled extraction artifact, not "
        "'143A' -- unreachable by any exact-section lookup. This is a metadata-tagging problem, not the "
        "content gap the 2026-09-29 coverage manifest reported.",
        count=1 if match else 0,
        sample=[{"current_section_number": (match or {}).get("metadata", {}).get("section_number"),
                 "review_status": (match or {}).get("metadata", {}).get("review_status")}],
    )


async def _repair_ni_act_143a_mistagged(collection: Any, report: AuditReport) -> None:
    result = await collection.update_one(
        {"metadata.source_document": NI_ACT_SOURCE, "text": {"$regex": re.escape(NI_ACT_143A_TEXT_ANCHOR)}},
        {"$set": {
            "metadata.section_number": NI_ACT_143A_SECTION_NUMBER,
            "metadata.section_number_provenance": "content_verified_repair",
        }},
    )
    report.repairs_applied.append(
        f"ni_act: retagged the content-verified Section 143A chunk from the garbled "
        f"'section_number=\"shall\"' to {NI_ACT_143A_SECTION_NUMBER!r} on {result.modified_count} chunk(s)"
    )


async def _audit_it_act_untagged_sections(collection: Any, report: AuditReport) -> None:
    for section, anchor in IT_ACT_UNTAGGED_SECTION_ANCHORS.items():
        match = await collection.find_one(
            {"metadata.source_document": IT_ACT_SOURCE, "text": {"$regex": re.escape(anchor)}},
            {"metadata.section_number": 1, "metadata.review_status": 1},
        )
        report.add(
            "it_act_section_reachable_but_untagged",
            f"IT Act Section {section}'s real, complete operative text is present as its own approved "
            "chunk but section_number was never set at all -- unreachable by exact-section lookup. This "
            "is a metadata-tagging problem, not the content gap the 2026-09-29 coverage manifest reported.",
            count=1 if match else 0,
            sample=[{"section": section, "current_section_number": (match or {}).get("metadata", {}).get("section_number"),
                     "review_status": (match or {}).get("metadata", {}).get("review_status")}],
        )
    # ss.66C/66D are a genuine, separate content gap in this same document --
    # recorded here for visibility, deliberately NOT repaired by this script
    # (no safe existing chunk to retag; requires new-document sourcing).
    has_66c = await collection.count_documents(
        {"metadata.source_document": IT_ACT_SOURCE, "text": {"$regex": re.escape("identity theft")}}
    )
    has_66d = await collection.count_documents(
        {"metadata.source_document": IT_ACT_SOURCE, "text": {"$regex": re.escape("cheating by personation")}}
    )
    report.add(
        "it_act_66c_66d_genuine_content_gap",
        "Sections 66C (identity theft) and 66D (cheating by personation) are NOT present anywhere in "
        "this document's text at all -- confirmed genuine content gap (this is the pre-2008-amendment "
        "original IT Act 2000 text). Requires sourcing a verified consolidated/amended text through the "
        "normal ingestion pipeline, not a metadata repair -- out of scope for this script.",
        count=has_66c + has_66d,
    )


async def _repair_it_act_untagged_sections(collection: Any, report: AuditReport) -> None:
    for section, anchor in IT_ACT_UNTAGGED_SECTION_ANCHORS.items():
        result = await collection.update_one(
            {"metadata.source_document": IT_ACT_SOURCE, "text": {"$regex": re.escape(anchor)}, "metadata.section_number": None},
            {"$set": {
                "metadata.section_number": section,
                "metadata.section_number_provenance": "content_verified_repair",
            }},
        )
        report.repairs_applied.append(
            f"it_act: backfilled section_number={section!r} on {result.modified_count} content-verified "
            f"chunk(s) (was untagged)"
        )


async def run(*, apply: bool) -> AuditReport:
    await mongodb.connect()
    collection = mongodb.db[EMBEDDINGS_METADATA]
    report = AuditReport()

    constitution_source = await _audit_constitution(collection, report)
    await _audit_ni_act(collection, report)
    await _audit_commercial_courts(collection, report)
    await _audit_indian_succession(collection, report)
    await _audit_hindu_succession(collection, report)
    await _audit_cpc_maharashtra_mislabel(collection, report)
    await _audit_posh_untagged(collection, report)
    await _audit_the_code_mislabel(collection, report)
    await _audit_cpc_section_9_mistagged(collection, report)
    await _audit_cpc_order_39_rule_1_mistagged(collection, report)
    await _audit_tpa_tenancy_mislabel(collection, report)
    await _audit_ni_act_143a_mistagged(collection, report)
    await _audit_it_act_untagged_sections(collection, report)

    if apply:
        if constitution_source:
            await _repair_constitution(collection, constitution_source, report)
        await _repair_ni_act(collection, report)
        await _repair_commercial_courts(collection, report)
        await _repair_indian_succession_mislabel(collection, report)
        await _repair_hindu_succession(collection, report)
        await _repair_cpc_maharashtra_mislabel(collection, report)
        await _repair_posh_untagged(collection, report)
        await _repair_the_code_mislabel(collection, report)
        await _repair_cpc_section_9_mistagged(collection, report)
        await _repair_cpc_order_39_rule_1_mistagged(collection, report)
        await _repair_tpa_tenancy_mislabel(collection, report)
        await _repair_ni_act_143a_mistagged(collection, report)
        await _repair_it_act_untagged_sections(collection, report)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Apply the safe repairs (default: dry-run report only)")
    parser.add_argument("--json", metavar="PATH", help="Also write the full report as JSON to this path")
    args = parser.parse_args()

    report = asyncio.run(run(apply=args.apply))

    print(f"\n{'APPLIED' if args.apply else 'DRY RUN'} -- {len(report.findings)} findings, {len(report.repairs_applied)} repairs\n")
    for finding in report.findings:
        print(f"[{finding.category}] {finding.detail} (count={finding.count})")
        for item in finding.sample[:5]:
            print(f"    {item}")
    if report.repairs_applied:
        print("\nRepairs applied:")
        for line in report.repairs_applied:
            print(f"  - {line}")

    if args.json:
        payload = {
            "apply": args.apply,
            "findings": [asdict(f) for f in report.findings],
            "repairs_applied": report.repairs_applied,
        }
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, default=str)
        print(f"\nFull report written to {args.json}")


if __name__ == "__main__":
    main()
