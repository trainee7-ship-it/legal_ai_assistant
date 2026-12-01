"""One-off repair: re-extract `The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023_6.pdf`
(the corpus's currently-*approved* BSA bare-act document) through the same
`IndexingPipeline` used for the BNS repair (`scripts/kb_repair_bns_document.py`),
now that `app/rag/chunker.py` and `app/rag/metadata.py` recognise BSA's own
real section-opening vocabulary.

Confirmed live (2026-09-29) before this script was written: of this document's
170 real sections, 90 previously fell through to `SECTION_LOOSE_RE` (the
last-resort, position-blind fallback) -- 4 of those 90 (sections 48/120/152/
161) were consequently mistagged with a NUMBER MENTIONED INSIDE their own body
text (a cross-reference, e.g. "...under section 64...") rather than their own
true number, and the rest were silently merged into a neighbouring chunk.
Separately, a real chunker/metadata-extractor space-requirement mismatch
(`\\.\\s+` vs `\\.\\s*`) meant title+dash sections with no space after the
number's period (this document has none) never got their own split boundary
either (confirmed: sections 76/77 were merged into one chunk). See
`app/rag/metadata.py`'s `SECTION_HEADING_GRAMMATICAL_OPENER_RE` comment and
`app/rag/chunker.py`'s `_split_on_legal_boundaries` comment for the full,
hand-verified fix and its source. This document's own Gazette running-header
artefact ("Sec. 1] THE GAZETTE OF INDIA EXTRAORDINARY <page>") is already
stripped at load time by `app/rag/loader.py`'s pre-existing
`_strip_gazette_running_headers` -- confirmed live via the real
`DocumentLoader`, this document has ZERO residual header-artefact chunks
after that strip; a raw `pypdf`-only simulation that bypasses the loader
reproduces 22 such artefacts, which is a testing-methodology trap, not a live
defect, and is not what this script (or `IndexingPipeline`) uses.

Preserves:
- The original PDF file and its SHA-256 (unchanged bytes -> `quality_checker`
  recomputes the identical hash).
- Every governance/provenance field this document already carried
  (source_url, version_label, effective_from, document_key, the full
  `machine_verification` block) via the `jurisdiction_metadata` argument,
  which `IndexingPipeline.index_file` merges into `document.metadata` BEFORE
  chunking -- every chunk inherits it as its own template.
- `review_status="needs_review"` / `verification_status="unverified"` --
  EXPLICITLY, not by omission, and explicitly OVERRIDING the document's
  CURRENT `review_status="approved"` -- Task 1 of this review pass requires
  this document to go back to `needs_review` precisely because its
  pre-repair section metadata was demonstrably wrong. This script never
  approves anything; a human runs `scripts/kb_review_cli.py approve`
  afterwards, using the (unchanged) hash this script prints.

    python scripts/kb_repair_bsa_document.py            # dry run: prints the before snapshot and diffs only
    python scripts/kb_repair_bsa_document.py --apply    # actually re-indexes
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logger import configure_logging  # noqa: E402
from app.database.mongodb import mongodb  # noqa: E402
from app.models.collections import EMBEDDINGS_METADATA  # noqa: E402
from app.rag.pipeline import IndexingPipeline  # noqa: E402

SOURCE_DOCUMENT = "The_Bhara_Tiy_A_Sakshy_A_Adhiniy_Am_2023_6.pdf"
EXPECTED_HASH = "13e2b6eb66add222c7262ccaa0b08d58e48ca22cdf0953f6541123ef039de239"
LOCAL_PATH = Path(__file__).resolve().parent.parent / "storage" / "knowledge_base" / SOURCE_DOCUMENT

# Everything document-wide this source already carried, that
# `MetadataExtractor.extract`/the loader do NOT re-derive on their own, and
# that must survive the re-index unchanged. `act_name`, `source_type`,
# `section_number`/`chapter`, and the per-chunk `legal_category` default are
# deliberately left mostly to the extractor -- except `legal_category`, kept
# fixed here at its own current value ("General Law", the extractor's own
# default for this Act -- there is no dedicated "Evidence Law" bucket in
# `MetadataExtractor._category`) so all 170 sections share ONE consistent
# category instead of drifting chunk-to-chunk on incidental keyword overlap
# (e.g. a chunk mentioning "police"/"bail" mid-illustration would otherwise
# get re-classified "Criminal Law" while its neighbours stay "General Law").
PRESERVED_DOCUMENT_METADATA: dict[str, object] = {
    "document_key": "bharatiya-sakshya-adhiniyam-2023",
    "issuing_level": "central",
    "applicability": "all_india",
    "jurisdiction_source_type": "bare_act",
    "source_url": "https://www.mha.gov.in/sites/default/files/2024-04/250882_english_01042024_0.pdf",
    "version_label": "Act 47 of 2023 (as enacted)",
    "effective_from": "2024-07-01",
    "metadata_provenance": "automated_official",
    "legal_category": "General Law",
    # Explicit, not omitted: this script never approves. A human runs
    # `kb_review_cli.py approve` afterwards, once satisfied with the repair.
    # This EXPLICITLY reverts the document's CURRENT `approved`/`verified`
    # status -- Task 1 of this review pass (move the demonstrably-mislabeled
    # approved document back to needs_review).
    "review_status": "needs_review",
    "verification_status": "unverified",
    "review_reasons": [
        "Section metadata repaired 2026-09-29 (BSA review pass, Task 1/2): "
        "previously-approved section_number tagging was demonstrably wrong "
        "for a majority of this Act's 170 sections (90 fell to a "
        "position-blind fallback match, 4 of those inherited an unrelated "
        "in-body cross-reference number). Needs fresh human review before "
        "re-approval.",
    ],
    "verified_by": None,
    "last_verified_at": None,
    "machine_verification": {
        "official_url": "https://www.mha.gov.in/sites/default/files/2024-04/250882_english_01042024_0.pdf",
        "commencement_url": "https://www.mha.gov.in/sites/default/files/BharatiyaSakshyaAdhiniyam_24022024.pdf",
        "official_sha256": EXPECTED_HASH,
        "local_sha256": EXPECTED_HASH,
        "content_sha256": "93e628938bfce317b04bc9ab8f7f32f9ab803491209bc8a7ba4909b699e544bc",
        "commencement_sha256": "fde9e9722eb4c01375525c2a30442903371913f4199b8cef1d031535d88228e7",
        "policy_version": "official-exact-v1",
        "verified_at": "2026-09-28T05:39:53.892227+00:00",
        "identity_checks": [True, True, True],
        "applicability_checks": [True, True],
        "commencement_checks": [True, True],
        "exact_byte_match": True,
        "excluded_text_patterns": [],
    },
}

FOCUS_SECTIONS = ["2", "22", "39", "61", "63", "104"]
ALL_SECTIONS = [str(n) for n in range(1, 171)]


async def snapshot() -> dict[str, object]:
    coll = mongodb.db[EMBEDDINGS_METADATA]
    pipeline = [
        {"$match": {"metadata.source_document": SOURCE_DOCUMENT, "metadata.document_status": "active"}},
        {"$group": {
            "_id": None,
            "chunk_count": {"$sum": 1},
            "sections": {"$addToSet": "$metadata.section_number"},
            "document_hash": {"$addToSet": "$metadata.document_hash"},
            "review_status": {"$addToSet": "$metadata.review_status"},
            "version_number": {"$addToSet": "$metadata.version_number"},
        }},
    ]
    rows = [row async for row in coll.aggregate(pipeline)]
    if not rows:
        return {"chunk_count": 0, "sections": [], "document_hash": [], "review_status": [], "version_number": []}
    row = rows[0]
    row.pop("_id", None)
    present = set(row["sections"])
    row["focus_sections_present"] = sorted((present & set(FOCUS_SECTIONS)), key=int)
    row["focus_sections_missing"] = [s for s in FOCUS_SECTIONS if s not in present]
    row["all_sections_present_count"] = len(present & set(ALL_SECTIONS))
    row["all_sections_missing"] = sorted((set(ALL_SECTIONS) - present), key=int)
    return row


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="Actually re-index (default is a dry run/report only).")
    args = parser.parse_args()

    configure_logging()
    await mongodb.connect()
    try:
        if not LOCAL_PATH.exists():
            print(f"Refusing: local file not found at {LOCAL_PATH}", file=sys.stderr)
            sys.exit(1)

        before = await snapshot()
        print("=== BEFORE ===")
        print(json.dumps(before, indent=2, default=str, ensure_ascii=False))

        if not args.apply:
            print("\nDry run only (pass --apply to actually re-index). Nothing was changed.")
            return

        pipeline = IndexingPipeline()
        document_id, source_document, chunks = await pipeline.index_file(
            LOCAL_PATH,
            jurisdiction_metadata=PRESERVED_DOCUMENT_METADATA,
        )
        print(f"\nRe-indexed: document_id={document_id} source_document={source_document} chunk_count={len(chunks)}")

        after = await snapshot()
        print("\n=== AFTER ===")
        print(json.dumps(after, indent=2, default=str, ensure_ascii=False))

        print("\n=== FOCUS SECTIONS (2, 22, 39, 61, 63, 104) ===")
        print("present:", after.get("focus_sections_present"))
        print("still missing:", after.get("focus_sections_missing"))
        print("\n=== ALL 170 SECTIONS ===")
        print("present:", after.get("all_sections_present_count"), "/ 170")
        print("still missing:", after.get("all_sections_missing"))

        if EXPECTED_HASH not in (after.get("document_hash") or []):
            print(
                f"\nWARNING: document_hash after re-index does not include the expected {EXPECTED_HASH}. "
                f"Got: {after.get('document_hash')}. The PDF file may have changed.",
                file=sys.stderr,
            )
        if after.get("review_status") != ["needs_review"]:
            print(
                f"\nWARNING: review_status after re-index is {after.get('review_status')!r}, expected "
                f"exactly ['needs_review']. This script does not approve -- investigate before approving.",
                file=sys.stderr,
            )
    finally:
        await mongodb.close()


if __name__ == "__main__":
    asyncio.run(main())
