"""One-off repair: re-extract `The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf`
(the corpus's one real BNS bare-act document) through the standard
`IndexingPipeline`, now that `app/rag/chunker.py` and `app/rag/metadata.py`
recognise BNS's third real section-opening shape (a grammatically complete
sentence with neither a title-dash nor a "(1)" opener -- see those modules'
own comments for the live-reproduced Sections 20-27/29-36/38-42 gap this
closes).

Preserves:
- The original PDF file and its SHA-256 (unchanged bytes -> `quality_checker`
  recomputes the identical hash).
- Every governance/provenance field this document already carried (source_url,
  version_label, effective_from, document_key, section_overrides, the full
  `machine_verification` block) via the `jurisdiction_metadata` argument,
  which `IndexingPipeline.index_file` merges into `document.metadata` BEFORE
  chunking -- every chunk inherits it as its own template.
- `review_status="needs_review"` / `verification_status="unverified"` --
  EXPLICITLY, not by omission. This script never approves anything; the
  document must go through `scripts/kb_review_cli.py approve` afterwards,
  by a human, using the (unchanged) hash this script prints.

Uses the real `IndexingPipeline` (loader -> chunker -> metadata extractor ->
embeddings -> vector store), the exact same path every other KB document goes
through -- not a bespoke parallel re-extraction. Properly supersedes the
existing version through `document_versions` (confirmed live: this source
already has version-tracked history via `ingestion_source: admin_kb_upload`,
so `index_file` will find it as `previous` and version this as v4, not create
an orphaned duplicate).

    python scripts/kb_repair_bns_document.py            # dry run: prints the before snapshot and diffs only
    python scripts/kb_repair_bns_document.py --apply    # actually re-indexes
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

SOURCE_DOCUMENT = "The_Bhara_Tiy_A_Ny_A_Y_A_Sanhita_2023_5.pdf"
EXPECTED_HASH = "c9da896e7a16c481a46235789f74f545b7a9ed7f3a5c8049d0b1b9252c6731f4"
LOCAL_PATH = Path(__file__).resolve().parent.parent / "storage" / "knowledge_base" / SOURCE_DOCUMENT

# Everything document-wide this source already carried, that
# `MetadataExtractor.extract`/the loader do NOT re-derive on their own, and
# that must survive the re-index unchanged. `act_name`, `source_type`,
# `section_number`/`article_number`/`chapter`, and `legal_category`'s
# per-chunk override are deliberately left OUT -- those ARE re-derived fresh
# from the actual text by the extractor on every chunk, which is the whole
# point of this repair.
PRESERVED_DOCUMENT_METADATA: dict[str, object] = {
    "document_key": "bharatiya-nyaya-sanhita-2023",
    "issuing_level": "central",
    "applicability": "all_india",
    "jurisdiction_source_type": "bare_act",
    "source_url": "https://www.mha.gov.in/sites/default/files/2024-04/250883_english_01042024.pdf",
    "version_label": "Act 45 of 2023 (as enacted)",
    "effective_from": "2024-07-01",
    "metadata_provenance": "automated_official",
    "legal_category": "Criminal Law",
    "section_overrides": {"106": {"in_force": False}},
    # Explicit, not omitted: this script never approves. A human runs
    # `kb_review_cli.py approve` afterwards, once satisfied with the repair.
    "review_status": "needs_review",
    "verification_status": "unverified",
    "review_reasons": ["Metadata is unverified, not human-verified."],
    "verified_by": None,
    "last_verified_at": None,
    "machine_verification": {
        "official_url": "https://www.mha.gov.in/sites/default/files/2024-04/250883_english_01042024.pdf",
        "commencement_url": "https://www.mha.gov.in/sites/default/files/BhartiyaNyayaSanhita_24022024.pdf",
        "official_sha256": EXPECTED_HASH,
        "local_sha256": EXPECTED_HASH,
        "content_sha256": "2f4b851b00187c1393bab19faf330eaf3d2e105eb9cc8b1b79848076ee975dc7",
        "commencement_sha256": "dfcd5df23fb711f2996959b13ee6ff6bd32ed38be1e1f2d1c820cbba86e2a8c9",
        "policy_version": "official-exact-v1",
        "verified_at": "2026-09-28T05:39:47.208332+00:00",
        "identity_checks": [True, True, True],
        "applicability_checks": [True, True, True],
        "commencement_checks": [True, True, True],
        "exact_byte_match": True,
        "excluded_text_patterns": ["registered medical practitioner"],
    },
}

FOCUS_SECTIONS = [str(n) for n in range(20, 28)] + [str(n) for n in range(29, 37)] + [str(n) for n in range(38, 43)]


async def snapshot() -> dict[str, object]:
    coll = mongodb.db[EMBEDDINGS_METADATA]
    pipeline = [
        {"$match": {"metadata.source_document": SOURCE_DOCUMENT}},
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
    focus_present = sorted((set(row["sections"]) & set(FOCUS_SECTIONS)), key=lambda x: int(x.rstrip("ABC") or 0))
    row["focus_sections_present"] = focus_present
    row["focus_sections_missing"] = [s for s in FOCUS_SECTIONS if s not in row["sections"]]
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

        print("\n=== FOCUS SECTIONS (20-27, 29-36, 38-42) ===")
        print("present:", after.get("focus_sections_present"))
        print("still missing:", after.get("focus_sections_missing"))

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
