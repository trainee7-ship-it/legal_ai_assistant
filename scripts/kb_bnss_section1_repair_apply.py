"""Restore the quarantined BNSS Gazette section-1 chunk (metadata/status only).

Evidence (see the task report): the chunk's legal text from "CHAPTER I" onward is
verbatim identical to the Gazette PDF, and the only garbled part is the Gazette's own
legacy-font Hindi front matter, which the PDF embeds as mojibake. Nothing in the text
is rewritten. The repair brings the chunk to the state of the 404 other approved
Gazette chunks: `review_status="approved"`, `review_reasons=[]`.

Compare-and-set on the exact expected state; a backup is written first.

    python scripts/kb_bnss_section1_repair_apply.py                 # check only
    python scripts/kb_bnss_section1_repair_apply.py --execute
    python scripts/kb_bnss_section1_repair_apply.py --rollback BACKUP.json --execute
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import UTC, datetime
from typing import Any

from pymongo import MongoClient

from app.core.config import settings
from app.models.collections import EMBEDDINGS_METADATA

CHUNK_ID = "463125d7-385f-4c8c-808f-69cf89499255"
DOCUMENT_ID = "e296ae62-92d8-483f-a579-2aa8520bf56b"
SOURCE = "BNSS_2023_Official_Gazette.pdf"
REASON = (
    "corrupted_text_extraction: bilingual gazette header font mis-decoded to mojibake, "
    "quarantined 2026-10-05 QA pass"
)


def expected_filter() -> dict[str, Any]:
    return {
        "_id": CHUNK_ID,
        "document_id": DOCUMENT_ID,
        "metadata.source_document": SOURCE,
        "metadata.review_status": "needs_review",
        "metadata.review_reasons": [REASON],
        "metadata.document_status": "active",
        "metadata.verification_status": "verified",
        "metadata.section_number": "1",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--rollback")
    args = parser.parse_args()
    collection = MongoClient(settings.mongodb_uri)[settings.mongodb_database][EMBEDDINGS_METADATA]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")

    if args.rollback:
        with open(args.rollback, encoding="utf-8") as handle:
            backup = json.load(handle)
        restore = {
            "metadata.review_status": backup["old_review_status"],
            "metadata.review_reasons": backup["old_review_reasons"],
        }
        filt = {"_id": backup["chunk_id"], "metadata.review_status": "approved"}
        print("rollback would set", restore)
        if args.execute:
            result = collection.update_one(filt, {"$set": restore})
            print("matched", result.matched_count, "modified", result.modified_count)
        return 0

    chunk = collection.find_one({"_id": CHUNK_ID}, {"embedding": 0})
    if chunk is None or collection.count_documents(expected_filter()) != 1:
        print("CONFLICT: the chunk is not in the exact expected state; nothing changed")
        if chunk is not None:
            meta = chunk["metadata"]
            print({k: meta.get(k) for k in ("review_status", "review_reasons", "document_status")})
        return 2
    text = chunk["text"]
    if "1. (1) This Act may be called the Bharatiya Nagarik Suraksha Sanhita, 2023." not in text:
        print("CONFLICT: the legal text is not the expected section 1 text; nothing changed")
        return 2
    backup = {
        "chunk_id": CHUNK_ID,
        "document_id": DOCUMENT_ID,
        "document_key": chunk["metadata"].get("document_key"),
        "filename": SOURCE,
        "old_review_status": chunk["metadata"]["review_status"],
        "old_review_reasons": chunk["metadata"]["review_reasons"],
        "old_document_status": chunk["metadata"]["document_status"],
        "old_section_number": chunk["metadata"]["section_number"],
        "old_metadata": chunk["metadata"],
        "page": chunk["metadata"].get("source_page_reference"),
        "chunk_index": None,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "created_at": stamp,
    }
    path = f".tmp/bnss_section1_repair_backup_{stamp}.json"
    print(
        "expected state confirmed; proposed: review_status needs_review->approved, review_reasons ->[]"
    )
    if not args.execute:
        print("check only (no backup written, nothing changed)")
        return 0
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(backup, handle, ensure_ascii=False, indent=2, default=str)
    result = collection.update_one(
        expected_filter(),
        {"$set": {"metadata.review_status": "approved", "metadata.review_reasons": []}},
    )
    after = collection.find_one({"_id": CHUNK_ID}, {"embedding": 0})
    assert hashlib.sha256(after["text"].encode("utf-8")).hexdigest() == backup["text_sha256"]
    print("backup", path, "| matched", result.matched_count, "modified", result.modified_count)
    print("after:", after["metadata"]["review_status"], after["metadata"]["review_reasons"])
    return 0 if result.modified_count == 1 else 2


if __name__ == "__main__":
    raise SystemExit(main())
