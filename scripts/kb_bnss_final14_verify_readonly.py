"""READ-ONLY: resolve and verify the last duplicate-only BNSS provisions.

For every provision in a `kb_bnss_duplicate_only_analysis_readonly.py` report this
writes an inventory and then checks, against the SOURCE PDF of the canonical Gazette:

  * the canonical chunk, its page, tag and neighbours;
  * whether the CURRENT retriever scan finds it in the canonical document ALONE
    (`find_named_section` with a `source_document` filter) and under which stage;
  * whether the duplicate and the PDF agree on number AND body (title-insensitive);
  * a PDF-vs-database heading inventory (true/false positive and false negative).

Nothing is written to MongoDB or to any source file.

Usage:
    python scripts/kb_bnss_final14_verify_readonly.py \
        --analysis .tmp/bnss_duplicate_only_analysis_remaining_<ts>.json \
        --json .tmp/bnss_final14_inventory_<ts>.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
from typing import Any

import pymupdf

from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.retriever import (
    _ACT_ABBREVIATION_TO_CANONICAL_NAME,
    _ACT_ABBREVIATION_TO_METADATA_NAMES,
)
from app.rag.section_tag_audit import (
    ChunkRecord,
    detect_headings,
    link_overlap_neighbours,
    normalize_section,
)
from app.rag.vector_store import MongoVectorStore

CANONICAL = "BNSS_2023_Official_Gazette.pdf"
DUPLICATE = "Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf"
PDF_PATH = f"storage/knowledge_base/{CANONICAL}"
_NORM = re.compile(r"[^a-z0-9]")
_FOOTNOTE = re.compile(
    r"^\s*(?:Ins|Subs|Omitted|Rep|Added|The\s+words|The\s+figures|Clause|Sub-section|Entry)\b"
)


def norm(text: str) -> str:
    return _NORM.sub("", text.lower())


def pdf_heading_lines(pages: list[str]) -> dict[str, dict[str, Any]]:
    """number -> {page, body} for the first non-footnote line-start `N.` in the PDF."""
    pattern = re.compile(r"(?m)^[ \t]*(\d{1,3}[A-Z]{0,2})\.[ \t]+(?=(.{0,700}))", re.DOTALL)
    found: dict[str, dict[str, Any]] = {}
    for index, text in enumerate(pages):
        for match in pattern.finditer(text):
            number, rest = match.group(1), match.group(2)
            if not _FOOTNOTE.match(rest) and number not in found:
                found[number] = {"page": index + 1, "body": norm(rest)}
    return found


def body_agreement(pdf_body: str, dup_text: str, number: str) -> bool:
    """The PDF's first 80 normalised body characters occur in the duplicate's text
    right after the duplicate's own heading for `number` (title in between ignored)."""
    heading = next((h for h in detect_headings(dup_text) if h.number == number), None)
    if heading is None:
        return False
    return pdf_body[:80] in norm(dup_text[heading.position : heading.position + 1500])


async def verify(analysis_path: str) -> dict[str, Any]:
    with open(analysis_path, encoding="utf-8") as handle:
        records = json.load(handle)["records"]
    pdf_pages = [page.get_text() for page in pymupdf.open(PDF_PATH)]
    truth = pdf_heading_lines(pdf_pages)

    await mongodb.connect()
    collection = mongodb.db[EMBEDDINGS_METADATA]
    chunks = [
        d
        async for d in collection.find(
            {"metadata.source_document": CANONICAL, "metadata.document_status": "active"},
            {"text": 1, "metadata.section_number": 1},
        )
    ]
    by_id = {str(d["_id"]): d for d in chunks}
    neighbours = link_overlap_neighbours(
        ChunkRecord(str(d["_id"]), CANONICAL, d["text"], d["metadata"].get("section_number"), None)
        for d in chunks
    )
    dup_by_id = {
        str(d["_id"]): d
        async for d in collection.find({"metadata.source_document": DUPLICATE}, {"text": 1})
    }

    store = MongoVectorStore()
    variants = _ACT_ABBREVIATION_TO_METADATA_NAMES["BNSS"]
    act = _ACT_ABBREVIATION_TO_CANONICAL_NAME["BNSS"]
    out: list[dict[str, Any]] = []
    for record in records:
        number = record["section"]
        started = time.perf_counter()
        found = await store.find_named_section(
            number,
            act,
            {"review_status": "approved", "source_document": CANONICAL},
            variants,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
        hit = found[0] if found else None
        dup_chunk = dup_by_id.get(record.get("duplicate_chunk_id") or "")
        pdf = truth.get(number)
        agree = bool(pdf and dup_chunk and body_agreement(pdf["body"], dup_chunk["text"], number))
        previous_id, next_id = neighbours.get(hit.chunk_id, (None, None)) if hit else (None, None)
        out.append(
            {
                "duplicate_section": number,
                "duplicate_chunk_id": record.get("duplicate_chunk_id"),
                "canonical_candidate": hit.chunk_id if hit else None,
                "category": record["classification"],
                "canonical_found": bool(hit),
                "canonical_chunk_id": hit.chunk_id if hit else None,
                "canonical_page": pdf["page"] if pdf else None,
                "current_section_tag": (
                    by_id[hit.chunk_id]["metadata"].get("section_number") if hit else None
                ),
                "previous_chunk": previous_id,
                "next_chunk": next_id,
                "heading_detected": bool(
                    hit
                    and any(
                        h.number == normalize_section(number)
                        for h in detect_headings(by_id[hit.chunk_id]["text"])
                    )
                ),
                "pdf_has_heading": bool(pdf),
                "duplicate_number_and_body_agree_with_pdf": agree,
                "duplicate_required": not hit,
                "retrieval_ms": elapsed_ms,
                "evidence": record.get("evidence", []),
            }
        )

    # PDF heading inventory vs recognised-heading inventory (Phase 9).
    recognised = {
        h.number for d in chunks for h in detect_headings(d["text"]) if h.number.isdigit()
    }
    truth_numbers = {n for n in truth if n.isdigit()}
    return {
        "inventory": out,
        "heading_inventory": {
            "pdf_headings": len(truth_numbers),
            "recognised_by_tag_or_chain_in_chunk": len(recognised),
            "recognised_and_in_pdf": len(recognised & truth_numbers),
            "recognised_not_in_pdf": sorted(recognised - truth_numbers, key=int),
            "in_pdf_not_recognised_in_chunk": sorted(truth_numbers - recognised, key=int),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--json")
    args = parser.parse_args()
    report = asyncio.run(verify(args.analysis))
    print(json.dumps(report["heading_inventory"], indent=2))
    for row in report["inventory"]:
        print(
            row["duplicate_section"],
            row["category"],
            "found" if row["canonical_found"] else "MISSING",
            "heading_in_chunk" if row["heading_detected"] else "-",
            "dup_agrees" if row["duplicate_number_and_body_agree_with_pdf"] else "DUP_DIFFERS",
            row["retrieval_ms"],
        )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
        print("written", args.json)


if __name__ == "__main__":
    main()
