"""READ-ONLY: why does the canonical BNSS Gazette miss provisions the duplicate has?

For each section the retriever's text-heading scan could not find in ANY document
(`not_reachable_by_text_scan_in_any_document` of the parity report), locate the
duplicate chunk that holds it, then ask the three independent witnesses:

  * the SOURCE PDF of the canonical Gazette (page text, line-start `N.` headings);
  * the canonical Gazette's chunks in MongoDB (is the provision's text there?);
  * how that heading is printed in the canonical chunk (shape).

Output classes:

  CANONICAL_EXISTS_TAG_WRONG          real (strong-shape) heading present, tag differs
  CANONICAL_EXISTS_TEXT_MATCH_FAILED  text present only under a looser match
  CANONICAL_HEADING_MISSING           text and its `N. <sentence>` heading line present,
                                      but the heading shape is not recognised
  CANONICAL_CONTENT_MISSING           the source PDF has it, the canonical chunks do not
  DUPLICATE_ONLY_REAL                 neither the PDF nor the canonical chunks have it
  PARSING_FAILURE                     heading line malformed (spacing/OCR) in the chunk
  UNKNOWN

Nothing is written to MongoDB or to any source file.

Usage:
    python scripts/kb_bnss_duplicate_only_analysis_readonly.py \
        --parity .tmp/dup_bnss_parity_after.json --pdf storage/knowledge_base/BNSS_2023_Official_Gazette.pdf \
        --json .tmp/bnss_duplicate_only_analysis_<ts>.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from typing import Any

import pymupdf
from pymongo import MongoClient

from app.core.config import settings
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.section_tag_audit import detect_headings

CANONICAL = "BNSS_2023_Official_Gazette.pdf"
DUPLICATE = "Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf"
_STRIP = re.compile(r"[^a-z0-9]")


def _norm(text: str) -> str:
    return _STRIP.sub("", text.lower())


def _body_after_heading(text: str, number: str) -> str:
    """Normalised text right after section `number`'s heading line in a dup chunk,
    with the printed title (everything up to the dash) removed."""
    heading = next((h for h in detect_headings(text) if h.number == number), None)
    if heading is None:
        return ""
    tail = text[heading.position : heading.position + 600]
    tail = re.sub(r"^[^\n]*?[—–�]", "", tail, count=1) if heading.title else tail
    tail = re.sub(rf"^\s*(?:\d{{1,2}}\[)?{re.escape(number)}\.\s*", "", tail)
    return _norm(tail)


def _line_start_heading(text: str, number: str) -> re.Match[str] | None:
    return re.search(rf"(?m)^[ \t]*(?:\d{{1,2}}\[)?{re.escape(number)}\.[ \t]*(?=\S)", text)


def pdf_sections(pages: list[str]) -> dict[str, dict[str, Any]]:
    """number -> {page, body(normalised, 160 chars)} from the SOURCE PDF: the first
    line-start `N.` occurrence whose text is not a footnote ("Ins. by", "Subs. by"...)."""
    footnote = re.compile(
        r"^\s*(?:Ins|Subs|Omitted|Rep|Added|The\s+words|The\s+figures|Clause|Sub-section|Entry)\b"
    )
    found: dict[str, dict[str, Any]] = {}
    pattern = re.compile(r"(?m)^[ \t]*(?:\d{1,2}\[)?(\d{1,3}[A-Z]{0,2})\.[ \t]+(?=(.{0,600}))", re.DOTALL)
    for index, text in enumerate(pages):
        for match in pattern.finditer(text):
            number, rest = match.group(1), match.group(2)
            if footnote.match(rest) or number in found:
                continue
            found[number] = {"page": index + 1, "body": _norm(rest)[:160]}
    return found


def _similar(left: str, right: str) -> float:
    return difflib.SequenceMatcher(None, left, right).ratio() if left and right else 0.0


def analyse(parity_path: str, pdf_path: str) -> dict[str, Any]:
    with open(parity_path, encoding="utf-8") as handle:
        sections = json.load(handle)["not_reachable_by_text_scan_in_any_document"]
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    collection = client[settings.mongodb_database][EMBEDDINGS_METADATA]

    def load(source: str) -> list[tuple[str, str, Any]]:
        return [
            (str(d["_id"]), d.get("text", ""), d["metadata"].get("section_number"))
            for d in collection.find(
                {"metadata.source_document": source}, {"text": 1, "metadata.section_number": 1}
            )
        ]

    canonical = [(cid, _norm(text), text, tag) for cid, text, tag in load(CANONICAL)]
    duplicate = load(DUPLICATE)
    truth = pdf_sections([page.get_text() for page in pymupdf.open(pdf_path)])

    records = []
    for number in sections:
        evidence: list[str] = []
        record: dict[str, Any] = {
            "section": number,
            "duplicate_chunk_id": None,
            "canonical_match": None,
            "match_type": None,
            "confidence": 0.0,
            "recommended_action": "MANUAL_REVIEW",
            "classification": "UNKNOWN",
            "evidence": evidence,
        }
        records.append(record)
        dup_hit = next(
            (
                (cid, text, tag)
                for cid, text, tag in duplicate
                if any(h.number == number for h in detect_headings(text))
            ),
            None,
        )
        if dup_hit is not None:
            record["duplicate_chunk_id"], record["duplicate_chunk_tag"] = dup_hit[0], dup_hit[2]
        source = truth.get(number)
        if source is None:
            evidence.append("the source PDF has no line-start heading with this number")
            record["classification"] = "DUPLICATE_ONLY_REAL" if dup_hit else "UNKNOWN"
            continue
        record["source_pdf_pages"] = [source["page"]]
        # 1. does the duplicate describe the SAME provision the PDF prints under this number?
        dup_body = _body_after_heading(dup_hit[1], number) if dup_hit else ""
        agreement = _similar(source["body"][:80], dup_body[:80]) if dup_body else None
        record["duplicate_vs_pdf_body_similarity"] = (
            None if agreement is None else round(agreement, 2)
        )
        if agreement is not None and agreement < 0.6:
            record["classification"], record["match_type"] = (
                "DUPLICATE_NUMBERING_DIFFERS",
                "duplicate_number_not_the_pdfs_number",
            )
            record["recommended_action"] = "MANUAL_REVIEW"
            record["confidence"] = 0.8
            evidence.append(
                f"duplicate's section {number} text differs from the PDF's section {number} "
                f"(similarity {agreement:.2f}); the duplicate numbers this provision differently"
            )
            continue
        # 2. is that PDF body in a canonical chunk, and how is its heading printed there?
        fingerprint = source["body"][:100]
        holders = [
            (cid, text, tag) for cid, n, text, tag in canonical if fingerprint and fingerprint in n
        ]
        if not holders:
            short = source["body"][:40]
            holders = [(cid, text, tag) for cid, n, text, tag in canonical if short and short in n]
            record["match_type"] = "short_fingerprint" if holders else None
        if not holders:
            record["classification"], record["match_type"] = (
                "CANONICAL_CONTENT_MISSING",
                "in_source_pdf_not_in_chunks",
            )
            record["confidence"], record["recommended_action"] = 0.7, "REINGEST_NEEDED_OUT_OF_SCOPE"
            evidence.append(
                f"printed in the source PDF page {source['page']}; no canonical chunk holds it"
            )
            continue
        cid, text, tag = holders[0]
        record["canonical_match"] = {"chunk_id": cid, "stored_tag": tag}
        line = _line_start_heading(text, number)
        if any(h.number == number for h in detect_headings(text)):
            record["classification"], record["match_type"] = (
                "CANONICAL_EXISTS_TAG_WRONG",
                "strong_heading_in_chunk",
            )
            record["confidence"], record["recommended_action"] = 0.9, "RETAG_OR_RESCAN"
            evidence.append("canonical chunk has a strong-shape heading for this number")
        elif line:
            shown = text[line.start() : line.start() + 90].replace("\n", " ")
            record["classification"], record["match_type"] = (
                "CANONICAL_HEADING_MISSING",
                "sentence_shaped_heading",
            )
            record["confidence"], record["recommended_action"] = (
                0.92,
                "SEQUENCE_AWARE_HEADING_DETECTION",
            )
            evidence.append(
                f"heading line present in the chunk but its shape is not recognised: {shown!r}"
            )
        else:
            near = re.search(rf"(?<!\d){re.escape(number)}\s*[.,:]?\s*\S", text)
            if near:
                record["classification"], record["match_type"] = (
                    "PARSING_FAILURE",
                    "malformed_heading_line",
                )
                evidence.append(
                    f"number present but not as a clean line-start heading: {text[near.start() : near.start() + 70]!r}"
                )
            else:
                record["classification"], record["match_type"] = (
                    "CANONICAL_EXISTS_TEXT_MATCH_FAILED",
                    "body_text_only",
                )
                evidence.append(
                    "the provision's text is in the chunk but no heading line carries its number"
                )
            record["confidence"], record["recommended_action"] = 0.6, "MANUAL_REVIEW"

    counts = Counter(r["classification"] for r in records)
    return {
        "total": len(records),
        "by_classification": dict(counts),
        "canonical_found": sum(1 for r in records if r["canonical_match"]),
        "parser_issue": counts["PARSING_FAILURE"],
        "heading_shape_not_recognised": counts["CANONICAL_HEADING_MISSING"],
        "text_scan_issue": counts["CANONICAL_EXISTS_TEXT_MATCH_FAILED"],
        "genuinely_missing": counts["CANONICAL_CONTENT_MISSING"] + counts["DUPLICATE_ONLY_REAL"],
        "duplicate_numbering_differs": counts["DUPLICATE_NUMBERING_DIFFERS"],
        "manual_review": sum(1 for r in records if r["recommended_action"] == "MANUAL_REVIEW"),
        "unknown": counts["UNKNOWN"],
        "records": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parity", required=True)
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--json")
    args = parser.parse_args()
    report = analyse(args.parity, args.pdf)
    print(json.dumps({k: v for k, v in report.items() if k != "records"}, indent=2))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
        print("written", args.json)


if __name__ == "__main__":
    main()
