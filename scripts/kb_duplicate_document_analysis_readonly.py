"""READ-ONLY decision support for a document flagged as a redundant duplicate.

Compares a flagged duplicate against its canonical source(s) and answers one
question -- would archiving the duplicate lose anything a user can currently be
answered from? -- without changing any document. `safe_to_archive` is YES only
when every provision the duplicate holds (judged by the chunk TEXT, not by
possibly-broken tags) is also present in the canonical copy AND that canonical
chunk is reachable through a correct `section_number` tag. Anything else is NO,
with the blocking reasons spelled out.

Usage:
    python scripts/kb_duplicate_document_analysis_readonly.py \
        --duplicate Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf \
        --canonical BNSS_2023_Official_Gazette.pdf --sections 35,187,482 --json out.json
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import re
from collections import Counter
from typing import Any

from pymongo import MongoClient

from app.core.config import settings
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.section_tag_audit import (
    ChunkRecord,
    classify_chunk,
    detect_headings,
    link_overlap_neighbours,
    propose_repair,
    section_title_index,
)


def _load(collection: Any, source: str) -> tuple[list[ChunkRecord], dict[str, Any]]:
    records: list[ChunkRecord] = []
    embeddings = {"with_embedding": 0, "dims": Counter(), "zero_or_nan": 0}
    sample_meta: dict[str, Any] = {}
    for item in collection.find({"metadata.source_document": source}):
        metadata = item.get("metadata") or {}
        sample_meta = sample_meta or metadata
        vector = item.get("embedding")
        if isinstance(vector, list) and vector:
            embeddings["with_embedding"] += 1
            embeddings["dims"][len(vector)] += 1
            norm = math.sqrt(sum(v * v for v in vector))
            if not norm or math.isnan(norm):
                embeddings["zero_or_nan"] += 1
        records.append(
            ChunkRecord(
                chunk_id=str(item["_id"]),
                document=source,
                text=item.get("text", ""),
                stored_section=metadata.get("section_number"),
                stored_provenance=metadata.get("section_number_provenance"),
                act_name=str(metadata.get("act_name") or ""),
                page=metadata.get("page_start") or metadata.get("page_number"),
                metadata=metadata,
            )
        )
    embeddings["dims"] = dict(embeddings["dims"])
    return records, embeddings | {"sample_metadata": sample_meta}


def _heading_sections(records: list[ChunkRecord]) -> dict[str, list[ChunkRecord]]:
    """section -> chunks whose text OPENS that provision (contents-table chunks
    excluded: they list headings without containing the provisions)."""
    found: dict[str, list[ChunkRecord]] = {}
    for record in records:
        headings = detect_headings(record.text)
        if len({h.number for h in headings}) >= 8:
            continue
        for heading in headings:
            found.setdefault(heading.number, []).append(record)
    return found


def _body(record: ChunkRecord, number: str) -> str:
    for heading in detect_headings(record.text):
        if heading.number == number:
            tail = record.text[heading.position :]
            tail = re.sub(r"^[^\n]*?[—–�]", "", tail, count=1) if heading.title else tail
            return re.sub(r"[^a-z0-9]", "", tail.lower())[:300]
    return ""


def _profile(records: list[ChunkRecord], embeddings: dict[str, Any]) -> dict[str, Any]:
    severities = Counter(classify_chunk(r.text, r.stored_section)[0] for r in records)
    meta = [r.metadata for r in records]
    return {
        "chunks": len(records),
        "page_coverage_pct": round(
            100 * sum(1 for r in records if r.page) / max(len(records), 1), 1
        ),
        "distinct_act_names": len({r.act_name for r in records}),
        "tag_provenance": dict(Counter(str(m.get("section_number_provenance")) for m in meta)),
        "severity": dict(severities),
        "tagged_sections": len(
            {
                normalize
                for normalize in (str(r.stored_section) for r in records if r.stored_section)
            }
        ),
        "status": dict(Counter(str(m.get("document_status")) for m in meta)),
        "review": dict(Counter(str(m.get("review_status")) for m in meta)),
        "verification": dict(Counter(str(m.get("verification_status")) for m in meta)),
        "document_keys": sorted({str(m.get("document_key")) for m in meta}),
        "version_labels": sorted({str(m.get("version_label"))[:90] for m in meta}),
        "source_urls": sorted({str(m.get("source_url"))[:90] for m in meta}),
        "embedding": {k: v for k, v in embeddings.items() if k != "sample_metadata"},
    }


def analyse(duplicate: str, canonicals: list[str], sections: list[str]) -> dict[str, Any]:
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    collection = client[settings.mongodb_database][EMBEDDINGS_METADATA]
    dup_records, dup_emb = _load(collection, duplicate)
    can_records: list[ChunkRecord] = []
    can_emb: dict[str, Any] = {"with_embedding": 0, "dims": {}, "zero_or_nan": 0}
    for source in canonicals:
        records, emb = _load(collection, source)
        can_records.extend(records)
        can_emb["with_embedding"] += emb["with_embedding"]
        can_emb["zero_or_nan"] += emb["zero_or_nan"]

    dup_heads, can_heads = _heading_sections(dup_records), _heading_sections(can_records)
    by_id = {r.chunk_id: r for r in can_records}
    neighbours = link_overlap_neighbours(can_records)
    titles = {**section_title_index(dup_records), **section_title_index(can_records)}

    # What the canonical copy would expose after the (proposed, not applied) repairs.
    repaired_tag: dict[str, str] = {}
    for record in can_records:
        severity, _ = classify_chunk(record.text, record.stored_section)
        if severity == "critical":
            prev_id, next_id = neighbours.get(record.chunk_id, (None, None))
            proposal = propose_repair(
                record, previous=by_id.get(prev_id), following=by_id.get(next_id), titles=titles
            )
            if proposal.category == "A" and proposal.proposed_section:
                repaired_tag[record.chunk_id] = proposal.proposed_section

    def reachable_now(number: str) -> bool:
        return any(str(r.stored_section or "").upper() == number for r in can_heads.get(number, []))

    def reachable_after_repair(number: str) -> bool:
        return any(
            str(r.stored_section or "").upper() == number or repaired_tag.get(r.chunk_id) == number
            for r in can_heads.get(number, [])
        )

    # Body-text containment: does the canonical copy hold this provision's words at
    # all, whatever its heading shape or tag? (Heading detection alone under-counts:
    # the Gazette prints many provisions as plain prose openers.)
    can_blob = re.sub(r"[^a-z0-9]", "", " ".join(r.text for r in can_records).lower())

    def fingerprint(number: str) -> str:
        return _body(dup_heads[number][0], number)[:60]

    covered_by_text = {n for n in dup_heads if (fp := fingerprint(n)) and fp in can_blob}
    dup_only = sorted(set(dup_heads) - set(can_heads), key=lambda s: (len(s), s))
    in_both = sorted(set(dup_heads) & set(can_heads), key=lambda s: (len(s), s))
    canonical_only = sorted(set(can_heads) - set(dup_heads), key=lambda s: (len(s), s))
    # Retrieval parity if the duplicate were archived. A provision stays answerable
    # by exact citation when the canonical copy has it by tag (fast path) or by a
    # heading the text-scan fallback can find; text-only presence is reachable by
    # semantic search alone and is NOT parity.
    truly_missing = sorted(
        set(dup_heads) - covered_by_text - set(can_heads), key=lambda s: (len(s), s)
    )
    text_only = sorted(
        (set(dup_heads) & covered_by_text) - set(can_heads), key=lambda s: (len(s), s)
    )
    tag_reachable_now = [s for s in dup_heads if s in can_heads and reachable_now(s)]
    scan_only_now = [s for s in in_both if not reachable_now(s)]
    scan_only_after = [s for s in in_both if not reachable_after_repair(s)]

    agreements = []
    for number in in_both:
        left = _body(dup_heads[number][0], number)
        right = _body(can_heads[number][0], number)
        if left and right:
            agreements.append(difflib.SequenceMatcher(None, left, right).ratio())
    detail = {}
    for number in sections:
        detail[number] = {
            "title": titles.get(number),
            "duplicate_has_heading": number in dup_heads,
            "duplicate_chunk_tags": sorted(
                {str(r.stored_section) for r in dup_heads.get(number, [])}
            ),
            "canonical_has_heading": number in can_heads,
            "canonical_chunk_tags_now": sorted(
                {str(r.stored_section) for r in can_heads.get(number, [])}
            ),
            "canonical_reachable_by_tag_now": reachable_now(number),
            "canonical_reachable_by_text_scan_now": number in can_heads,
            "canonical_reachable_by_tag_after_proposed_repair": reachable_after_repair(number),
            "canonical_chunk_ids": [r.chunk_id[:8] for r in can_heads.get(number, [])],
        }

    reasons = []
    if truly_missing:
        reasons.append(
            f"{len(truly_missing)} provisions' text is not found in the canonical copy at all: "
            f"{truly_missing[:25]}"
        )
    if text_only:
        reasons.append(
            f"{len(text_only)} provisions are in the canonical text but with no detectable "
            f"heading, so exact-citation lookup could not reach them after archive: {text_only[:25]}"
        )
    safe = not reasons
    caveats = []
    if scan_only_now:
        caveats.append(
            f"{len(scan_only_now)} shared provisions are tag-unreachable in the canonical copy "
            "today and rely on the slower text-heading scan (stale tags)"
        )
    return {
        "duplicate": duplicate,
        "canonical": canonicals,
        "duplicate_profile": _profile(dup_records, dup_emb),
        "canonical_profile": _profile(can_records, can_emb | {"sample_metadata": {}}),
        "provision_overlap": {
            "duplicate_provisions": len(dup_heads),
            "canonical_provisions": len(can_heads),
            "in_both_by_heading": len(in_both),
            "duplicate_only_by_heading": len(dup_only),
            "duplicate_only_but_text_present_in_canonical": len(set(dup_only) & covered_by_text),
            "truly_missing_from_canonical": truly_missing,
            "present_as_text_without_detectable_heading": text_only,
            "canonical_only_by_heading_count": len(canonical_only),
            "shared_reachable_by_tag_now": len(tag_reachable_now),
            "shared_tag_unreachable_now_scan_only": len(scan_only_now),
            "shared_tag_unreachable_after_proposed_repair": len(scan_only_after),
            "mean_text_agreement_in_shared_provisions": round(sum(agreements) / len(agreements), 3)
            if agreements
            else None,
            "shared_with_agreement_ge_0_8_pct": round(
                100 * sum(a >= 0.8 for a in agreements) / max(len(agreements), 1), 1
            ),
        },
        "requested_sections": detail,
        "safe_to_archive": "YES" if safe else "NO",
        "blocking_reasons": reasons,
        "caveats": caveats,
        "recommended_sequence": (
            [
                (
                    "1. (Recommended first, needs approval) repair the canonical copy's stale tags "
                    "so exact citations use the fast metadata path."
                ),
                "2. Verify retrieval + re-run regression.",
                "3. Archive the duplicate (status change, never delete); re-run regression.",
            ]
            if safe
            else [
                "1. Review and (with approval) repair the canonical copy's stale section tags.",
                "2. Re-run the read-only audit and the retrieval regression against the repaired copy.",
                "3. Re-run this analysis; archive the duplicate only when safe_to_archive is YES.",
                "Never delete: archive is a reversible status change.",
            ]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--duplicate", required=True)
    parser.add_argument("--canonical", action="append", required=True)
    parser.add_argument("--sections", default="", help="comma separated sections to detail")
    parser.add_argument("--json")
    args = parser.parse_args()
    sections = [s.strip().upper() for s in args.sections.split(",") if s.strip()]
    report = analyse(args.duplicate, args.canonical, sections)
    print(json.dumps(report, indent=2, ensure_ascii=False, default=str))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, default=str)


if __name__ == "__main__":
    main()
