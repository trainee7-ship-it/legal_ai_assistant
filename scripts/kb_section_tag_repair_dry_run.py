"""DRY-RUN section-tag repair planner. Reads MongoDB, writes only a JSON file.

For every chunk whose stored `section_number` contradicts its own text it
proposes a correction and classifies it:

    A  clearly wrong, deterministically repairable   -> action RETAG
    B  likely wrong, needs human review               -> action REVIEW
    C  correct (the tag is supported by the text)     -> action NONE
    D  insufficient evidence                          -> action NONE

Evidence is the chunk's own text, the CURRENT ingestion extractor re-run on that
text, and the order of neighbouring chunks -- never vector similarity and never
a remembered section number. There is intentionally no apply mode: this script
issues `find` queries only. Executing a repair is a separate, explicitly
approved step.

Usage:
    python scripts/kb_section_tag_repair_dry_run.py --source BNSS_2023_Official_Gazette.pdf \
        --json .tmp/bnss_repair_plan.json
    python scripts/kb_section_tag_repair_dry_run.py --all-critical --json .tmp/corpus_plan.json
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from typing import Any

from pymongo import MongoClient

from app.core.config import settings
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.section_tag_audit import (
    ChunkRecord,
    classify_chunk,
    link_overlap_neighbours,
    propose_repair,
    section_title_index,
)

_CANDIDATE_SEVERITIES = {"critical"}


def load_document(collection: Any, source: str) -> list[ChunkRecord]:
    records = []
    for item in collection.find(
        {"metadata.source_document": source},
        {"text": 1, "metadata": 1, "section_number": 1, "section_number_provenance": 1},
    ):
        metadata = item.get("metadata") or {}
        records.append(
            ChunkRecord(
                chunk_id=str(item["_id"]),
                document=source,
                text=item.get("text", ""),
                stored_section=metadata.get("section_number"),
                stored_provenance=metadata.get("section_number_provenance"),
                act_name=str(metadata.get("act_name") or ""),
                page=metadata.get("page_start") or metadata.get("page_number"),
                top_level_section=(
                    None if item.get("section_number") is None else str(item.get("section_number"))
                ),
                top_level_provenance=item.get("section_number_provenance"),
                metadata={
                    k: metadata.get(k)
                    for k in ("document_status", "review_status", "verification_status")
                },
            )
        )
    return records


def plan_document(
    records: list[ChunkRecord],
    include: set[str],
    extra_titles: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    by_id = {r.chunk_id: r for r in records}
    neighbours = link_overlap_neighbours(records)
    # Titles printed in this document win; a sibling copy of the same Act only
    # fills gaps (some official PDFs print `N. (1)` with no title at all).
    titles = {**(extra_titles or {}), **section_title_index(records)}
    proposals = []
    for record in records:
        if record.metadata.get("document_status") != "active":
            continue
        severity, _ = classify_chunk(record.text, record.stored_section)
        if severity not in include:
            continue
        previous_id, next_id = neighbours.get(record.chunk_id, (None, None))
        proposal = propose_repair(
            record,
            previous=by_id.get(previous_id) if previous_id else None,
            following=by_id.get(next_id) if next_id else None,
            titles=titles,
        )
        row = proposal.__dict__ | {"audit_severity": severity}
        row["neighbours_known"] = {"previous": previous_id is not None, "next": next_id is not None}
        proposals.append(row)
    return proposals


def run(
    sources: list[str] | None,
    all_critical: bool,
    include: set[str],
    titles_from: list[str] | None = None,
) -> dict[str, Any]:
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    collection = client[settings.mongodb_database][EMBEDDINGS_METADATA]
    if all_critical:
        sources = sorted(s for s in collection.distinct("metadata.source_document") if s)
    sibling_titles: dict[str, str] = {}
    for sibling in titles_from or []:
        sibling_titles.update(section_title_index(load_document(collection, sibling)))
    plans: list[dict[str, Any]] = []
    for source in sources or []:
        plans.extend(plan_document(load_document(collection, source), include, sibling_titles))
    counts = Counter(p["category"] for p in plans)
    return {
        "mode": "DRY RUN - no database writes were performed",
        "total_candidates": len(plans),
        "auto_repair_candidates": counts["A"],
        "manual_review_candidates": counts["B"],
        "unchanged": counts["C"],
        "insufficient_evidence": counts["D"],
        "by_pattern": dict(Counter((p["category"], p["pattern"]) for p in plans).most_common())
        and {
            f"{cat}:{pat}": n
            for (cat, pat), n in Counter((p["category"], p["pattern"]) for p in plans).most_common()
        },
        "by_document": dict(Counter(p["document"] for p in plans).most_common(40)),
        "records": sorted(
            plans, key=lambda p: (p["category"], p["document"], str(p["current_section"]))
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", help="source_document to plan (repeatable)")
    parser.add_argument(
        "--titles-from",
        action="append",
        help="sibling copy of the same Act to take section titles from",
    )
    parser.add_argument("--all-critical", action="store_true", help="plan every document")
    parser.add_argument(
        "--include-suspicious",
        action="store_true",
        help="also plan near-miss/malformed/missing tags",
    )
    parser.add_argument("--json", metavar="PATH", help="write the full plan here")
    args = parser.parse_args()
    if not args.source and not args.all_critical:
        parser.error("give --source or --all-critical")
    include = set(_CANDIDATE_SEVERITIES)
    if args.include_suspicious:
        include |= {"suspicious", "malformed", "missing"}
    report = run(args.source, args.all_critical, include, args.titles_from)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "records"}, indent=2, ensure_ascii=False
        )
    )
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
        print("plan written to", args.json)


if __name__ == "__main__":
    main()
