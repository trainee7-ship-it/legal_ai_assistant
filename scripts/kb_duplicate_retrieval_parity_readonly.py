"""READ-ONLY retrieval-parity check for archiving a duplicate document.

Takes the JSON written by `kb_duplicate_document_analysis_readonly.py` and, for
every provision that the duplicate holds but the canonical copy does not expose
by a detectable heading, runs the RETRIEVER'S OWN text-heading scan
(`MongoVectorStore.find_named_section`) and records whether a chunk from the
canonical document comes back. A provision the scan cannot find in the canonical
copy is one an exact citation would stop reaching if the duplicate were archived.

Usage:
    python scripts/kb_duplicate_retrieval_parity_readonly.py \
        --analysis .tmp/dup_bnss.json --act BNSS --canonical-prefix BNSS_2023 \
        --json .tmp/dup_bnss_parity.json
"""

from __future__ import annotations

import argparse
import asyncio
import json

from app.database.mongodb import mongodb
from app.rag.retriever import (
    _ACT_ABBREVIATION_TO_CANONICAL_NAME,
    _ACT_ABBREVIATION_TO_METADATA_NAMES,
)
from app.rag.vector_store import MongoVectorStore


async def check(analysis: dict, act: str, canonical_prefix: str) -> dict:
    overlap = analysis["provision_overlap"]
    sections = (
        overlap["present_as_text_without_detectable_heading"]
        + overlap["truly_missing_from_canonical"]
    )
    await mongodb.connect()
    store = MongoVectorStore()
    variants = _ACT_ABBREVIATION_TO_METADATA_NAMES[act]
    canonical_name = _ACT_ABBREVIATION_TO_CANONICAL_NAME[act]
    gate = asyncio.Semaphore(4)

    async def one(section: str) -> tuple[str, list[str]]:
        async with gate:
            found = await store.find_named_section(
                section, canonical_name, {"review_status": "approved"}, variants
            )
            return section, sorted({c.metadata.get("source_document", "") for c in found})

    results = dict(await asyncio.gather(*(one(s) for s in sections)))
    in_canonical = sorted(
        s for s, d in results.items() if any(x.startswith(canonical_prefix) for x in d)
    )
    in_duplicate_only = sorted(
        s for s, d in results.items() if d and not any(x.startswith(canonical_prefix) for x in d)
    )
    nowhere = sorted(s for s, d in results.items() if not d)
    return {
        "checked": len(sections),
        "reachable_in_canonical_via_text_scan": len(in_canonical),
        "reachable_only_in_duplicate_via_text_scan": in_duplicate_only,
        "not_reachable_by_text_scan_in_any_document": nowhere,
        "note": (
            "Sections in `not_reachable_by_text_scan_in_any_document` are only exact-citation "
            "reachable through the duplicate's own section tags; archiving would drop them to "
            "semantic search."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--act", required=True, help="abbreviation key, e.g. BNSS")
    parser.add_argument("--canonical-prefix", required=True)
    parser.add_argument("--json")
    args = parser.parse_args()
    with open(args.analysis, encoding="utf-8") as handle:
        analysis = json.load(handle)
    report = asyncio.run(check(analysis, args.act, args.canonical_prefix))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
