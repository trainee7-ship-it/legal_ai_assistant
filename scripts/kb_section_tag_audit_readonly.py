"""READ-ONLY knowledge-base metadata integrity audit.

Complements ``scripts/kb_metadata_audit.py`` (which only knows a fixed list of
already-diagnosed corruption patterns and can repair them with ``--apply``).
This script is generic: it compares every chunk's stored ``section_number`` /
``act_name`` against the chunk's OWN text and its source filename, and flags
duplicate-source candidates. It issues ``find`` queries only -- there is no
``--apply`` and nothing here can write to MongoDB. It reports recommended
repairs; it never performs them.

Usage:
    python scripts/kb_section_tag_audit_readonly.py --json .tmp/kb_section_audit.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from typing import Any

from pymongo import MongoClient

from app.core.config import settings
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.relevance import _FILENAME_ACT_IDENTITY, _squash_identity
from app.rag.section_tag_audit import classify_chunk


def _filename_act_conflict(source: str, act_name: str) -> bool:
    if not source or not act_name:
        return False
    lowered = act_name.lower()
    squashed = _squash_identity(lowered)
    for pattern, keywords in _FILENAME_ACT_IDENTITY:
        if pattern.search(source):
            return not any(
                kw in lowered or (" " in kw and _squash_identity(kw) in squashed) for kw in keywords
            )
    return False


def run() -> dict[str, Any]:
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)
    collection = client[settings.mongodb_database][EMBEDDINGS_METADATA]
    projection = {"text": 1, "metadata": 1}
    totals: Counter[str] = Counter()
    critical: list[dict[str, Any]] = []
    suspicious_sample: list[dict[str, Any]] = []
    act_conflicts: list[dict[str, Any]] = []
    docs: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "chunks": 0,
            "act_names": Counter(),
            "status": Counter(),
            "review": Counter(),
            "verification": Counter(),
            "keys": set(),
            "labels": set(),
            "hashes": set(),
            "severity": Counter(),
        }
    )
    audited = 0
    for item in collection.find({}, projection):
        audited += 1
        metadata = item.get("metadata") or {}
        source = str(metadata.get("source_document") or metadata.get("source") or "")
        stored = metadata.get("section_number")
        act_name = str(metadata.get("act_name") or "")
        severity, headings = classify_chunk(item.get("text", ""), stored)
        totals[severity] += 1
        doc = docs[source]
        doc["chunks"] += 1
        doc["act_names"][act_name] += 1
        doc["status"][str(metadata.get("document_status"))] += 1
        doc["review"][str(metadata.get("review_status"))] += 1
        doc["verification"][str(metadata.get("verification_status"))] += 1
        doc["severity"][severity] += 1
        if metadata.get("document_key"):
            doc["keys"].add(str(metadata["document_key"]))
        if metadata.get("version_label"):
            doc["labels"].add(str(metadata["version_label"])[:80])
        if metadata.get("document_hash"):
            doc["hashes"].add(str(metadata["document_hash"]))
        live = metadata.get("document_status") == "active"
        record = {
            "document": source,
            "chunk_id": str(item["_id"]),
            "stored_section": stored,
            "detected_section": headings[:6],
            "stored_act_name": act_name,
            "page": metadata.get("page_start") or metadata.get("page_number"),
            "review_status": metadata.get("review_status"),
            "verification_status": metadata.get("verification_status"),
            "document_status": metadata.get("document_status"),
        }
        if severity == "critical" and live:
            record["reason"] = (
                f"stored section {stored!r} is not a heading in this chunk; its own text "
                f"opens provision(s) {headings[:6]}"
            )
            record["recommended_action"] = (
                f"Review chunk text; if heading {headings[0]!r} is the operative provision, "
                "retag metadata.section_number via the reviewed repair path "
                "(NOT applied by this script)"
            )
            critical.append(record)
        elif (
            severity in ("suspicious", "malformed", "missing")
            and live
            and len(suspicious_sample) < 400
        ):
            record["reason"] = severity
            suspicious_sample.append(record)
        if live and _filename_act_conflict(source, act_name):
            totals["act_name_mismatch"] += 1
            if len(act_conflicts) < 200:
                act_conflicts.append(
                    {**record, "reason": "act_name contradicts the unambiguous source filename"}
                )

    duplicate_candidates = []
    identity_to_docs: dict[str, list[str]] = defaultdict(list)
    for source, doc in docs.items():
        flagged = any(
            re.search(r"(?:^|[-_])dup(?:licate)?$", k, re.IGNORECASE) for k in doc["keys"]
        ) or any(lb.lower().startswith("redundant duplicate") for lb in doc["labels"])
        live_verified = doc["status"].get("active", 0) and doc["verification"].get("verified", 0)
        if flagged:
            duplicate_candidates.append(
                {
                    "document": source,
                    "chunks": doc["chunks"],
                    "document_keys": sorted(doc["keys"]),
                    "version_labels": sorted(doc["labels"]),
                    "status": dict(doc["status"]),
                    "review": dict(doc["review"]),
                    "verification": dict(doc["verification"]),
                    "still_active_and_verified": bool(live_verified),
                    "recommended_action": (
                        "Flagged duplicate is still active+verified: decide whether to archive "
                        "(status change, not delete). NOT applied by this script."
                        if live_verified
                        else "Already inactive."
                    ),
                }
            )
        if doc["chunks"] >= 20 and doc["act_names"]:
            top_act = doc["act_names"].most_common(1)[0][0]
            identity_to_docs[
                _squash_identity(top_act.removeprefix("THE ").removeprefix("The "))
            ].append(source)
    shared_identity = {
        identity: sorted(sources)
        for identity, sources in identity_to_docs.items()
        if identity and len(sources) > 1
    }
    contradictory_docs = [
        {
            "document": source,
            "distinct_act_names": len(doc["act_names"]),
            "top_act_names": doc["act_names"].most_common(4),
        }
        for source, doc in docs.items()
        if len({_squash_identity(a) for a in doc["act_names"]}) > 3 and doc["chunks"] >= 20
    ]

    critical.sort(key=lambda r: (r["document"], str(r["stored_section"])))
    return {
        "total_chunks_audited": audited,
        "valid": totals["valid"] + totals["continuation"] + totals["toc"],
        "valid_breakdown": {k: totals[k] for k in ("valid", "continuation", "toc")},
        "suspicious": totals["suspicious"] + totals["malformed"] + totals["missing"],
        "suspicious_breakdown": {k: totals[k] for k in ("suspicious", "malformed", "missing")},
        "critical": totals["critical"],
        "critical_live_active": len(critical),
        "duplicate_source_candidates": len(duplicate_candidates),
        "section_tag_mismatches": totals["critical"] + totals["suspicious"],
        "act_name_mismatches_live": totals["act_name_mismatch"],
        "duplicate_candidates": duplicate_candidates,
        "acts_claimed_by_multiple_documents": shared_identity,
        "documents_with_many_distinct_act_names": contradictory_docs,
        "critical_records": critical,
        "act_name_mismatch_records": act_conflicts,
        "suspicious_sample": suspicious_sample,
        "per_document_critical": {
            s: d["severity"]["critical"] for s, d in docs.items() if d["severity"]["critical"]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", metavar="PATH", help="Write the full report as JSON")
    args = parser.parse_args()
    report = run()
    headline = {k: v for k, v in report.items() if not isinstance(v, (list, dict))}
    print(json.dumps(headline, indent=2))
    print("valid:", report["valid_breakdown"], "| suspicious:", report["suspicious_breakdown"])
    print("\nDuplicate-source candidates:")
    for dup in report["duplicate_candidates"]:
        print(" ", {k: dup[k] for k in ("document", "chunks", "still_active_and_verified")})
    print("\nCritical by document (live/active chunks):")
    for source, n in sorted(report["per_document_critical"].items(), key=lambda kv: -kv[1])[:25]:
        print(f"  {n:5d}  {source}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2, default=str)
        print("\nfull report:", args.json)


if __name__ == "__main__":
    main()
