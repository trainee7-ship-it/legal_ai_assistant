"""Read-only KB health audit: finds the silent defects behind "no verified document"
answers for provisions that ARE in the knowledge base.

Checks (each one is a bug that was found live on 2026-10-12):

  chunking     a document whose chunks mostly carry no section number, or whose
               numbered sections have large gaps (heading shape the chunker did not
               recognise, so sections merged into their neighbour)
  act_name     a placeholder name ("This Act", "Principal Act", "MAHARASHTRA ACT", none),
               or -- for central Acts -- a name sharing no word with the file name
               (the Evidence Act was labelled "Code of Criminal Procedure, 1898")
  verification a document that carries machine-verification proof but is not
               `machine_verified`/`verified` (a transient mha.gov.in timeout once
               downgraded BNS and BSA, which made every BNS/BSA question fail)
  stubs        heading-only chunks shorter than 40 characters

    python scripts/kb_quality_audit.py                 # all active documents, central Acts in detail
    python scripts/kb_quality_audit.py --all           # list every flagged document
    python scripts/kb_quality_audit.py --strict        # exit 1 if a CENTRAL Act has a chunking or verification defect (CI/cron)
"""

from __future__ import annotations

import argparse
import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.chunk_quality import assess_chunking
from app.rag.retriever import MIN_CONTENT_CHARS

PLACEHOLDER_ACT_NAMES = {"this act", "principal act", "the principal act", "maharashtra act", "act"}
FILENAME_NOISE = {
    "official",
    "complete",
    "india",
    "code",
    "pdf",
    "html",
    "act",
    "the",
    "of",
    "and",
    "new",
    "amended",
    "amendment",
    "mirror",
    "gazette",
    "scanned",
    "english",
    "bare",
}
GOOD_STATUSES = {"verified", "machine_verified"}


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in FILENAME_NOISE}


def _act_name_issue(source_document: str, act_name: str | None, central: bool) -> str | None:
    if not act_name or act_name.strip().lower() in PLACEHOLDER_ACT_NAMES:
        return f"placeholder act_name {act_name!r}"
    if central:
        file_words = _words(Path(source_document).stem.replace("_", " "))
        # Abbreviated file names (RERA_2016, UAPA_1967, GI_ACT_1999) cannot be compared by word.
        squashed = re.sub(r"[^a-z]", "", act_name.lower())
        if len(file_words) >= 2 and not any(word in squashed for word in file_words):
            return f"act_name {act_name!r} shares no word with file name"
    return None


async def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--all", action="store_true", help="list every flagged document, not only central Acts"
    )
    parser.add_argument(
        "--strict", action="store_true", help="exit 1 if any central Act is flagged"
    )
    args = parser.parse_args()

    await mongodb.connect()
    try:
        collection = mongodb.db[EMBEDDINGS_METADATA]
        pipeline = [
            {"$match": {"metadata.document_status": "active"}},
            {
                "$group": {
                    "_id": "$metadata.source_document",
                    "sections": {
                        "$push": {
                            "$cond": [
                                {"$eq": ["$metadata.source_type", "index"]},
                                "__index__",
                                {
                                    "$ifNull": [
                                        "$metadata.section_number",
                                        "$metadata.article_number",
                                    ]
                                },
                            ]
                        }
                    },
                    "act": {"$first": "$metadata.act_name"},
                    "level": {"$first": "$metadata.issuing_level"},
                    "status": {"$addToSet": "$metadata.verification_status"},
                    "proof": {
                        "$sum": {
                            "$cond": [{"$ifNull": ["$metadata.machine_verification", False]}, 1, 0]
                        }
                    },
                    "stubs": {
                        "$sum": {
                            "$cond": [
                                {
                                    "$lt": [
                                        {"$strLenCP": {"$ifNull": ["$text", ""]}},
                                        MIN_CONTENT_CHARS,
                                    ]
                                },
                                1,
                                0,
                            ]
                        }
                    },
                    "n": {"$sum": 1},
                }
            },
        ]
        flagged: list[tuple[bool, str, list[str]]] = []
        total_docs = total_stubs = 0
        async for row in collection.aggregate(pipeline, allowDiskUse=True):
            total_docs += 1
            total_stubs += row["stubs"]
            central = row["level"] == "central"
            issues: list[str] = []
            sections = [s for s in row["sections"] if s != "__index__"]
            quality = assess_chunking(sections)
            issues += quality.issues
            # act_name is a heuristic (abbreviated or OCR-split file names), so it is
            # reported but never makes --strict fail.
            name_issue = _act_name_issue(row["_id"], row["act"], central)
            if name_issue:
                issues.append(f"(heuristic) {name_issue}")
            if row["proof"] and not (set(row["status"]) & GOOD_STATUSES):
                issues.append(
                    f"carries machine-verification proof but status is {sorted(map(str, row['status']))}"
                )
            if issues:
                flagged.append((central, row["_id"], issues))

        central_flagged = [f for f in flagged if f[0]]
        hard_central = [
            f for f in central_flagged if any(not issue.startswith("(heuristic)") for issue in f[2])
        ]
        print(f"active documents: {total_docs} | heading-stub chunks: {total_stubs}")
        print(f"flagged: {len(flagged)} total, {len(central_flagged)} central Acts\n")
        shown = flagged if args.all else central_flagged
        for central, name, issues in sorted(shown, key=lambda f: (not f[0], f[1])):
            print(f"{'[central] ' if central else ''}{name}")
            for issue in issues:
                print(f"    - {issue}")
        if not shown:
            print(
                "nothing to report"
                + ("" if args.all else " for central Acts (use --all for state Acts)")
            )
        return 1 if (args.strict and hard_central) else 0
    finally:
        await mongodb.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
