"""Re-chunk one already-indexed KB document through the standard `IndexingPipeline`
after a chunker/metadata fix (e.g. a new section-heading shape), WITHOUT touching
its governance state.

The source PDF is not modified: the pipeline re-reads the same bytes from
`storage/knowledge_base/<filename>`, so `document_hash` is unchanged. Every
governance/provenance field the document already carries (verification status,
`verified_by`, `last_verified_at`, review status, jurisdiction, source_url,
version_label, machine_verification, ...) is read from the live chunks and
passed back through `jurisdiction_metadata`, so a re-chunk neither approves nor
downgrades anything. `source_type`, `section_number`, `chapter`,
`legal_category` and `namespace` are deliberately NOT preserved: they are
re-derived from the text, which is the point of a re-chunk.

Before anything is written, the existing chunks (without embeddings) are saved to
`storage/kb_audit/rechunk_<stem>_<timestamp>.json` so the change can be reviewed
or reverted.

    python scripts/kb_rechunk_document.py Hindu_Marriage_Act_1955_India_Code.pdf           # dry run
    python scripts/kb_rechunk_document.py Hindu_Marriage_Act_1955_India_Code.pdf --apply   # re-index
    python scripts/kb_rechunk_document.py --from-file plan.txt --apply                      # many documents

A failure on one document is reported and the batch continues; the previous version of
that document stays live (the pipeline stages the new chunks and only then swaps).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logger import configure_logging
from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA
from app.rag.pipeline import IndexingPipeline

ROOT = Path(__file__).resolve().parent.parent
KB_DIR = ROOT / "storage" / "knowledge_base"

PRESERVED_FIELDS = (
    "act_name",
    "document_key",
    "issuing_level",
    "applicability",
    "applicable_state_codes",
    "applicable_localities",
    "jurisdiction_source_type",
    "jurisdiction_schema_version",
    "source_url",
    "source_page_reference",
    "version_label",
    "effective_from",
    "effective_to",
    "amends",
    "amended_by",
    "supersedes",
    "superseded_by",
    "metadata_provenance",
    "section_overrides",
    "machine_verification",
    "verification_status",
    "review_status",
    "review_reasons",
    "verified_by",
    "last_verified_at",
    "human_review_note",
)


async def snapshot(source_document: str) -> dict[str, object]:
    rows = [
        row
        async for row in mongodb.db[EMBEDDINGS_METADATA].find(
            {"metadata.source_document": source_document}, {"embedding": 0}
        )
    ]
    sections = sorted(
        {str(r["metadata"].get("section_number")) for r in rows},
        key=lambda s: (len(s), s),
    )
    return {
        "rows": rows,
        "chunk_count": len(rows),
        "sections": sections,
        "no_section": sum(1 for r in rows if not r["metadata"].get("section_number")),
        "document_hash": sorted({str(r["metadata"].get("document_hash")) for r in rows}),
        "verification_status": sorted(
            {str(r["metadata"].get("verification_status")) for r in rows}
        ),
        "review_status": sorted({str(r["metadata"].get("review_status")) for r in rows}),
        "document_status": sorted({str(r["metadata"].get("document_status")) for r in rows}),
        "version_number": sorted({str(r["metadata"].get("version_number")) for r in rows}),
    }


def summary(snap: dict[str, object]) -> dict[str, object]:
    return {k: v for k, v in snap.items() if k != "rows"}


async def rechunk(filename: str, apply: bool) -> bool:
    local_path = KB_DIR / filename
    if not local_path.exists():
        print(f"[{filename}] SKIP: file not found", file=sys.stderr)
        return False
    before = await snapshot(filename)
    if not before["chunk_count"]:
        print(f"[{filename}] SKIP: no existing chunks", file=sys.stderr)
        return False
    template = before["rows"][0]["metadata"]
    preserved = {key: template[key] for key in PRESERVED_FIELDS if key in template}
    print(f"[{filename}] before: {json.dumps(summary(before), default=str, ensure_ascii=False)}")
    if not apply:
        print(f"[{filename}] dry run: would preserve {sorted(preserved)}")
        return True

    backup = (
        ROOT
        / "storage"
        / "kb_audit"
        / (f"rechunk_{Path(filename).stem}_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json")
    )
    backup.parent.mkdir(parents=True, exist_ok=True)
    backup.write_text(json.dumps(before["rows"], default=str, ensure_ascii=False), encoding="utf-8")
    try:
        pipeline = IndexingPipeline()
        await pipeline.index_file(local_path, jurisdiction_metadata=preserved)
    except Exception as exc:  # noqa: BLE001 - one bad document must not stop the batch
        print(f"[{filename}] FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return False
    after = await snapshot(filename)
    print(f"[{filename}] after:  {json.dumps(summary(after), default=str, ensure_ascii=False)}")
    ok = True
    if after["document_hash"] != before["document_hash"]:
        print(f"[{filename}] WARNING: document_hash changed", file=sys.stderr)
        ok = False
    for field in ("verification_status", "review_status"):
        if after[field] != before[field]:
            print(
                f"[{filename}] WARNING: {field} {before[field]} -> {after[field]}", file=sys.stderr
            )
            ok = False
    return ok


async def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("filenames", nargs="*", help="source_document names")
    parser.add_argument("--from-file", help="text file with one source_document per line")
    parser.add_argument(
        "--apply", action="store_true", help="Actually re-index (default: dry run)."
    )
    args = parser.parse_args()

    names = list(args.filenames)
    if args.from_file:
        names += [
            line.strip()
            for line in Path(args.from_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    if not names:
        parser.error("give at least one filename or --from-file")

    configure_logging()
    await mongodb.connect()
    try:
        results = {}
        for name in names:
            results[name] = await rechunk(name, args.apply)
        failed = [n for n, ok in results.items() if not ok]
        summary_line = f"{len(results) - len(failed)}/{len(results)} documents OK"
        if failed:
            summary_line += f"; need attention: {failed}"
        print(f"\n{summary_line}")
        if not args.apply:
            print("Dry run only (pass --apply to re-index). Nothing was changed.")
    finally:
        await mongodb.close()


if __name__ == "__main__":
    asyncio.run(main())
