"""Read-only coverage manifest: "16 failures" regression, Task 4 (2026-09-29).

Confirms, against the LIVE corpus (never assumed), exactly which official
sources currently exist for the Information Technology Act, 2000 and the
Negotiable Instruments Act, 1881, records their current hashes, and states
precisely which requested sections are NOT present under a verified
section-number tag in any of them.

This script does not fetch, ingest, or approve anything -- see `app/rag/
coverage_gaps.py`'s own `IT_ACT_CYBER_OFFENCE_GAP_RE`/`NI_ACT_INTERIM_
COMPENSATION_GAP_RE` entries for the deterministic, live-verified disclosure
already wired into the chat pipeline for these exact gaps. Its only output is
this manifest, for a human reviewer to act on:

    python scripts/kb_coverage_manifest_20260929.py
    python scripts/kb_coverage_manifest_20260929.py --json
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.logger import configure_logging  # noqa: E402
from app.database.mongodb import mongodb  # noqa: E402
from app.models.collections import EMBEDDINGS_METADATA  # noqa: E402

STORAGE_ROOTS = ("storage/knowledge_base", "storage/uploads", "storage/archive", "storage/kb_staging")


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _find_local_file(source_document: str) -> Path | None:
    root = _project_root()
    for rel in STORAGE_ROOTS:
        candidate = root / rel / source_document
        if candidate.exists():
            return candidate
    for rel in STORAGE_ROOTS:
        base = root / rel
        if base.exists():
            for path in base.rglob(source_document):
                return path
    return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# (label, source_document, requested sections, what the section is)
_TARGETS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "Information Technology Act, 2000 (principal Act)",
        "IT_Act_2000_India_Code.pdf",
        ("43", "66", "66C", "66D", "67"),
    ),
    (
        "Negotiable Instruments Act, 1881",
        "Negotiable_Instruments_Act_1881_Complete_Act.pdf",
        ("143A",),
    ),
)


async def _document_snapshot(source_document: str) -> dict[str, Any]:
    coll = mongodb.db[EMBEDDINGS_METADATA]
    rows = [
        row
        async for row in coll.aggregate([
            {"$match": {"metadata.source_document": source_document, "metadata.document_status": "active"}},
            {"$group": {
                "_id": None,
                "chunk_count": {"$sum": 1},
                "act_names": {"$addToSet": "$metadata.act_name"},
                "review_statuses": {"$addToSet": "$metadata.review_status"},
                "document_hashes": {"$addToSet": "$metadata.document_hash"},
                "document_keys": {"$addToSet": "$metadata.document_key"},
                "source_urls": {"$addToSet": "$metadata.source_url"},
                "sections": {"$addToSet": "$metadata.section_number"},
            }},
        ])
    ]
    if not rows:
        return {"found": False, "source_document": source_document}
    row = rows[0]
    row.pop("_id", None)
    row["found"] = True
    row["source_document"] = source_document
    local_path = _find_local_file(source_document)
    if local_path is not None:
        live_hash = _sha256(local_path)
        row["local_file"] = {
            "path": str(local_path),
            "live_sha256": live_hash,
            "hash_matches_db": live_hash in (row.get("document_hashes") or []),
        }
    else:
        row["local_file"] = None
    return row


async def build_manifest() -> dict[str, Any]:
    manifest: dict[str, Any] = {"targets": []}
    for label, source_document, requested_sections in _TARGETS:
        snapshot = await _document_snapshot(source_document)
        present_sections = set(str(s) for s in (snapshot.get("sections") or []) if s)
        missing = [s for s in requested_sections if s not in present_sections]
        manifest["targets"].append({
            "label": label,
            "requested_sections": list(requested_sections),
            "missing_sections": missing,
            "present_sections_checked": [s for s in requested_sections if s in present_sections],
            "document_snapshot": snapshot,
            "recommendation": (
                "GENUINE GAP, confirmed live -- do not fill with an unofficial document. "
                "Requires sourcing the official amendment/consolidated text from an authoritative "
                "government source (e.g. indiacode.nic.in, the relevant ministry's own site, or the "
                "Gazette of India) and explicit human review/approval via scripts/kb_review_cli.py "
                "before any of these sections can be cited."
                if missing else
                "All requested sections confirmed present under a verified section-number tag."
            ),
        })
    return manifest


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--json", action="store_true", help="emit the manifest as JSON only")
    args = parser.parse_args()

    configure_logging()
    await mongodb.connect()
    try:
        manifest = await build_manifest()
        if args.json:
            print(json.dumps(manifest, indent=2, default=str, ensure_ascii=False))
            return
        for target in manifest["targets"]:
            print(f"=== {target['label']} ===")
            snap = target["document_snapshot"]
            if not snap.get("found"):
                print(f"  NOT FOUND in the live corpus at all: {snap['source_document']!r}")
                continue
            print(f"  source_document: {snap['source_document']}")
            print(f"  document_hash(es): {snap.get('document_hashes')}")
            print(f"  document_key(s): {snap.get('document_keys')}")
            print(f"  act_name(s): {snap.get('act_names')}")
            print(f"  review_status(es): {snap.get('review_statuses')}")
            local = snap.get("local_file")
            print(f"  local file hash matches DB: {local['hash_matches_db'] if local else 'NO LOCAL FILE FOUND'}")
            print(f"  requested sections: {target['requested_sections']}")
            print(f"  confirmed PRESENT: {target['present_sections_checked'] or 'none'}")
            print(f"  confirmed MISSING: {target['missing_sections'] or 'none'}")
            print(f"  recommendation: {target['recommendation']}")
            print()
    finally:
        await mongodb.close()


if __name__ == "__main__":
    asyncio.run(main())
