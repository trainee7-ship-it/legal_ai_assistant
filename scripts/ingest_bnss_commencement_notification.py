"""Ingest the BNSS commencement notification (S.O. 848(E), 23 Feb 2024) as its own
official source, then (separately) publish it after a human-authorised verification.

    python scripts/ingest_bnss_commencement_notification.py ingest
    python scripts/ingest_bnss_commencement_notification.py verify --verified-by "<who/how>"

`ingest` goes through the project's official-source registry (`BNSS_COMMENCEMENT` in
`kb_official_source_sync.SOURCES`): live fetch from the MHA site, identity-token check,
the standard pipeline. The document lands `needs_review`, i.e. outside shared retrieval.
`verify` replaces its jurisdiction metadata through the existing admin path
(`update_jurisdiction_metadata`), which is what flips it to `approved`.
"""

from __future__ import annotations

import argparse
import asyncio
import json

from app.cache.redis_client import redis_client
from app.core.windows_runtime import repair_windows_host_env
from app.database.mongodb import mongodb
from app.models.collections import EMBEDDINGS_METADATA
from app.services.kb_ingestion_service import KnowledgeBaseIngestionService
from app.services.kb_official_source_sync import SOURCES, OfficialSourceSyncService

SOURCE = next(item for item in SOURCES if item.key == "BNSS_COMMENCEMENT")


async def main(command: str, verified_by: str | None) -> int:
    repair_windows_host_env()
    await mongodb.connect()
    await redis_client.connect()
    try:
        if command == "ingest":
            existing = await mongodb.db[EMBEDDINGS_METADATA].count_documents(
                {"metadata.document_key": SOURCE.document_key}
            )
            if existing:
                print(json.dumps({"status": "already_in_kb", "chunks": existing}))
                return 0
            result = await OfficialSourceSyncService().sync(SOURCE)
            print(json.dumps(result, default=str, indent=2))
            return 0 if result.get("status") in {"indexed_needs_review", "already_present"} else 2
        document = await mongodb.db["uploaded_documents"].find_one(
            {"metadata.document_key": SOURCE.document_key}
        )
        if document is None:
            print(json.dumps({"status": "not_ingested"}))
            return 2
        result = await KnowledgeBaseIngestionService().update_jurisdiction_metadata(
            str(document["_id"]),
            {
                "document_key": SOURCE.document_key,
                "issuing_level": "central",
                "applicability": "all_india",
                "jurisdiction_source_type": "notification",
                "source_url": SOURCE.url,
                "source_page_reference": (
                    "Gazette of India Extraordinary No. 809, 24 February 2024, "
                    "Part II Sec. 3(ii), p. 2 (CG-DL-E-24022024-252354)"
                ),
                "parent_reference": (
                    "Bharatiya Nagarik Suraksha Sanhita, 2023 (46 of 2023), section 1(3)"
                ),
                "version_label": SOURCE.version_label,
                "effective_from": "2024-02-23",
                "verification_status": "verified",
                "verified_by": verified_by,
                "metadata_provenance": "manual",
            },
        )
        print(json.dumps(result, default=str, indent=2))
        return 0
    finally:
        await redis_client.close()
        await mongodb.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["ingest", "verify"])
    parser.add_argument("--verified-by")
    args = parser.parse_args()
    if args.command == "verify" and not args.verified_by:
        parser.error("verify requires --verified-by")
    raise SystemExit(asyncio.run(main(args.command, args.verified_by)))
