from typing import Any

from app.models.collections import EMBEDDINGS_METADATA, UPLOADED_DOCUMENTS
from app.repositories.base import MongoRepository


class DocumentRepository(MongoRepository):
    collection_name = UPLOADED_DOCUMENTS


class EmbeddingMetadataRepository(MongoRepository):
    collection_name = EMBEDDINGS_METADATA

    async def upsert_chunk(self, chunk_id: str, payload: dict[str, Any]) -> None:
        await self.collection.update_one({"_id": chunk_id}, {"$set": payload}, upsert=True)

    async def list_unowned_documents(self) -> list[dict[str, Any]]:
        """Part 45/46 stamp `owner_session_id`/`owner_user_id` at ingest, but
        documents indexed BEFORE those fixes shipped (flagged, never fixed,
        in [[project_part45_per_user_document_isolation]]) have neither
        field at all -- structurally indistinguishable from a deliberately
        global/curated document, since both cases just have the field
        absent. `metadata.ownership_reviewed` (new) is how an admin marks
        "yes, I looked at this one and it's meant to stay global" so it
        stops showing up here after review, without needing to fabricate an
        owner that was never actually recorded.
        """
        pipeline: list[dict[str, Any]] = [
            {
                "$match": {
                    "metadata.owner_session_id": {"$exists": False},
                    "metadata.owner_user_id": {"$exists": False},
                    "metadata.ownership_reviewed": {"$ne": True},
                }
            },
            {
                "$group": {
                    "_id": "$metadata.source_document",
                    "chunk_count": {"$sum": 1},
                }
            },
            {"$sort": {"_id": 1}},
        ]
        return [
            {"source_document": doc["_id"], "chunk_count": doc["chunk_count"]}
            async for doc in self.collection.aggregate(pipeline)
        ]

    async def assign_document_ownership(
        self, source_document: str, owner_user_id: str | None
    ) -> int:
        """Bulk-updates every chunk of one source document. Always sets
        `ownership_reviewed` (an admin looked at this document either way),
        and additionally sets `owner_user_id` when the admin supplied one --
        e.g. an admin who knows, from outside this system, who actually
        uploaded it. Omitting `owner_user_id` is an explicit, recorded
        decision that this document stays globally visible, replacing the
        previous SILENT default of "absent field = accidentally global
        forever."
        """
        updates: dict[str, Any] = {"metadata.ownership_reviewed": True}
        if owner_user_id:
            updates["metadata.owner_user_id"] = owner_user_id
        result = await self.collection.update_many(
            {"metadata.source_document": source_document}, {"$set": updates}
        )
        return result.modified_count

    async def promote_reviewed_document(
        self,
        source_document: str,
        document_hash: str,
        *,
        reviewer: str,
        note: str,
    ) -> int:
        """Moves every chunk of ONE exact (`source_document`, `document_hash`)
        pair from `needs_review`/unset into human-reviewed `approved`.

        `document_hash` is part of the FILTER, not just recorded -- if the
        file was re-ingested since the review manifest was produced (a new
        `document_hash`), this matches zero chunks and `modified_count` is 0,
        which the caller (`scripts/kb_review_cli.py`) treats as a hard
        refusal rather than a silent no-op. There is deliberately no
        "approve every needs_review document" equivalent of this method --
        every call names one exact document.
        """
        result = await self.collection.update_many(
            {"metadata.source_document": source_document, "metadata.document_hash": document_hash},
            {
                "$set": {
                    "metadata.review_status": "approved",
                    "metadata.verification_status": "verified",
                    "metadata.verified_by": reviewer,
                    "metadata.review_reasons": [],
                    "metadata.human_review_note": note,
                },
                "$currentDate": {"metadata.last_verified_at": True},
            },
        )
        return result.modified_count

    async def quarantine_document(
        self,
        source_document: str,
        document_hash: str,
        *,
        reviewer: str,
        reason: str,
    ) -> int:
        """Counterpart to `promote_reviewed_document`: marks every chunk of
        one exact (`source_document`, `document_hash`) pair `rejected` so it
        is excluded from retrieval the same way `needs_review` already is
        (see `app.rag.kb_jurisdiction.shared_retrieval_filters`), without
        deleting anything -- a rejection can be revisited later the same way
        `needs_review` can be approved later.
        """
        result = await self.collection.update_many(
            {"metadata.source_document": source_document, "metadata.document_hash": document_hash},
            {
                "$set": {
                    "metadata.review_status": "rejected",
                    "metadata.verification_status": "unverified",
                    "metadata.verified_by": reviewer,
                    "metadata.review_reasons": [reason],
                    "metadata.human_review_note": reason,
                },
                "$currentDate": {"metadata.last_verified_at": True},
            },
        )
        return result.modified_count
