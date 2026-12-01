import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import structlog
from fastapi import UploadFile

from app.core.config import settings
from app.core.constants import ALLOWED_UPLOAD_EXTENSIONS
from app.core.exceptions import BadRequestError, ForbiddenError, NotFoundError
from app.drafting.localized_dates import MONTH_WORD_TO_NUMBER, parse_localized_date
from app.entity_extraction.extractor import EntityExtractor
from app.llm.base import ChatMessage, LLMProvider
from app.llm.deadline import call_with_hard_timeout
from app.llm.factory import LLMFactory
from app.memory.store import ConversationMemoryStore
from app.observability.metrics import metrics
from app.rag.loader import DocumentLoader
from app.rag.pipeline import IndexingPipeline
from app.recommendation.engine import LawyerRecommendationEngine
from app.repositories.documents import DocumentRepository, EmbeddingMetadataRepository
from app.schemas.common import LawyerRecommendation
from app.schemas.document import (
    AnalyzedClause,
    DocumentAnalysisRequest,
    DocumentAnalysisResponse,
    DocumentTimelineEvent,
    UploadResponse,
)
from app.services.document_analysis_cache import (
    SectionCache,
    analysis_key,
    config_fingerprint,
    content_hash,
    document_analysis_cache,
)
from app.services.document_analysis_pipeline import (
    DocumentAnalysisPipeline,
    PipelineOutcome,
    SegmentCache,
    add_scanned_clauses,
    format_pages,
)
from app.services.document_lifecycle import (
    DocumentCleanupError,
    DocumentLifecycle,
    retention_expiry,
)
from app.services.document_security import (
    ScreenResult,
    fence_for_prompt,
    notice_for_pages,
    screen_blocks,
)
from app.services.document_text import TextBlock, blocks_from_text, locate_page
from app.services.phase3 import AuditService
from app.utils.malware_scan import ClamAVScanner, MalwareScanner
from app.utils.prompt_security import PromptInjectionScanner
from app.utils.upload_signature import content_matches_extension
from app.utils.upload_storage import write_upload

log = structlog.get_logger(__name__)

# Shown whenever the result is NOT a complete AI analysis. The fallback wording
# is deliberately blunt: basic extraction must never read as a legal analysis.
FALLBACK_WARNING = (
    "AI analysis is currently unavailable. This result contains basic document extraction only "
    "and is not a complete AI legal analysis."
)
PARTIAL_WARNING = (
    "This is a partial AI analysis: some parts of the document could not be analysed. "
    "See the limitations before relying on it."
)
_KNOWN_ERROR_KINDS = {
    "timeout",
    "rate_limit",
    "http_error",
    "auth",
    "not_found",
    "deadline_exhausted",
    "provider_error",
    "not_configured",
}
_FAILURE_REASON = {
    "timeout": "the AI provider timed out",
    "rate_limit": "the AI provider is rate limiting requests",
    "http_error": "the AI provider returned an error",
    "auth": "the AI provider rejected the credentials",
    "not_found": "the AI model was not found",
    "not_configured": "no AI provider is configured",
    "deadline_exhausted": "the request time budget ran out",
    "time_budget": "the request time budget ran out",
    "provider_error": "the AI provider reported an error",
    "malformed_output": "the AI returned an unreadable reply",
    "empty_response": "the AI returned an empty reply",
    "exception": "an internal error occurred",
    "segment_cap": "the document exceeds the per-document section limit",
}


@dataclass(frozen=True)
class StagedUpload:
    """A validated, scanned upload sitting on disk, not yet indexed."""

    path: Path
    original_filename: str


def _page_of(metadata: dict[str, Any]) -> int | None:
    try:
        value = metadata.get("page_number")
        if value is None:
            return None
        page = int(value)
    except (TypeError, ValueError):
        return None
    return page if page >= 1 else None


def _confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.5


# Risk/clause signal words the naive keyword scan below looks for. Kept
# intentionally broader than the original ["penalty", "breach", "default",
# "liability", "termination"] list, which missed extremely common risk
# phrasing in real contracts (a no-refund-under-any-circumstances deposit
# clause, a landlord's unilateral entry-without-notice right, forfeiture on
# early exit) -- confirmed directly against a test document containing
# exactly those clauses, which the original list caught none of.
_CLAUSE_TERMS = [
    "termination",
    "payment",
    "penalty",
    "liability",
    "jurisdiction",
    "notice",
    "deposit",
    "rent",
]
_RISK_TERMS = [
    "penalty",
    "breach",
    "default",
    "liability",
    "liable",
    "termination",
    "forfeit",
    "waive",
    "waives",
    "without notice",
    "without prior notice",
    "sole discretion",
    "non-refundable",
    "not be liable",
    "indemnify",
    "disclaim",
]


def ensure_document_access(
    metadata: dict[str, Any], authenticated_user_id: str | None, session_id: str | None
) -> None:
    """Part 46 "Authenticated User Ownership": global -> anyone;
    `owner_user_id` set -> only that exact authenticated user, from any
    session; `owner_session_id`-only set (Part 45-era, or an anonymous
    upload) and no `owner_user_id` -> only that exact session -- mirrors
    the same three-way visibility logic `ChatService._prepare_rag_context`
    applies via the retrieval filter, just as a direct check here since
    this is a single-document lookup, not a retrieval scan.

    Module-level so the document-review and comparison workflows can call
    exactly this rule rather than approximating it: "may this person see
    this document" must have one answer in this codebase.
    """
    owner_user_id = metadata.get("owner_user_id")
    owner_session_id = metadata.get("owner_session_id")
    if not owner_user_id and not owner_session_id:
        return
    if owner_user_id:
        if authenticated_user_id and authenticated_user_id == owner_user_id:
            return
        raise ForbiddenError("You do not have access to this document.")
    if settings.ownerless_records_fail_closed:
        # A private upload with no account owner: knowing its session is not proof.
        raise ForbiddenError("You do not have access to this document.")
    if session_id and session_id == owner_session_id:
        return
    raise ForbiddenError("You do not have access to this document.")


class DocumentService:
    def __init__(
        self, llm: LLMProvider | None = None, scanner: MalwareScanner | None = None
    ) -> None:
        self.pipeline = IndexingPipeline(loader=DocumentLoader(handwriting=True))
        self.documents = DocumentRepository()
        self.embeddings = EmbeddingMetadataRepository()
        self.recommendations = LawyerRecommendationEngine()
        self.memory = ConversationMemoryStore()
        self.llm = llm or LLMFactory.create_resilient(
            timeout_seconds=settings.document_llm_timeout_seconds
        )
        self.entities = EntityExtractor()
        self.scanner = scanner or ClamAVScanner()
        self.prompt_scanner = PromptInjectionScanner()
        self._lifecycle: DocumentLifecycle | None = None

    async def delete_owned(
        self,
        document_id: str,
        authenticated_user_id: str | None = None,
        session_id: str | None = None,
    ) -> int:
        """Permanently removes one uploaded document: every indexed chunk
        (Mongo and the BM25 mirror, via `delete_version_chunks` -- the SAME
        method `IndexingPipeline`'s own reindex-cleanup path already uses,
        rather than a second, independently-written deletion query that
        could drift from it) and the document record itself. Returns the
        number of chunks removed.

        PDF Q&A acceptance pass (2026-09-12): there was previously no way
        for a user to delete an uploaded document at all -- `DELETE
        /session`/`DELETE /me/data` (`app/services/user_data.py`) erase
        conversation memory and chat history, never indexed document
        content, so a "deleted" document's text and page evidence stayed
        fully queryable indefinitely.

        Ownership-checked exactly like every other document-reading path
        (`ensure_document_access`), against the SAME `owner_user_id`/
        `owner_session_id` fields `IndexingPipeline.index_file` writes onto
        the document record itself (not just its chunks) -- `NotFoundError`
        and `ForbiddenError` are deliberately distinguished, the same
        convention `document_insight.load_document` already uses.
        """
        document = await self.documents.find_by_id(document_id)
        if document is None:
            raise NotFoundError("That document is not available.")
        self._ensure_document_access(document, authenticated_user_id, session_id)
        report = await self.lifecycle.purge(document_id, document)
        if not report.complete:
            # Never claim success while cleanup is outstanding. The document is
            # already withdrawn from retrieval; the record stays so the delete
            # can be retried (by the user, or by the retention sweeper).
            raise DocumentCleanupError(
                "The document was withdrawn but its deletion is not finished. "
                "Please retry; nothing is reported as deleted until cleanup completes.",
                {"incomplete_steps": report.failed},
            )
        deleted_chunks = report.chunks_deleted
        await AuditService().record(
            actor_user_id=authenticated_user_id,
            action="document_deleted",
            resource_type="uploaded_document",
            resource_id=document_id,
            details={"session_id": session_id or "", "chunks_deleted": str(deleted_chunks)},
        )
        return deleted_chunks

    async def set_active(
        self, session_id: str, document_id: str, authenticated_user_id: str | None
    ) -> dict[str, Any]:
        """Makes `document_id` the document this conversation is about, replacing
        the implicit "most recently uploaded" rule with an explicit choice.

        The caller must be allowed to see the document (the one ownership rule),
        and the document is added to this conversation's list if it came from
        another session of the same account. Never selects a document the caller
        does not own, and never a shared knowledge-base document."""
        record = await self.documents.find_by_id(document_id)
        if (
            record is None
            or record.get("deletion_state")
            or not (record.get("owner_user_id") or record.get("owner_session_id"))
        ):
            raise NotFoundError("That document is not available.")
        self._ensure_document_access(record, authenticated_user_id, session_id)
        memory = await self.memory.load(session_id)
        listed = [
            item
            for item in (memory.get("uploaded_documents") or [])
            if isinstance(item, dict) and item.get("document_id")
        ]
        filename = str(record.get("original_filename") or record.get("filename") or "document")
        if not any(item["document_id"] == document_id for item in listed):
            listed.append(
                {
                    "document_id": document_id,
                    "filename": filename,
                    "language": record.get("detected_language"),
                    "uploaded_at": datetime.now(UTC).isoformat(),
                }
            )
        await self.memory.update(
            session_id, last_uploaded_document_id=document_id, uploaded_documents=listed[-10:]
        )
        return {"active_document_id": document_id, "filename": filename}

    @property
    def lifecycle(self) -> DocumentLifecycle:
        """Built on first use from this service's own repositories, so a test
        (or caller) that swaps `documents`/`pipeline` beforehand is honoured."""
        if self._lifecycle is None:
            self._lifecycle = DocumentLifecycle(
                documents=self.documents, vector_store=self.pipeline.vector_store
            )
        return self._lifecycle

    async def list_owned(
        self,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """List only the caller's private uploads; never enumerate shared KB files."""
        if user_id:
            query: dict[str, Any] = {"owner_user_id": user_id}
        elif session_id:
            await self.memory.check_access(session_id, None)
            query = {"owner_user_id": None, "owner_session_id": session_id}
        else:
            return []
        projection = {
            "_id": 1,
            "filename": 1,
            "original_filename": 1,
            "detected_language": 1,
            "chunk_count": 1,
            "index_status": 1,
            "created_at": 1,
            "updated_at": 1,
            "expires_at": 1,
        }
        return [
            {
                "document_id": str(item["_id"]),
                # Security/correctness finding K2: prefer the caller's own
                # uploaded filename over the internal storage-key-derived
                # one -- `original_filename` is absent on documents indexed
                # before this field existed, so this stays a safe,
                # backward-compatible fallback rather than a hard migration.
                "filename": item.get("original_filename") or item.get("filename", "document"),
                "detected_language": item.get("detected_language"),
                "chunks_indexed": int(item.get("chunk_count") or 0),
                "status": item.get("index_status", "unknown"),
                "created_at": item.get("created_at"),
                "updated_at": item.get("updated_at"),
                # When this temporary upload will be removed automatically;
                # `None` for a document kept until its owner deletes it.
                "expires_at": item.get("expires_at"),
            }
            async for item in self.documents.collection.find(
                {**query, "deletion_state": {"$exists": False}}, projection
            ).sort("created_at", -1)
        ]

    async def upload_and_index(
        self,
        file: UploadFile,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> UploadResponse:
        staged = await self.stage_upload(file)
        return await self.index_staged(staged, session_id=session_id, user_id=user_id)

    async def stage_upload(self, file: UploadFile) -> "StagedUpload":
        """Receives, validates and malware-scans an upload, leaving it on disk
        ready to index. Split from indexing so an asynchronous job can reject a
        bad file immediately (a 4xx to the caller) and only then run the slow
        part in the background."""
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
            raise BadRequestError(f"Unsupported upload type: {suffix}")
        settings.upload_storage_dir.mkdir(parents=True, exist_ok=True)
        destination = settings.upload_storage_dir / f"{uuid4()}{suffix}"
        await write_upload(file, destination)
        if not content_matches_extension(destination, suffix):
            destination.unlink(missing_ok=True)
            raise BadRequestError(f"Upload rejected: file content does not match {suffix}.")
        try:
            await self.scanner.scan(destination)
        except ValueError as exc:
            # Never index or retain a file that failed the scan -- mirrors
            # the admin KB-ingestion path (`kb_automation.ClamAVScanner`
            # usage), which previously was the only upload path with any
            # malware scanning; `/upload` had extension/size checks only.
            destination.unlink(missing_ok=True)
            raise BadRequestError(f"Upload rejected: {exc}") from exc
        return StagedUpload(destination, file.filename or destination.name)

    async def index_staged(
        self,
        staged: "StagedUpload",
        session_id: str | None = None,
        user_id: str | None = None,
        *,
        keep_file_on_failure: bool = False,
    ) -> UploadResponse:
        """Indexes a staged upload. `keep_file_on_failure` is for background
        jobs, which retain the file so a failed job can be retried; every other
        caller removes it, as before."""
        destination = staged.path
        # Part 45 "Per-User Document Isolation": no `session_id` (any caller
        # that isn't the chat UI -- scripts, admin tooling, tests) means this
        # document has no owner and stays globally visible, matching every
        # document's behavior before this field existed. Not required/
        # enforced -- see the plan's rationale for keeping it optional.
        # Part 46 "Authenticated User Ownership": `user_id` is the
        # JWT-verified identity from the route's `Depends(get_current_user_id)`
        # (`None` for an anonymous upload) -- authoritative when present,
        # never a client-supplied value.
        try:
            document_id, language, chunks = await self.pipeline.index_file(
                destination,
                owner_session_id=session_id,
                owner_user_id=user_id,
                original_filename=staged.original_filename,
            )
        except Exception:
            # QA pass 2026-10-05: an invalid/corrupted PDF (or any other
            # `index_file` failure, e.g. `BadRequestError` from
            # `DocumentLoader._load_pdf`) left the already-written upload
            # sitting in `upload_storage_dir` forever -- nothing downstream
            # of this method ever cleans up a file whose indexing never
            # completed. Mirrors the scan-failure cleanup immediately above:
            # never retain a file this request did not successfully index,
            # whatever the reason. Re-raises unchanged -- this only adds
            # cleanup, the error itself (and its type/message) is untouched.
            if not keep_file_on_failure:
                destination.unlink(missing_ok=True)
            raise
        # Part 51 "Uploaded Document Conversation Context": remembered only
        # after indexing has genuinely succeeded (every failure path above --
        # bad extension, over the size limit, or an exception from
        # `index_file` itself -- returns/raises before this line), and only
        # when there's a conversation session to remember it FOR.
        if session_id:
            # `uploaded_documents` is the LIST of everything this conversation
            # has uploaded, alongside the single most-recent id. The list is
            # what makes "compare these two agreements" and "which document
            # did you mean?" possible at all -- with only the latest id, a
            # second upload silently replaced the first and the user had no
            # way to refer back to it except by re-uploading.
            existing = await self.memory.load(session_id)
            documents = [
                item
                for item in (existing.get("uploaded_documents") or [])
                if isinstance(item, dict) and item.get("document_id") != document_id
            ]
            documents.append(
                {
                    "document_id": document_id,
                    "filename": staged.original_filename,
                    "language": language,
                    "uploaded_at": datetime.now(UTC).isoformat(),
                }
            )
            await self.memory.update(
                session_id,
                last_uploaded_document_id=document_id,
                # Bounded: a conversation that uploads dozens of files still
                # only needs the recent ones to be referable by name.
                uploaded_documents=documents[-10:],
            )
        expires_at = retention_expiry(user_id)
        if expires_at is not None:
            try:
                await self.documents.update_by_id(
                    document_id, {"expires_at": expires_at, "retention_policy": "session_upload"}
                )
            except Exception as exc:  # noqa: BLE001 - expiry is a safeguard; the upload itself succeeded
                log.warning("document_expiry_not_recorded", error_type=type(exc).__name__)
        metadata = chunks[0].metadata if chunks else {}
        warnings: list[str] = []
        if metadata.get("ocr_degraded") and not (
            metadata.get("ocr_low_confidence_pages") or metadata.get("ocr_failed_pages")
        ):
            # Previously this was silent: a scanned PDF whose OCR was
            # unavailable/disabled or added nothing over its near-empty
            # embedded text layer got indexed anyway, and the only trace was
            # a server-side log line -- the user had no way to know their
            # document was effectively ingested blank and would get poor or
            # empty answers back. See `DocumentLoader._load_pdf`.
            reason = metadata.get("ocr_degraded_reason")
            detail_by_reason = {
                "ocr_disabled": "OCR is currently disabled on this server, so no text could be extracted from it.",
                "ocr_unavailable": "the OCR engine needed to read scans is unavailable right now.",
                "ocr_no_improvement": "OCR ran but could not extract meaningful text from the scan quality.",
                "ocr_low_confidence": "OCR ran but had low confidence reading it -- it may be in a script this "
                "server's OCR isn't tuned for, or the scan quality is poor.",
            }
            fallback_detail = "it could not be read reliably."
            detail = (
                detail_by_reason.get(reason, fallback_detail)
                if isinstance(reason, str)
                else fallback_detail
            )
            warnings.append(
                f"'{staged.original_filename}' looks like a scanned document, but {detail} "
                "Answers based on this document may be incomplete or missing -- consider uploading a "
                "clearer scan or a text-based version."
            )
        warnings.extend(self._ocr_page_warnings(staged.original_filename, metadata))
        return UploadResponse(
            document_id=document_id,
            filename=staged.original_filename,
            status="indexed",
            chunks_indexed=len(chunks),
            detected_language=language,
            metadata=metadata,
            warnings=warnings,
        )

    @staticmethod
    def _ocr_page_warnings(filename: str, metadata: dict[str, Any]) -> list[str]:
        """Page-specific notices about what OCR could not read well. The quality
        figures are estimates, and the wording says so."""
        failed = [p for p in metadata.get("ocr_failed_pages") or [] if isinstance(p, int)]
        low = [p for p in metadata.get("ocr_low_confidence_pages") or [] if isinstance(p, int)]
        notes: list[str] = []
        if failed:
            notes.append(
                f"'{filename}': no text could be read from {format_pages(failed)}. Answers cannot "
                "draw on those pages; upload a clearer scan of them."
            )
        if low:
            notes.append(
                f"'{filename}': {format_pages(low)} had low OCR confidence (an estimate). Check "
                "names, dates and amounts from those pages against the original."
            )
        return notes

    async def analyze(
        self,
        request: DocumentAnalysisRequest,
        authenticated_user_id: str | None = None,
    ) -> DocumentAnalysisResponse:
        blocks, document_meta = await self._load_blocks(request, authenticated_user_id)
        if not blocks:
            raise BadRequestError("Provide document_id or text for analysis.")
        # An uploaded document's text goes straight into an LLM prompt below --
        # previously the only unguarded LLM-input path. The document is untrusted
        # DATA: suspicious passages are screened per paragraph under
        # `settings.document_injection_policy` rather than refusing the whole
        # document over one sentence (see `document_security`).
        screened = screen_blocks(blocks, settings.document_injection_policy, self.prompt_scanner)
        if screened.findings:
            log.warning(
                "document_injection_screened",
                document_id=request.document_id,
                policy=settings.document_injection_policy,
                pages=screened.pages,
                paragraphs=len(screened.findings),
                excluded=screened.excluded,
            )
        blocks = screened.blocks
        if not blocks:
            raise BadRequestError("The document has no text left to analyze after screening.")
        text = "\n\n".join(block.text for block in blocks)
        language = request.language or "the document's language"

        cache_key = self._analysis_cache_key(request, document_meta, blocks)
        if cache_key is not None:
            cached = await self._cache_get(request, cache_key)
            if cached is not None:
                return cached

        entity_result = await self.entities.extract(text, request.language)
        timeline = self._extract_timeline(text, request.language)
        recommendation = await self.recommendations.recommend("Document Analysis", "General Law")

        async def _run() -> DocumentAnalysisResponse:
            outcome = await self._run_pipeline(request, document_meta, screened, language)
            limitations = [
                *screened.limitations(settings.document_injection_policy),
                *self._ocr_limitations(document_meta),
            ]
            response = self._build_response(
                text, request, recommendation, entity_result.entities, timeline, outcome, blocks
            )
            response.limitations = [*response.limitations, *limitations]
            return response

        if cache_key is None:
            return await _run()
        return await self._cache_compute(request, cache_key, _run)

    async def _load_blocks(
        self, request: DocumentAnalysisRequest, authenticated_user_id: str | None
    ) -> tuple[list[TextBlock], dict[str, Any]]:
        """The document's text as page-tagged blocks, plus its document-level
        metadata. Ownership is checked here, before any text is used."""
        if request.document_id:
            # Bug fix: this previously set `text` to `str(document["metadata"])`
            # -- a repr of the metadata dict, not the document's actual
            # content -- so every analysis (summary, risks, clauses) ran over
            # a metadata dump instead of the document. The real text lives in
            # the chunks this document was split into at indexing time.
            cursor = self.embeddings.collection.find(
                {"document_id": request.document_id},
                {"text": 1, "metadata": 1, "chunk_index": 1},
            )
            rows = [chunk async for chunk in cursor]
            # Part 46 "Authenticated User Ownership": closes the gap flagged
            # as a remaining risk in Part 45 -- this lookup previously had no
            # ownership check at all, unlike the RAG-retrieval path. Ownership
            # fields are document-wide, so the first chunk's metadata is
            # representative of the whole document.
            if rows:
                metadata = rows[0].get("metadata") or {}
                self._ensure_document_access(metadata, authenticated_user_id, request.session_id)
                # A stored document being read back is the actual
                # access event worth a trail (a raw pasted `text` is never
                # persisted, so there is nothing to have "accessed").
                await AuditService().record(
                    actor_user_id=authenticated_user_id,
                    action="document_accessed",
                    resource_type="uploaded_document",
                    resource_id=request.document_id,
                    details={"session_id": request.session_id or ""},
                )
                # Chunk order is document order. A cursor gives no such
                # guarantee, and an out-of-order read would put the end of the
                # agreement first.
                rows.sort(key=lambda row: int(row.get("chunk_index") or 0))
                blocks = [
                    TextBlock(
                        str(row.get("text", "")),
                        _page_of(row.get("metadata") or {}),
                    )
                    for row in rows
                    if str(row.get("text", "")).strip()
                ]
                return blocks, metadata
        pasted = (request.text or "").strip()
        if not pasted:
            return [], {}
        return blocks_from_text(pasted, settings.document_analysis_max_chars), {}

    async def _run_pipeline(
        self,
        request: DocumentAnalysisRequest,
        document_meta: dict[str, Any],
        screened: ScreenResult,
        language: str,
    ) -> PipelineOutcome:
        blocks = fence_for_prompt(screened.blocks)
        pipeline = DocumentAnalysisPipeline(
            self._call_json,
            notice_for=lambda segment: notice_for_pages(screened.findings, segment.pages),
            segment_cache=self._segment_cache(request, document_meta, screened.blocks, language),
        )
        return await pipeline.run(blocks, document_type=request.analysis_type, language=language)

    async def _call_json(self, prompt: str, label: str) -> tuple[dict[str, Any] | None, str | None]:
        """One bounded model call returning parsed JSON or a failure KIND.

        Failures are classified, never swallowed: callers decide whether to
        retry (timeouts, rate limits, malformed output) or give up. Only the
        kind and provider are logged -- never the prompt or the reply, which
        contain the user's document.
        """
        try:
            response = await call_with_hard_timeout(
                self.llm.chat([ChatMessage(role="user", content=prompt)], temperature=0.0),
                fallback_seconds=settings.document_llm_timeout_seconds + 10,
            )
        except TimeoutError:
            log.warning("document_llm_failed", label=label, kind="timeout", source="hard_timeout")
            return None, "timeout"
        except Exception as exc:  # noqa: BLE001 - analysis must degrade, never 500, on a provider bug
            log.warning(
                "document_llm_failed", label=label, kind="exception", error_type=type(exc).__name__
            )
            return None, "exception"
        if response.error:
            kind = (
                response.error_kind
                if response.error_kind in _KNOWN_ERROR_KINDS
                else "provider_error"
            )
            log.warning(
                "document_llm_failed",
                label=label,
                kind=kind,
                provider=response.provider,
                model=response.model,
            )
            return None, kind
        content = response.content.strip()
        if not content:
            log.warning("document_llm_failed", label=label, kind="empty_response")
            return None, "empty_response"
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
        try:
            parsed = json.loads(content)
        except ValueError:
            log.warning("document_llm_failed", label=label, kind="malformed_output")
            return None, "malformed_output"
        if not isinstance(parsed, dict):
            log.warning("document_llm_failed", label=label, kind="malformed_output")
            return None, "malformed_output"
        return parsed, None

    def _build_response(
        self,
        text: str,
        request: DocumentAnalysisRequest,
        recommendation: LawyerRecommendation,
        entities: dict[str, Any],
        timeline: list[DocumentTimelineEvent],
        outcome: PipelineOutcome,
        blocks: Sequence[TextBlock],
    ) -> DocumentAnalysisResponse:
        hits = [hit.as_dict() for hit in outcome.critical_clauses]
        if outcome.findings is None:
            response = self._fallback_analysis(text, request, recommendation, entities, timeline)
            response.structured_data["critical_clauses"] = hits
            response.important_clauses = add_scanned_clauses(
                response.important_clauses, [], outcome.critical_clauses
            )
            response.analysis_status = "fallback"
            response.analysis_method = "deterministic_extraction"
            response.warning = FALLBACK_WARNING
            response.coverage = outcome.coverage
            response.limitations = [
                *outcome.limitations,
                *self._failure_limitations(outcome.failure_kinds),
            ]
            return response

        findings = outcome.findings
        clauses = self._valid_clauses(findings.pop("analyzed_clauses", []))
        model_timeline = self._valid_timeline(findings.get("timeline", []))
        important_clauses = findings.get("important_clauses", [])
        if outcome.method == "llm_single_pass":
            important_clauses = add_scanned_clauses(
                important_clauses, [clause.text for clause in clauses], outcome.critical_clauses
            )
        structured = {
            **findings["structured_data"],
            "analysis_type": request.analysis_type,
            "entities": entities,
            "critical_clauses": hits,
        }
        status = outcome.status
        warning: str | None = None
        if status == "partial":
            warning = PARTIAL_WARNING
        response = DocumentAnalysisResponse(
            executive_summary=str(findings["executive_summary"]),
            legal_summary=str(findings["legal_summary"]),
            important_clauses=important_clauses,
            important_dates=findings["important_dates"],
            important_names=findings["important_names"],
            important_sections=findings["important_sections"],
            key_risks=findings["key_risks"],
            action_items=findings["action_items"],
            missing_information=findings["missing_information"],
            structured_data=structured,
            sources=[],
            recommended_lawyer=recommendation,
            confidence=_confidence(findings.get("confidence")),
            analyzed_clauses=clauses,
            timeline=timeline or model_timeline,
            analysis_status=status,  # type: ignore[arg-type]
            analysis_method=outcome.method,
            warning=warning,
            limitations=list(outcome.limitations),
            coverage=outcome.coverage,
        )
        for clause in response.analyzed_clauses:
            if clause.page is None:
                clause.page = locate_page(blocks, clause.text)
        return response

    @staticmethod
    def _valid_clauses(raw: Any) -> list[AnalyzedClause]:
        clauses: list[AnalyzedClause] = []
        for item in raw if isinstance(raw, list) else []:
            try:
                clauses.append(AnalyzedClause.model_validate(item))
            except ValueError:
                continue
        return clauses

    @staticmethod
    def _valid_timeline(raw: Any) -> list[DocumentTimelineEvent]:
        events: list[DocumentTimelineEvent] = []
        for item in raw if isinstance(raw, list) else []:
            try:
                events.append(DocumentTimelineEvent.model_validate(item))
            except ValueError:
                continue
        return events

    @staticmethod
    def _failure_limitations(kinds: list[str]) -> list[str]:
        reasons = sorted({_FAILURE_REASON.get(kind, "an unexpected error") for kind in kinds})
        if not reasons:
            return []
        return [f"The AI model could not be used for this document ({'; '.join(reasons)})."]

    @staticmethod
    def _ocr_limitations(metadata: dict[str, Any]) -> list[str]:
        """What the upload's OCR step already knows about unreliable pages."""
        notes: list[str] = []
        failed = [p for p in metadata.get("ocr_failed_pages") or [] if isinstance(p, int)]
        low = [p for p in metadata.get("ocr_low_confidence_pages") or [] if isinstance(p, int)]
        if failed:
            notes.append(
                f"Text could not be read from {format_pages(failed)} (OCR failed); anything on "
                "those pages is missing from this analysis."
            )
        if low:
            notes.append(
                f"{format_pages(low).capitalize()} had low OCR confidence (estimated); names, dates and "
                "amounts there may be misread. Verify them against the original document."
            )
        if metadata.get("ocr_degraded") and not (failed or low):
            reason = metadata.get("ocr_degraded_reason")
            notes.append(
                "This looks like a scanned document and its text could not be read reliably"
                + (f" ({reason})." if isinstance(reason, str) else ".")
                + " Verify important text against the original."
            )
        return notes

    # -- caching (see `document_analysis_cache`) ---------------------------
    #
    # Only a stored document is cached (pasted text has no identity to key on),
    # and only AFTER `_load_blocks` has checked ownership.

    def _analysis_cache_key(
        self,
        request: DocumentAnalysisRequest,
        document_meta: dict[str, Any],
        blocks: list[TextBlock],
    ) -> str | None:
        if not request.document_id or not document_analysis_cache.enabled:
            return None
        return analysis_key(
            request.document_id,
            content_hash([block.text for block in blocks]),
            config_fingerprint(request.analysis_type, request.language or ""),
        )

    async def _cache_get(
        self, request: DocumentAnalysisRequest, key: str
    ) -> DocumentAnalysisResponse | None:
        value = await document_analysis_cache.get(key)
        if value is None:
            return None
        try:
            response = DocumentAnalysisResponse.model_validate(value)
        except ValueError:
            return None
        metrics.increment("document_analysis_cache_hit")
        response.cached = True
        return response

    async def _cache_compute(
        self,
        request: DocumentAnalysisRequest,
        key: str,
        compute: Callable[[], Awaitable[DocumentAnalysisResponse]],
    ) -> DocumentAnalysisResponse:
        async def _as_dict() -> dict[str, Any]:
            return (await compute()).model_dump(mode="json")

        value, from_cache = await document_analysis_cache.get_or_compute(
            str(request.document_id),
            key,
            _as_dict,
            cacheable=lambda result: result.get("analysis_status") == "completed",
        )
        response = DocumentAnalysisResponse.model_validate(value)
        response.cached = from_cache
        return response

    def _segment_cache(
        self,
        request: DocumentAnalysisRequest,
        document_meta: dict[str, Any],
        blocks: list[TextBlock],
        language: str,
    ) -> SegmentCache | None:
        if not request.document_id or not document_analysis_cache.enabled:
            return None
        return SectionCache(
            document_analysis_cache,
            request.document_id,
            content_hash([block.text for block in blocks]),
            config_fingerprint(request.analysis_type, request.language or ""),
        )

    def _fallback_analysis(
        self,
        text: str,
        request: DocumentAnalysisRequest,
        recommendation: LawyerRecommendation,
        entities: dict[str, Any],
        timeline: list[DocumentTimelineEvent],
    ) -> DocumentAnalysisResponse:
        return DocumentAnalysisResponse(
            executive_summary=text[:600],
            legal_summary="The document was parsed and should be reviewed with the cited source context before action.",
            important_clauses=self._find_lines(text, _CLAUSE_TERMS),
            important_dates=self._find_dates(text),
            important_names=entities.get("person_name", []),
            important_sections=self._find_lines(text, ["section", "article", "clause"]),
            key_risks=self._find_lines(text, _RISK_TERMS),
            action_items=[
                "Verify document authenticity.",
                "Preserve the original copy.",
                "Consult a qualified advocate.",
            ],
            missing_information=[
                "Jurisdiction and execution details should be verified if absent."
            ],
            structured_data={
                "analysis_type": request.analysis_type,
                "analysis_source": "deterministic_fallback",
                "entities": entities,
            },
            sources=[],
            recommended_lawyer=recommendation,
            confidence=0.64,
            timeline=timeline,
            analysis_status="fallback",
            analysis_method="deterministic_extraction",
            warning=FALLBACK_WARNING,
        )

    def _extract_timeline(self, text: str, language: str | None) -> list[DocumentTimelineEvent]:
        date_pattern = re.compile(
            r"(?:\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b|\b\d{1,2}\s+(?:[A-Za-z]+|"
            + "|".join(re.escape(month) for month in MONTH_WORD_TO_NUMBER)
            + r")\s+\d{4}\b)"
        )
        events: list[tuple[date | None, int, DocumentTimelineEvent]] = []
        for match in date_pattern.finditer(text):
            raw_date = match.group(0)
            parsed_date = self._parse_timeline_date(raw_date)
            start = text.rfind("\n", 0, match.start()) + 1
            end_candidates = [
                value
                for value in (text.find("\n", match.end()), text.find(".", match.end()))
                if value >= 0
            ]
            end = min(end_candidates) + 1 if end_candidates else len(text)
            source = text[start:end].strip()
            description = re.sub(r"\s+", " ", source).strip(" .") or raw_date
            events.append(
                (
                    parsed_date,
                    match.start(),
                    DocumentTimelineEvent(
                        date=parsed_date.isoformat() if parsed_date else raw_date,
                        event_description=description,
                        source_text=source,
                    ),
                )
            )
        events.sort(key=lambda item: (item[0] is None, item[0] or date.max, item[1]))
        return [event for _, _, event in events[:20]]

    def _parse_timeline_date(self, value: str) -> date | None:
        for pattern in ("%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y", "%d %B %Y", "%d %b %Y"):
            try:
                return datetime.strptime(value, pattern).replace(tzinfo=UTC).date()
            except ValueError:
                continue
        return parse_localized_date(value)

    def _ensure_document_access(
        self,
        metadata: dict[str, Any],
        authenticated_user_id: str | None,
        session_id: str | None,
    ) -> None:
        """The document ownership rule. Delegates to the module-level
        function so every caller -- this service, the chat workflows that
        review and compare documents -- enforces one implementation."""
        ensure_document_access(metadata, authenticated_user_id, session_id)

    def _find_lines(self, text: str, terms: list[str]) -> list[str]:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        return [line for line in lines if any(term in line.lower() for term in terms)][:10]

    def _find_dates(self, text: str) -> list[str]:
        import re

        return re.findall(r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", text)[:20]
