from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import FileResponse

from app.api.deps import get_current_user_id
from app.chatops.artifacts import MEDIA_TYPES
from app.core.config import settings
from app.core.exceptions import BadRequestError, NotFoundError, UnauthorizedError
from app.memory.store import ConversationMemoryStore
from app.repositories.document_transcripts import DocumentTranscriptRepository
from app.schemas.document import (
    ActiveDocumentRequest,
    ActiveDocumentResponse,
    DocumentAnswerResponse,
    DocumentCompareRequest,
    DocumentQuestionRequest,
    UploadJobResponse,
    UploadResponse,
)
from app.schemas.document_extraction import DocumentExtractionResponse
from app.schemas.document_review import ComparisonResult
from app.services.document_service import DocumentService, ensure_document_access
from app.services.upload_ownership import owner_upload_lock

router = APIRouter(tags=["documents"])


@router.get("/documents/{document_id}/original")
async def original_document(
    document_id: str,
    session_id: str | None = None,
    user_id: str | None = Depends(get_current_user_id),
) -> FileResponse:
    record = await DocumentService().documents.find_by_id(document_id)
    if (
        not record
        or record.get("deletion_state")
        or not (record.get("owner_user_id") or record.get("owner_session_id"))
    ):
        raise NotFoundError("That document is not available.")
    ensure_document_access(record, user_id, session_id)
    root = settings.upload_storage_dir.resolve()
    path = (root / str(record.get("filename") or "")).resolve()
    if not path.is_relative_to(root) or path.suffix.lower() != ".pdf" or not path.is_file():
        raise NotFoundError("The original PDF is not available.")
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=Path(str(record.get("original_filename") or path.name)).name,
        content_disposition_type="inline",
    )


@router.post("/documents/extract", response_model=DocumentExtractionResponse)
async def extract_document(
    file: UploadFile = File(...),
    user_id: str | None = Depends(get_current_user_id),
) -> DocumentExtractionResponse:
    """Transcribe an upload and return editable exports without publishing it to the KB."""
    if settings.environment in {"staging", "production"} and not user_id:
        raise UnauthorizedError("Sign in before extracting a private document.")
    from app.services.document_extraction import DocumentExtractionService

    return await DocumentExtractionService().extract_upload(file)


@router.get("/documents")
async def list_documents(
    session_id: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
) -> dict[str, Any]:
    """List only documents owned by the JWT user or supplied conversation.

    `active_document_id` is the one the conversation is currently about (what
    "this document" means); each entry also carries `active` so a client can
    highlight it."""
    if session_id:
        await ConversationMemoryStore().check_access(session_id, user_id)
    documents = await DocumentService().list_owned(user_id=user_id, session_id=session_id)
    active_id: str | None = None
    if session_id:
        memory = await ConversationMemoryStore().load(session_id)
        active_id = memory.get("last_uploaded_document_id")
    for document in documents:
        document["active"] = document["document_id"] == active_id
    return {"documents": documents, "active_document_id": active_id}


@router.post("/documents/active", response_model=ActiveDocumentResponse)
async def set_active_document(
    body: ActiveDocumentRequest,
    user_id: str | None = Depends(get_current_user_id),
) -> ActiveDocumentResponse:
    """Chooses which uploaded document this conversation is about, instead of
    assuming the most recent upload. The caller must own the document."""
    await ConversationMemoryStore().check_access(body.session_id, user_id)
    chosen = await DocumentService().set_active(body.session_id, body.document_id, user_id)
    return ActiveDocumentResponse(**chosen)


@router.post("/documents/compare", response_model=ComparisonResult)
async def compare_documents(
    body: DocumentCompareRequest,
    user_id: str | None = Depends(get_current_user_id),
) -> ComparisonResult:
    """Compares exactly two of the caller's own documents, clause by clause,
    with the page each side was read from. Each document is loaded through the
    single ownership rule on its own, so the evidence for one can never come
    from the other. A clause missing from one side is labelled either "not in
    the extracted text" (the document was read in full) or "extraction
    incomplete" (it had unreadable or low-confidence pages)."""
    first, second = body.document_ids
    if first == second:
        raise BadRequestError("Choose two different documents to compare.")
    if body.session_id:
        await ConversationMemoryStore().check_access(body.session_id, user_id)
    from app.services import document_comparison, document_insight

    old = await document_insight.load_document(first, user_id, body.session_id)
    new = await document_insight.load_document(second, user_id, body.session_id)
    if not (old.owner_scoped and new.owner_scoped):
        # A shared knowledge-base document is not a private upload.
        raise NotFoundError("That document is not available.")
    return document_comparison.compare(old, new)


@router.post("/upload", response_model=UploadResponse)
async def upload(
    file: UploadFile = File(...),
    session_id: str | None = Form(None),
    user_id: str | None = Depends(get_current_user_id),
) -> UploadResponse:
    if settings.environment in {"staging", "production"} and not user_id:
        raise UnauthorizedError("Sign in before uploading a private document.")
    if file.size is not None and file.size > settings.sync_upload_max_mb * 1024 * 1024:
        raise BadRequestError(
            f"This file is too large for a single-request upload "
            f"(over {settings.sync_upload_max_mb} MB). Use /upload/async instead.",
            {"async_endpoint": "/upload/async"},
        )
    if session_id:
        memory_store = ConversationMemoryStore()
        memory = await memory_store.check_access(session_id, user_id)
        if user_id and not memory.get("owner_user_id"):
            await memory_store.update(session_id, owner_user_id=user_id)
    async with owner_upload_lock(user_id):
        return await DocumentService().upload_and_index(
            file, session_id=session_id, user_id=user_id
        )


@router.post("/upload/async", response_model=UploadJobResponse, status_code=202)
async def upload_async(
    file: UploadFile = File(...),
    session_id: str | None = Form(None),
    user_id: str | None = Depends(get_current_user_id),
) -> UploadJobResponse:
    """Same validation as `POST /upload`, but indexing runs in the background.

    A bad file (wrong type, content mismatch, malware) is rejected here, with
    the same errors as `/upload`. Otherwise this returns 202 at once with a
    `job_id`; poll `GET /upload/jobs/{job_id}` for the stage ("Reading page 12
    of 40"), cancel it, or retry it if it fails."""
    if settings.environment in {"staging", "production"} and not user_id:
        raise UnauthorizedError("Sign in before uploading a private document.")
    if session_id:
        memory_store = ConversationMemoryStore()
        memory = await memory_store.check_access(session_id, user_id)
        if user_id and not memory.get("owner_user_id"):
            await memory_store.update(session_id, owner_user_id=user_id)
    from app.services.document_jobs import upload_jobs

    return await upload_jobs.submit(DocumentService(), file, session_id=session_id, user_id=user_id)


async def _job_caller(session_id: str | None, user_id: str | None) -> None:
    if session_id:
        await ConversationMemoryStore().check_access(session_id, user_id)


@router.get("/upload/jobs/{job_id}", response_model=UploadJobResponse)
async def upload_job_status(
    job_id: str,
    session_id: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
) -> UploadJobResponse:
    from app.services.document_jobs import upload_jobs

    await _job_caller(session_id, user_id)
    return await upload_jobs.get(job_id, user_id=user_id, session_id=session_id)


@router.post("/upload/jobs/{job_id}/cancel", response_model=UploadJobResponse)
async def cancel_upload_job(
    job_id: str,
    session_id: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
) -> UploadJobResponse:
    """Cooperative: takes effect at the next page/stage boundary. Cancelling a
    finished job changes nothing."""
    from app.services.document_jobs import upload_jobs

    await _job_caller(session_id, user_id)
    return await upload_jobs.cancel(job_id, user_id=user_id, session_id=session_id)


@router.post("/upload/jobs/{job_id}/retry", response_model=UploadJobResponse)
async def retry_upload_job(
    job_id: str,
    session_id: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
) -> UploadJobResponse:
    from app.services.document_jobs import upload_jobs

    await _job_caller(session_id, user_id)
    return await upload_jobs.retry(
        DocumentService(), job_id, user_id=user_id, session_id=session_id
    )


@router.post("/documents/{document_id}/ask", response_model=DocumentAnswerResponse)
async def ask_document_question(
    document_id: str,
    body: DocumentQuestionRequest,
    user_id: str | None = Depends(get_current_user_id),
) -> DocumentAnswerResponse:
    """A specific question answered ONLY from this uploaded document, with the
    page, clause and a verbatim quote for each supporting passage.

    Retrieval is scoped to `document_id` by construction -- no other upload and
    no shared knowledge-base text can reach the answer -- and the caller must
    own the document (signed-in owner, or the owning session). A document that
    is missing, belongs to someone else, or is a shared knowledge-base entry
    is refused rather than answered from something else."""
    if settings.environment in {"staging", "production"} and not user_id:
        raise UnauthorizedError("Sign in before asking about a private document.")
    if body.session_id:
        await ConversationMemoryStore().check_access(body.session_id, user_id)
    from app.services.document_qa import ask_document

    return await ask_document(
        document_id,
        body.question,
        authenticated_user_id=user_id,
        session_id=body.session_id,
        language=body.language,
    )


@router.delete("/documents/{document_id}")
async def delete_document(
    document_id: str,
    session_id: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
) -> dict[str, Any]:
    """PDF Q&A acceptance pass (2026-09-12): previously there was no way to
    delete an uploaded document at all -- `DELETE /session`/`DELETE
    /me/data` erase conversation memory and chat history, never indexed
    document content, so a "deleted" document stayed fully queryable
    (including through the chat-driven document workflows) indefinitely.

    Also drops the document from the session's own `uploaded_documents`
    list/`last_uploaded_document_id` pointer when `session_id` is given, so
    a deleted document can never again be silently selected as "the active
    document" for a later question (`app/chatops/workflows/documents.py`'s
    `_conversation_documents`/`_resolve_document` both read from exactly
    this memory state).
    """
    chunks_deleted = await DocumentService().delete_owned(
        document_id, authenticated_user_id=user_id, session_id=session_id
    )
    if session_id:
        memory_store = ConversationMemoryStore()
        memory = await memory_store.check_access(session_id, user_id)
        remaining = [
            item
            for item in (memory.get("uploaded_documents") or [])
            if isinstance(item, dict) and item.get("document_id") != document_id
        ]
        updates: dict[str, Any] = {"uploaded_documents": remaining}
        if memory.get("last_uploaded_document_id") == document_id:
            updates["last_uploaded_document_id"] = (
                remaining[-1]["document_id"] if remaining else None
            )
        await memory_store.update(session_id, **updates)
    return {"status": "deleted", "document_id": document_id, "chunks_deleted": chunks_deleted}


@router.get("/documents/{document_id}/transcript/export")
async def export_document_transcript(
    document_id: str,
    fmt: Literal["pdf", "docx", "txt"] = Query(...),
    session_id: str | None = Query(default=None),
    user_id: str | None = Depends(get_current_user_id),
) -> FileResponse:
    """Downloads the most recent `DocumentTranscribeWorkflow` retype of an
    uploaded document, in the requested format.

    Re-renders from the STORED transcript (`DocumentTranscriptRepository`),
    never re-runs the LLM transcription -- a download is not the moment to
    pay for, or risk a different result from, another model call. Reuses
    the same `PdfDraftExporter`/`DocxDraftExporter` the drafting engine's
    `/draft/export` already uses, so Unicode/RTL script handling comes for
    free, with `flowing_letter=True` so the already fully-formatted
    `formatted_text` prints as one continuous document instead of being
    split under a drafting template's own section headings.
    """
    record = await DocumentTranscriptRepository().find_by_document_id(document_id)
    if record is None:
        raise NotFoundError(
            "No formatted version of this document has been generated yet. "
            "Ask to have it formatted/transcribed first."
        )
    ensure_document_access(
        {
            "owner_user_id": record.get("owner_user_id"),
            "owner_session_id": record.get("owner_session_id"),
        },
        user_id,
        session_id,
    )
    data = record["data"]
    formatted_text = data.get("formatted_text", "")
    if not formatted_text.strip():
        raise BadRequestError("This document's formatted text is empty; nothing to export.")

    settings.draft_output_dir.mkdir(parents=True, exist_ok=True)
    suffix = {"pdf": ".pdf", "docx": ".docx", "txt": ".txt"}[fmt]
    output_path = settings.draft_output_dir / f"{uuid4()}{suffix}"
    title = data.get("document_type") or "Document"
    # Font/RTL lookup in `app.drafting.export` keys on the app's own lowercase
    # language names ("hindi", "urdu", ...); normalize defensively since the
    # transcription prompt's own free-text `primary_language` field is not
    # guaranteed to come back in that exact casing.
    language = (data.get("primary_language") or "english").strip().lower()

    if fmt == "txt":
        output_path.write_text(f"{title}\n\n{formatted_text}", encoding="utf-8")
    else:
        from app.drafting.export import DocxDraftExporter, ExportOptions, PdfDraftExporter

        exporter = PdfDraftExporter() if fmt == "pdf" else DocxDraftExporter()
        exporter.export(
            title,
            {"Document": formatted_text},
            output_path,
            language,
            ExportOptions(flowing_letter=True, include_header_footer=True),
        )
    return FileResponse(output_path, filename=f"{document_id}.{fmt}", media_type=MEDIA_TYPES[fmt])
