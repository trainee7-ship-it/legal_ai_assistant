"""Question answering over ONE uploaded document, as a service.

The same answering path the chat workflow uses (`document_insight.
answer_question`), exposed with a structured, evidence-carrying response so
the REST endpoint and the chat reply cannot drift apart.

Isolation, in the order it is enforced:

1. `load_document` resolves the id and applies the single ownership rule.
2. The document must carry an owner (a signed-in user or a session). A shared
   knowledge-base document has neither, and is refused here as "not available"
   -- this is a private-document feature, and its id must not become a way to
   read the knowledge base.
3. `answer_question` only ever sees that document's own chunks.
"""

import structlog

from app.core.exceptions import NotFoundError
from app.schemas.document import DocumentAnswerResponse, EvidenceItem
from app.services import document_insight
from app.services.phase3 import AuditService

log = structlog.get_logger(__name__)


def to_response(
    document: document_insight.LoadedDocument,
    question: str,
    result: document_insight.AnsweredQuestion | None,
) -> DocumentAnswerResponse:
    """The structured answer. A failed model call is its own status
    (`unavailable`), never reported as "not found in the document"."""
    if result is None:
        return DocumentAnswerResponse(
            document_id=document.document_id,
            question=question,
            source_filename=document.filename,
            status="unavailable",
            limitations=[
                (
                    "The answering service did not respond, so nothing was determined about this "
                    "document. This is not a statement that the answer is absent. Please try again."
                )
            ],
        )
    evidence = [
        EvidenceItem(
            quote=item.quote,
            page=item.page,
            page_end=item.page_end,
            clause=item.clause,
            source_document_id=document.document_id,
            extraction_method=item.extraction_method,
            ocr_quality=item.ocr_quality,
        )
        for item in result.evidence
    ]
    status = result.resolved_status
    limitations = list(result.limitations)
    if status == "not_found":
        limitations.append(
            "The answer was not located in this document. General legal knowledge was "
            "deliberately not substituted."
        )
    return DocumentAnswerResponse(
        document_id=document.document_id,
        question=question,
        source_filename=document.filename,
        answer=result.answer,
        plain_language_note=result.plain_language_note,
        evidence=evidence,
        status=status,  # type: ignore[arg-type]
        evidence_sufficiency=result.evidence_sufficiency,  # type: ignore[arg-type]
        limitations=limitations,
        retrieval_mode=result.retrieval_mode,  # type: ignore[arg-type]
    )


async def ask_document(
    document_id: str,
    question: str,
    *,
    authenticated_user_id: str | None,
    session_id: str | None,
    language: str | None = None,
) -> DocumentAnswerResponse:
    document = await document_insight.load_document(document_id, authenticated_user_id, session_id)
    if not document.owner_scoped:
        # A shared knowledge-base document answers to no private owner.
        raise NotFoundError("That document is not available.")
    result = await document_insight.answer_question(document, question, language or "english")
    await AuditService().record(
        actor_user_id=authenticated_user_id,
        action="document_question",
        resource_type="uploaded_document",
        resource_id=document_id,
        # The question text can contain personal details; only its size is kept.
        details={"session_id": session_id or "", "question_chars": str(len(question))},
    )
    return to_response(document, question, result)
