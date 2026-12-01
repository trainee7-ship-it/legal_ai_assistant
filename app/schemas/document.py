from typing import Any, Literal

from pydantic import BaseModel, Field

from app.schemas.common import LawyerRecommendation, SourceCitation


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    status: str
    chunks_indexed: int
    detected_language: str
    metadata: dict[str, Any] = Field(default_factory=dict)
    # User-facing notices about this specific upload (e.g. a scanned PDF whose
    # OCR was unavailable or added nothing, so it was indexed from its
    # near-empty embedded text layer). Empty on the normal, non-degraded path.
    warnings: list[str] = Field(default_factory=list)


class DocumentAnalysisRequest(BaseModel):
    document_id: str | None = None
    text: str | None = Field(default=None, max_length=120_000)
    analysis_type: str = "general"
    language: str | None = None
    # Part 46 "Authenticated User Ownership": lets a Part-45-era
    # session-scoped (anonymous) document stay analyzable by its original
    # session -- without this, a private document with no `owner_user_id`
    # would become unanalyzable by anyone once ownership checks are added.
    session_id: str | None = None


class AnalyzedClause(BaseModel):
    name: str
    text: str
    explanation: str
    risk_level: str = "low"
    risk_reason: str = ""
    # Where the clause was read. Never filled in by the model's own say-so:
    # the analysis pipeline locates `text` in the indexed pages and sets these
    # only when it can, so an absent page means "not located", not "page 1".
    page: int | None = None
    clause_ref: str = ""
    category: str = ""


class DocumentTimelineEvent(BaseModel):
    date: str
    event_description: str
    source_text: str = ""


AnalysisStatus = Literal["completed", "partial", "fallback"]


class AnalysisCoverage(BaseModel):
    """What part of the document the analysis actually read.

    `fully_reviewed` is true only when every segment of the document was
    analysed by the model. Anything else must be presented as partial.
    """

    segments_total: int = 1
    segments_analyzed: int = 1
    segments_failed: int = 0
    text_characters: int = 0
    pages_total: int | None = None
    # 1-based page numbers whose content is NOT reflected in the findings.
    pages_not_analyzed: list[int] = Field(default_factory=list)
    fully_reviewed: bool = True


class DocumentAnalysisResponse(BaseModel):
    executive_summary: str
    legal_summary: str
    important_clauses: list[str]
    important_dates: list[str]
    important_names: list[str]
    important_sections: list[str]
    key_risks: list[str]
    action_items: list[str]
    missing_information: list[str]
    structured_data: dict[str, Any]
    sources: list[SourceCitation]
    recommended_lawyer: LawyerRecommendation
    confidence: float = Field(ge=0.0, le=1.0)
    analyzed_clauses: list[AnalyzedClause] = Field(default_factory=list)
    timeline: list[DocumentTimelineEvent] = Field(default_factory=list)
    # How trustworthy this result is as a whole. "completed": the model read the
    # whole document. "partial": it read only part of it (see `limitations`).
    # "fallback": the model did not run at all; this is basic text extraction.
    analysis_status: AnalysisStatus = "completed"
    # Machine-readable: llm_single_pass | llm_map_reduce | deterministic_extraction
    analysis_method: str = "llm_single_pass"
    # One user-facing sentence, set whenever the result is not a complete AI analysis.
    warning: str | None = None
    # Specific reasons: unanalysed pages, OCR doubts, excluded passages, ...
    limitations: list[str] = Field(default_factory=list)
    coverage: AnalysisCoverage | None = None
    cached: bool = False


# --------------------------------------------------------------------------
# Document-grounded question answering
# --------------------------------------------------------------------------

AnswerStatus = Literal["answered", "not_found", "insufficient_evidence", "unavailable"]
EvidenceSufficiency = Literal["high", "medium", "low", "none"]


class DocumentQuestionRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    # Needed only for a document owned by an anonymous session; a signed-in
    # owner is identified by their token alone.
    session_id: str | None = None
    language: str | None = None


class EvidenceItem(BaseModel):
    """One passage the answer rests on, copied from the document itself.

    `quote` is verified to appear word-for-word in the document text. `page`
    and `clause` are read from the document's own indexed pages/numbering,
    never supplied by the model; an absent value means "not determinable".
    """

    quote: str
    page: int | None = None
    # Set when the passage runs across a page break (the quote starts on `page`).
    page_end: int | None = None
    clause: str | None = None
    source_document_id: str
    extraction_method: str | None = None
    # "low" when the page was read from a scan whose OCR confidence is poor
    # (an estimate, not a calibrated probability).
    ocr_quality: str | None = None


class DocumentAnswerResponse(BaseModel):
    document_id: str
    question: str
    source_filename: str = ""
    # What the DOCUMENT states in answer to the question. Interpretation, if
    # any, is kept apart in `plain_language_note`.
    answer: str = ""
    plain_language_note: str = ""
    evidence: list[EvidenceItem] = Field(default_factory=list)
    status: AnswerStatus
    evidence_sufficiency: EvidenceSufficiency = "none"
    limitations: list[str] = Field(default_factory=list)
    # "full_document": the model read the whole document. "retrieval": the
    # document was too long, so only its most relevant passages were read.
    retrieval_mode: Literal["full_document", "retrieval"] = "full_document"
    notice: str = (
        "Automated reading of your own document, not legal advice. Verify against the original "
        "and consult a qualified advocate."
    )


# --------------------------------------------------------------------------
# Asynchronous upload jobs
# --------------------------------------------------------------------------

UploadJobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]
UploadStage = Literal["upload", "extraction", "ocr", "chunking", "embedding", "indexing", "done"]


class UploadJobError(BaseModel):
    code: str
    message: str


class UploadJobResponse(BaseModel):
    """Where an upload is. `completed` is reported only after indexing has
    actually finished and the document is retrievable."""

    job_id: str
    filename: str
    status: UploadJobStatus
    stage: UploadStage = "upload"
    # Human-readable, e.g. "Reading page 12 of 40".
    message: str = ""
    processed_pages: int | None = None
    total_pages: int | None = None
    progress_percent: int = Field(default=0, ge=0, le=100)
    document_id: str | None = None
    result: UploadResponse | None = None
    error: UploadJobError | None = None
    attempts: int = 1
    can_cancel: bool = False
    can_retry: bool = False
    created_at: Any = None
    updated_at: Any = None


# --------------------------------------------------------------------------
# Choosing which uploaded document a conversation is about
# --------------------------------------------------------------------------


class ActiveDocumentRequest(BaseModel):
    session_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)


class ActiveDocumentResponse(BaseModel):
    active_document_id: str
    filename: str = ""


class DocumentCompareRequest(BaseModel):
    """Exactly two documents. `document_ids[0]` is the earlier version."""

    document_ids: list[str] = Field(min_length=2, max_length=2)
    session_id: str | None = None
