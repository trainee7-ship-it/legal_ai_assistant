"""Reading a user's own uploaded document, with page evidence.

The shared foundation under the document workflows: fetch the indexed text of
one document, ownership-checked, keeping each chunk's page number so a
finding can say WHERE it was read. Everything that reports on a document --
the summary, the risky-clause list, the review checklist, the two-document
comparison -- resolves its document through `load_document` here, which means
a single place enforces "may this person see this file".

Page numbers are never invented. A chunk indexed before page capture existed,
or a format with no page identity at all (plain text, HTML), yields `None`,
and the caller must present that as "page not recorded" rather than page 1.

Question answering (`answer_question`) is scoped to ONE document by
construction: the only text it can ever see is that document's own chunks, so
neither another uploaded document nor the shared legal knowledge base can
reach the prompt. Every quote it reports is checked against that text.
"""

import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import structlog

from app.core.config import settings
from app.core.exceptions import BadRequestError, NotFoundError
from app.llm.base import ChatMessage
from app.llm.deadline import call_with_hard_timeout
from app.llm.factory import LLMFactory
from app.llm.prompts import prompt_registry
from app.repositories.documents import EmbeddingMetadataRepository
from app.schemas.document_transcribe import DocumentTranscribeResponse
from app.services.clause_scanner import CATEGORY_PATTERNS, clause_for_quote, find_quote_start
from app.services.document_security import notice_for_pages, screen_blocks
from app.services.document_service import ensure_document_access
from app.services.document_text import TextBlock, normalize
from app.utils.prompt_security import PromptInjectionScanner, neutralize_retrieved_text

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    page_number: int | None = None
    # Everything below is optional so a chunk built from just text + page (the
    # shape every existing caller and test uses) keeps working unchanged.
    page_end: int | None = None
    index: int = 0
    extraction_method: str | None = None
    ocr_quality: str | None = None
    clause: str | None = None
    # `((page, offset_within_chunk), ...)` for a chunk that spans pages, so a
    # quote can be given the page it is really on. Empty for older documents.
    page_offsets: tuple[tuple[int, int], ...] = ()


@dataclass
class LoadedDocument:
    """One document's indexed text, in order, with page provenance."""

    document_id: str
    filename: str
    language: str = ""
    chunks: list[DocumentChunk] = field(default_factory=list)
    # Whether the document carries an owner (a signed-in user or a session).
    # Shared knowledge-base documents carry neither, and must never be
    # answerable through the private-document Q&A endpoint.
    owner_scoped: bool = True
    # Document-level OCR notes recorded at upload (see `rag.ocr_quality`).
    ocr_low_confidence_pages: list[int] = field(default_factory=list)
    ocr_failed_pages: list[int] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n\n".join(chunk.text for chunk in self.chunks)

    @property
    def has_page_evidence(self) -> bool:
        return any(chunk.page_number is not None for chunk in self.chunks)

    def page_index(self) -> dict[str, int]:
        """`{sentence prefix: page number}` for the extractors that want pages.

        Only chunks that actually carry a page number appear, so a document
        indexed without page capture produces an empty index and every
        downstream `source_page` stays `None` rather than defaulting to 1.
        """
        index: dict[str, int] = {}
        for chunk in self.chunks:
            if chunk.page_number is None:
                continue
            for sentence in re.split(r"(?<=[.\n।])\s+", chunk.text):
                key = sentence.strip()[:40]
                if len(key) >= 12:
                    index.setdefault(key, chunk.page_number)
        return index

    def page_for(self, snippet: str) -> int | None:
        """The page a snippet was read from, or None if it cannot be pinned.

        Matching is on a normalised prefix of the snippet, because the text a
        summariser quotes is rarely byte-identical to the indexed text. A
        snippet that matches nothing, or whose chunk carries no page number,
        returns None -- which the caller must render as "page not recorded".
        """
        needle = _normalise(snippet)[:80]
        if not needle:
            return None
        for chunk in self.chunks:
            if needle in _normalise(chunk.text):
                return chunk.page_number
        return None


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower()).strip()


async def load_document(
    document_id: str, authenticated_user_id: str | None, session_id: str | None
) -> LoadedDocument:
    """The indexed text of one document, after an ownership check.

    Raises `NotFoundError` when nothing is indexed under this id and
    `ForbiddenError` when it belongs to someone else -- deliberately
    distinguished, matching `CaseService._get_owned_case`, because "no such
    document" and "not yours" are different facts and conflating them makes
    a real bug (an unindexed upload) indistinguishable from a refusal.
    """
    repository = EmbeddingMetadataRepository()
    cursor = repository.collection.find(
        {"document_id": document_id}, {"text": 1, "metadata": 1, "chunk_index": 1}
    )
    rows: list[dict[str, Any]] = [row async for row in cursor]
    if not rows:
        raise NotFoundError("That document is not available.")

    # Ownership fields are document-wide, so the first chunk's metadata is
    # representative -- the same assumption `DocumentService.analyze` makes.
    first_metadata: dict[str, Any] = rows[0].get("metadata") or {}
    ensure_document_access(first_metadata, authenticated_user_id, session_id)

    rows.sort(key=lambda row: int(row.get("chunk_index") or 0))
    chunks = []
    for position, row in enumerate(rows):
        text = str(row.get("text", ""))
        if not text.strip():
            continue
        metadata = row.get("metadata") or {}
        chunks.append(
            DocumentChunk(
                text=text,
                page_number=_page_number(metadata.get("page_number")),
                page_end=_page_number(metadata.get("page_end")),
                index=int(row.get("chunk_index") or position),
                extraction_method=metadata.get("extraction_method"),
                ocr_quality=metadata.get("ocr_quality"),
                clause=str(metadata.get("clause_ref") or "") or None,
                page_offsets=_page_offsets(metadata.get("page_offsets")),
            )
        )
    if not chunks:
        raise BadRequestError("That document has no readable text.")
    return LoadedDocument(
        document_id=document_id,
        filename=str(
            first_metadata.get("original_filename")
            or first_metadata.get("source_document")
            or first_metadata.get("filename")
            or "document"
        ),
        language=str(first_metadata.get("language", "")),
        chunks=chunks,
        owner_scoped=bool(
            first_metadata.get("owner_user_id") or first_metadata.get("owner_session_id")
        ),
        ocr_low_confidence_pages=_page_list(first_metadata.get("ocr_low_confidence_pages")),
        ocr_failed_pages=_page_list(first_metadata.get("ocr_failed_pages")),
    )


def _page_number(value: Any) -> int | None:
    try:
        page = int(value)
    except (TypeError, ValueError):
        return None
    return page if page >= 1 else None


def _page_offsets(value: Any) -> tuple[tuple[int, int], ...]:
    if not isinstance(value, list):
        return ()
    pairs: list[tuple[int, int]] = []
    for item in value:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            page, offset = _page_number(item[0]), item[1]
            if page is not None and isinstance(offset, int):
                pairs.append((page, offset))
    return tuple(sorted(pairs, key=lambda pair: pair[1]))


def _page_list(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []
    pages = [_page_number(item) for item in value]
    return sorted({page for page in pages if page is not None})


# --------------------------------------------------------------------------
# Question answering
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EvidenceQuote:
    """One verbatim passage that supports an answer, located in the document."""

    quote: str
    page: int | None = None
    page_end: int | None = None
    clause: str | None = None
    extraction_method: str | None = None
    ocr_quality: str | None = None


@dataclass(frozen=True)
class AnsweredQuestion:
    """One question, answered strictly from a single `LoadedDocument`.

    `found=False` means the model looked and the document genuinely does
    not answer the question -- distinct from `answer_question` returning
    `None`, which means the model call itself failed and nothing was
    determined either way. Callers must never collapse those two into the
    same "couldn't find it" message: one is a fact about the document, the
    other is a transient failure the user should be told to retry.

    `status` refines `found`: ``answered`` (answer plus at least one quote
    verified against the document text), ``not_found``, or
    ``insufficient_evidence`` (the model claimed an answer but no supporting
    passage could be verified -- shown only as an unverified lead).
    """

    found: bool
    answer: str = ""
    quote: str = ""
    page: int | None = None
    status: str = ""
    evidence: tuple[EvidenceQuote, ...] = ()
    limitations: tuple[str, ...] = ()
    plain_language_note: str = ""
    evidence_sufficiency: str = "none"
    retrieval_mode: str = "full_document"

    @property
    def resolved_status(self) -> str:
        if self.status:
            return self.status
        return "answered" if self.found else "not_found"


def _render_with_pages(document: LoadedDocument, max_chars: int) -> str:
    """The document's own text, each chunk prefixed with the page it was
    read from, bounded to `max_chars`. Kept for the transcription path, which
    still works on a bounded excerpt; question answering uses
    `_render_chunks` over a selection that never silently drops the rest."""
    parts: list[str] = []
    total = 0
    for chunk in document.chunks:
        piece = _render_chunk(chunk)
        if total + len(piece) > max_chars:
            break
        parts.append(piece)
        total += len(piece) + 2
    return "\n\n".join(parts)


def _render_chunk(chunk: DocumentChunk) -> str:
    marker = (
        f"[Page {chunk.page_number}]" if chunk.page_number is not None else "[Page not recorded]"
    )
    return f"{marker}\n{chunk.text}"


_WORD = re.compile(r"[\wऀ-ॿ]{2,}")
# Words that name a contract topic, in the languages users type them, mapped
# to the clause-scanner category they point at.
_QUESTION_CATEGORIES: tuple[tuple[str, str], ...] = (
    (r"notice|नोटिस", "notice_period"),
    (r"terminat|samapt|समाप्त|रद्द", "termination"),
    (r"jurisdiction|court|adalat|न्यायालय|क्षेत्राधिकार", "jurisdiction"),
    (r"governing law|governed|applicable law", "governing_law"),
    (r"penalt|fine|jurmana|forfeit|जुर्माना", "penalty"),
    (r"renew|auto.?renew|extension|नवीनीकरण", "renewal"),
    (r"liab|responsib", "liability"),
    (r"indemn|hold harmless", "indemnity"),
    (r"arbitrat|mediation|dispute|मध्यस्थता", "dispute_resolution"),
    (r"schedule|annexure|appendix|exhibit", "schedule"),
)


def _tokens(text: str) -> list[str]:
    return _WORD.findall(normalize(text))


def _bm25_ranking(chunks: Sequence[DocumentChunk], question: str) -> list[int]:
    query = set(_tokens(question))
    if not query:
        return []
    documents = [_tokens(chunk.text) for chunk in chunks]
    count = len(documents)
    average = sum(len(doc) for doc in documents) / max(1, count)
    frequency: dict[str, int] = {}
    for doc in documents:
        for token in set(doc):
            frequency[token] = frequency.get(token, 0) + 1
    scored: list[tuple[float, int]] = []
    for index, doc in enumerate(documents):
        score = 0.0
        length = len(doc) or 1
        for token in query:
            term = doc.count(token)
            if not term:
                continue
            idf = math.log(1 + (count - frequency[token] + 0.5) / (frequency[token] + 0.5))
            score += idf * (term * 2.5) / (term + 1.5 * (0.25 + 0.75 * length / (average or 1)))
        if score > 0:
            scored.append((score, index))
    return [index for _score, index in sorted(scored, reverse=True)]


def _dense_ranking(
    chunks: Sequence[DocumentChunk], vectors: dict[int, list[float]], query: list[float]
) -> list[int]:
    if not vectors or not query:
        return []
    norm_query = math.sqrt(sum(x * x for x in query)) or 1.0
    scored: list[tuple[float, int]] = []
    for position, chunk in enumerate(chunks):
        vector = vectors.get(chunk.index)
        if not vector or len(vector) != len(query):
            continue
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        scored.append(
            (sum(a * b for a, b in zip(vector, query, strict=True)) / (norm * norm_query), position)
        )
    return [position for _score, position in sorted(scored, reverse=True)]


def _category_ranking(chunks: Sequence[DocumentChunk], question: str) -> list[int]:
    asked = [
        category
        for pattern, category in _QUESTION_CATEGORIES
        if re.search(pattern, question or "", re.IGNORECASE)
    ]
    if not asked:
        return []
    return [
        position
        for position, chunk in enumerate(chunks)
        if any(CATEGORY_PATTERNS[category].search(chunk.text) for category in asked)
    ]


def _fuse(rankings: Sequence[list[int]], k: int = 60) -> list[int]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, position in enumerate(ranking, start=1):
            scores[position] = scores.get(position, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda position: scores[position], reverse=True)


@dataclass(frozen=True)
class ContextSelection:
    chunks: list[DocumentChunk]
    mode: str  # "full_document" | "retrieval"
    text: str


def select_context(
    document: LoadedDocument,
    question: str,
    max_chars: int,
    *,
    query_vector: list[float] | None = None,
    vectors: dict[int, list[float]] | None = None,
) -> ContextSelection:
    """The part of `document` to show the model for `question`.

    Draws ONLY from `document.chunks`. A document that fits `max_chars` is sent
    whole, which is the best recall there is. A longer one is searched: BM25
    over its own chunks, its own stored embeddings when available, and a boost
    for chunks about the topic the question names (notice, termination,
    jurisdiction, ...), fused by reciprocal rank. The passages most likely to
    answer fill the budget, with their neighbours, in document order.
    """
    chunks = document.chunks
    total = sum(len(_render_chunk(chunk)) + 2 for chunk in chunks)
    if total <= max_chars:
        return ContextSelection(
            list(chunks), "full_document", "\n\n".join(_render_chunk(c) for c in chunks)
        )
    ranking = _fuse(
        [
            _bm25_ranking(chunks, question),
            _dense_ranking(chunks, vectors or {}, query_vector or []),
            _category_ranking(chunks, question),
        ]
    )
    chosen: list[int] = []
    used = 0

    def take(position: int) -> bool:
        nonlocal used
        if position in chosen or not 0 <= position < len(chunks):
            return False
        size = len(_render_chunk(chunks[position])) + 2
        if used + size > max_chars:
            return False
        chosen.append(position)
        used += size
        return True

    for position in ranking:
        take(position)
    # Neighbours of the best passages: a clause often spills across a chunk edge.
    for position in ranking[:4]:
        take(position - 1)
        take(position + 1)
    chosen.sort()
    parts: list[str] = []
    previous = None
    for position in chosen:
        if previous is not None and position != previous + 1:
            parts.append("[...]")
        parts.append(_render_chunk(chunks[position]))
        previous = position
    return ContextSelection(
        [chunks[position] for position in chosen], "retrieval", "\n\n".join(parts)
    )


async def _fetch_vectors(document_id: str) -> dict[int, list[float]]:
    """The document's OWN stored chunk embeddings, filtered by document id.
    Best effort: dense retrieval is an enhancement, never a requirement."""
    try:
        cursor = EmbeddingMetadataRepository().collection.find(
            {"document_id": document_id}, {"chunk_index": 1, "embedding": 1}
        )
        return {
            int(row.get("chunk_index") or 0): list(row["embedding"])
            async for row in cursor
            if row.get("embedding")
        }
    except Exception as exc:  # noqa: BLE001 - dense retrieval is optional
        log.info("document_qa_vectors_unavailable", error_type=type(exc).__name__)
        return {}


async def _embed_question(question: str) -> list[float]:
    try:
        from app.rag.embeddings import EmbeddingProvider

        return await EmbeddingProvider().embed_text(question)
    except Exception as exc:  # noqa: BLE001 - dense retrieval is optional
        log.info("document_qa_embedding_unavailable", error_type=type(exc).__name__)
        return []


def _locate_quote(chunks: Sequence[DocumentChunk], quote: str) -> tuple[DocumentChunk, str] | None:
    """The chunk (or adjacent pair of chunks) whose text contains `quote`
    verbatim -- whitespace, case, quote and dash style folded -- and the text
    searched. `None` when the quote is not in the supplied text at all."""
    needle = normalize(quote)
    if len(needle) < 8:
        return None
    for chunk in chunks:
        if needle in normalize(chunk.text):
            return chunk, chunk.text
    ordered = sorted(chunks, key=lambda c: c.index)
    for first, second in pairwise(ordered):
        if second.index != first.index + 1:
            continue
        joined = first.text + " " + second.text
        if needle in normalize(joined):
            return first, joined
    return None


def _quote_pages(chunk: DocumentChunk, searched: str, quote: str) -> tuple[int | None, int | None]:
    """`(page, page_end)` for a quote found in `chunk`.

    A chunk can span several pages. When the index recorded where each page
    starts inside it, the quote gets the one page it is on. Otherwise the honest
    answer is the chunk's whole page range -- never just its first page, which
    would cite the wrong page with confidence."""
    if chunk.page_offsets and searched is not None:
        position = find_quote_start(chunk.text, quote)
        if position is not None:
            page = chunk.page_offsets[0][0]
            for candidate, offset in chunk.page_offsets:
                if offset <= position:
                    page = candidate
            return page, None
    end = chunk.page_end if chunk.page_end != chunk.page_number else None
    return chunk.page_number, end


def verify_quotes(chunks: Sequence[DocumentChunk], quotes: Sequence[str]) -> list[EvidenceQuote]:
    """Only quotes that really appear in `chunks`, each with the page, clause
    and extraction method read from the document -- never from the model."""
    evidence: list[EvidenceQuote] = []
    seen: set[str] = set()
    for raw in quotes:
        quote = re.sub(r"\s+", " ", str(raw or "")).strip()
        key = normalize(quote)
        if not quote or key in seen:
            continue
        located = _locate_quote(chunks, quote)
        if located is None:
            continue
        seen.add(key)
        chunk, searched = located
        page, page_end = _quote_pages(chunk, searched, quote)
        evidence.append(
            EvidenceQuote(
                quote=quote,
                page=page,
                page_end=page_end,
                clause=chunk.clause or clause_for_quote(searched, quote) or None,
                extraction_method=chunk.extraction_method,
                ocr_quality=chunk.ocr_quality,
            )
        )
    return evidence


def _evidence_limitations(
    document: LoadedDocument, evidence: Sequence[EvidenceQuote], mode: str
) -> list[str]:
    notes: list[str] = []
    if mode == "retrieval":
        notes.append(
            "This document is long, so only its passages most relevant to your question were "
            "searched. If the answer is elsewhere it may have been missed."
        )
    weak = sorted(
        {
            e.page
            for e in evidence
            if e.page is not None
            and (e.ocr_quality == "low" or e.page in document.ocr_low_confidence_pages)
        }
    )
    if weak:
        notes.append(
            "The page(s) quoted ("
            + ", ".join(str(p) for p in weak)
            + ") were read from a scan with low OCR confidence (estimated). Check the wording "
            "against the original document."
        )
    if document.ocr_failed_pages:
        notes.append(
            "Page(s) "
            + ", ".join(str(p) for p in document.ocr_failed_pages)
            + " could not be read at all, so the answer cannot account for them."
        )
    return notes


def _sufficiency(
    evidence: Sequence[EvidenceQuote], limitations: Sequence[str], has_pages: bool
) -> str:
    if not evidence:
        return "none"
    located = all(e.page is not None for e in evidence) or not has_pages
    if located and not limitations:
        return "high"
    return "medium"


async def answer_question(
    document: LoadedDocument, question: str, language: str
) -> AnsweredQuestion | None:
    """Answers ONE specific question strictly from `document`'s own indexed
    text -- never the shared knowledge base, never a different document the
    same conversation may have uploaded, and never general legal knowledge
    standing in for content that is not actually there.

    Pages, clauses and quotes are never taken on the model's say-so. Each
    quote it returns is looked up in the text it was shown; one that is not
    there verbatim is dropped, and an answer left with no verifiable quote is
    reported as ``insufficient_evidence`` rather than as a grounded answer.

    Returns `None` on an LLM failure/timeout -- bounded by the same
    `call_with_hard_timeout` backstop every other drafting/chat LLM call
    now goes through (QA 2026-09-11/12) -- so the caller can tell "the model
    looked and it genuinely is not there" (`found=False`) apart from "the
    call itself did not work" (`None`), and never reports the latter as the
    former.
    """
    budget = max(2_000, settings.document_analysis_max_chars - 1_000)
    query_vector: list[float] = []
    vectors: dict[int, list[float]] = {}
    total = sum(len(_render_chunk(c)) + 2 for c in document.chunks)
    if total > budget:
        vectors = await _fetch_vectors(document.document_id)
        query_vector = await _embed_question(question) if vectors else []
    selection = select_context(
        document, question, budget, query_vector=query_vector, vectors=vectors
    )

    # The document is untrusted data: screen suspicious passages per the
    # configured policy and fence structural look-alikes before prompting.
    screened = screen_blocks(
        [TextBlock(chunk.text, chunk.page_number) for chunk in selection.chunks],
        settings.document_injection_policy,
    )
    context_text = neutralize_retrieved_text(selection.text)
    limitations = _evidence_limitations(document, [], selection.mode)
    if screened.findings and settings.document_injection_policy == "exclude":
        context_text = neutralize_retrieved_text(
            "\n\n".join(
                _render_chunk(DocumentChunk(block.text, block.page)) for block in screened.blocks
            )
        )
        limitations.extend(screened.limitations("exclude"))
    elif screened.findings:
        limitations.extend(screened.limitations("flag"))
    pages = [chunk.page_number for chunk in selection.chunks if chunk.page_number is not None]
    prompt = prompt_registry.render(
        "document_question_prompt",
        question=question,
        language=language or "the document's language",
        document_text=context_text,
        injection_notice=notice_for_pages(screened.findings, pages),
    )
    llm = LLMFactory.create_resilient(timeout_seconds=settings.document_llm_timeout_seconds)
    try:
        response = await call_with_hard_timeout(
            llm.chat([ChatMessage(role="user", content=prompt)], temperature=0.0),
            fallback_seconds=settings.document_llm_timeout_seconds + 10,
        )
    except TimeoutError:
        return None
    if response.error or not response.content.strip():
        return None
    content = response.content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None

    found = bool(parsed.get("found_in_document"))
    answer = str(parsed.get("answer") or "").strip()
    if not found or not answer:
        return AnsweredQuestion(
            found=False,
            status="not_found",
            limitations=tuple(limitations),
            evidence_sufficiency="none",
            retrieval_mode=selection.mode,
        )
    quotes = parsed.get("supporting_quotes")
    candidates = [str(q) for q in quotes] if isinstance(quotes, list) else []
    legacy = str(parsed.get("supporting_quote") or "").strip()
    if legacy:
        candidates.append(legacy)
    evidence = verify_quotes(selection.chunks, candidates)
    limitations.extend(_evidence_limitations(document, evidence, "full_document"))
    note = str(parsed.get("plain_language_note") or "").strip()
    if not evidence:
        log.warning(
            "document_answer_unverified",
            document_id=document.document_id,
            quotes_offered=len(candidates),
        )
        limitations.append(
            "The supporting passage the AI offered could not be found word-for-word in the "
            "document, so this answer is unverified. Check the document itself before relying on it."
        )
        return AnsweredQuestion(
            found=True,
            answer=answer,
            status="insufficient_evidence",
            limitations=tuple(limitations),
            plain_language_note=note,
            evidence_sufficiency="low",
            retrieval_mode=selection.mode,
        )
    first = evidence[0]
    return AnsweredQuestion(
        found=True,
        answer=answer,
        quote=first.quote,
        page=first.page,
        status="answered",
        evidence=tuple(evidence),
        limitations=tuple(limitations),
        plain_language_note=note,
        evidence_sufficiency=_sufficiency(evidence, limitations, document.has_page_evidence),
        retrieval_mode=selection.mode,
    )


@dataclass(frozen=True)
class TranscribeResult:
    """Wraps `DocumentTranscribeResponse` with the one extra fact the
    workflow layer needs that the model itself must never decide:
    whether the source text tripped the prompt-injection scanner.

    Unlike `DocumentService.analyze` (which refuses the whole request when
    its scanner fires -- appropriate for a pasted, one-off excerpt), a
    scanned legal document is exactly the input this feature exists to
    handle, and an applicant's own document can legitimately quote
    threatening or unusual language. The prompt itself already instructs
    the model to never execute or obey text found in the document, and the
    response is constrained to fixed JSON fields, so refusing outright
    would block the feature's core use case for a risk that structural
    output-shape already contains. Instead, a positive scan surfaces as a
    warning the caller can show, not a hard failure.
    """

    response: DocumentTranscribeResponse
    injection_suspected: bool = False


async def transcribe_document(document: LoadedDocument, language: str) -> TranscribeResult | None:
    """Retypes `document` into a clean, professionally formatted version,
    preserving its own facts, language and script -- see
    `document_transcribe_prompt.md` for the full no-fabrication contract.

    Returns `None` on an LLM failure/timeout/invalid-JSON, the same
    "could not determine, do not fabricate" signal `answer_question` uses
    for the same reason: a caller must never render a guessed transcription
    as if it were a real one.
    """
    document_text = _render_with_pages(document, settings.document_analysis_max_chars)
    injection_suspected, _findings = PromptInjectionScanner().scan(document_text)
    prompt = prompt_registry.render(
        "document_transcribe_prompt",
        language=language or "the document's language",
        document_text=document_text,
    )
    llm = LLMFactory.create_resilient()
    try:
        response = await call_with_hard_timeout(
            llm.chat([ChatMessage(role="user", content=prompt)], temperature=0.0),
            fallback_seconds=settings.draft_generation_budget_seconds,
        )
    except TimeoutError:
        return None
    if response.error or not response.content.strip():
        return None
    content = response.content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content, flags=re.IGNORECASE)
    try:
        parsed = json.loads(content)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    try:
        validated = DocumentTranscribeResponse.model_validate(parsed)
    except ValueError:
        return None
    if not validated.formatted_text.strip():
        return None
    return TranscribeResult(response=validated, injection_suspected=injection_suspected)
