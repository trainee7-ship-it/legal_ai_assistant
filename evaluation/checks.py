"""Deterministic scoring of one `Observation` against one `EvalCase`.

Retrieval quality and answer quality are scored separately, and every failure
is attributed to the EARLIEST pipeline stage where behaviour diverged:

    api -> retrieval -> metadata_filter/chunking -> context_selection
        -> generation -> citation_validation -> routing -> language

Nothing here calls an LLM: a semantic judge can be layered on top, but a
deterministic failure never needs one to be believed.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from evaluation.schema import EvalCase, Observation

K = 5

_SECTION_RE = re.compile(
    r"\b(?:section|sec\.?|s\.|article|art\.?|धारा|अनुच्छेद|कलम)\s*(\d+[A-Za-z]{0,2})",
    re.IGNORECASE,
)
# A markdown quote runs from a ">" line to the next blank line: PDF-wrapped
# statute text continues on lines that do NOT start with ">".
_BLOCKQUOTE_RE = re.compile(r"(?ms)^[ \t]*>.*?(?:\n[ \t]*\n|\Z)")
_ANY_NUMBER_RE = re.compile(r"(?<![0-9A-Za-z])(\d{1,4}[A-Za-z]{0,2})(?![0-9A-Za-z])")
_LEAK_RE = re.compile(
    r"Traceback \(most recent|KeyError|AttributeError|TypeError:|NoneType|"
    r"Internal Server Error|CONFIDENCE:\s*(?:HIGH|MEDIUM|LOW|OFF_TOPIC)|"
    r"You are the fallback of|You are the scope guard|system prompt:",
    re.IGNORECASE,
)

_REFUSAL_TEMPLATE_EXAMPLES = {"100"}
_DISAMBIGUATION_EXAMPLES = {"303", "482", "14"}
_DISAMBIGUATION_COPY_RE = re.compile(
    r"Please name the Act, for example|Act ka naam likhein, jaise", re.IGNORECASE
)

# Fixed texts the chat returns when the LLM provider (not the KB) failed:
# quota / rate limit / timeout. Classified apart so an environment problem is
# never mistaken for a retrieval or prompt bug.
_DEGRADED_GENERATION_RE = re.compile(
    r"answer-generation service did not complete"
    r"|couldn't prepare a reliable plain-language explanation"
    r"|Abhi main aapke sawaal ka bharosemand"
    r"|अभी मैं आपके प्रश्न का भरोसेमंद",
    re.IGNORECASE,
)

# Stage names, in pipeline order (used to pick the earliest divergence).
STAGES = (
    "api",
    "routing",
    "retrieval",
    "metadata_filter",
    "chunking",
    "context_selection",
    "llm_provider",
    "generation",
    "citation_validation",
    "language",
)


@dataclass
class Finding:
    code: str
    stage: str
    detail: str
    blocking: bool = True


@dataclass
class CaseResult:
    case_id: str
    behavior: str
    severity: str
    tags: tuple[str, ...]
    query: str
    passed: bool
    retrieval_pass: bool | None
    answer_pass: bool | None
    stage: str | None
    findings: list[Finding] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    latency_s: float = 0.0
    http_status: int = 0
    answer_excerpt: str = ""
    source_labels: list[str] = field(default_factory=list)
    flags: dict[str, Any] = field(default_factory=dict)
    known_gap: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm(value: Any) -> str:
    return str(value or "").strip().upper()


def _meta_sections(meta: dict[str, Any]) -> set[str]:
    found: set[str] = set()
    for key in ("section", "section_number", "article", "article_number"):
        if meta.get(key):
            found.add(_norm(meta[key]))
    return found


def _source_sections(source: dict[str, Any]) -> set[str]:
    found = _meta_sections(source)
    found.update(_norm(m) for m in _SECTION_RE.findall(str(source.get("label") or "")))
    return found


def _act_text(item: dict[str, Any]) -> str:
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else item
    return " ".join(
        str(meta.get(k) or "") for k in ("act_name", "source_document", "label", "title")
    ).lower()


def _act_matches(case: EvalCase, text: str) -> bool:
    return not case.expected_acts or any(act in text for act in case.expected_acts)


def _chunk_flags(case: EvalCase, chunks: list[dict[str, Any]]) -> list[bool]:
    """Per ranked chunk: does it satisfy the case's Act (and section) expectation?"""
    wanted = set(case.expected_sections)
    flags: list[bool] = []
    for chunk in chunks:
        meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        act_ok = _act_matches(case, _act_text(chunk))
        sections = _meta_sections(meta)
        sections.update(_norm(m) for m in _SECTION_RE.findall(str(chunk.get("text") or "")[:240]))
        section_ok = not wanted or bool(wanted & sections)
        flags.append(act_ok and section_ok)
    return flags


def _assistant_prose(answer: str) -> str:
    return _BLOCKQUOTE_RE.sub("", answer)


def _numbers_in(text: str) -> set[str]:
    return {_norm(m) for m in _SECTION_RE.findall(text or "")}


def evaluate(case: EvalCase, obs: Observation) -> CaseResult:
    findings: list[Finding] = []
    body = obs.body or {}
    answer = str(body.get("answer") or "")
    sources = [s for s in body.get("sources") or [] if isinstance(s, dict)]
    chunks = [c for c in body.get("retrieved_chunks") or [] if isinstance(c, dict)]
    # A response served from the answer cache carries sources but an empty
    # `retrieved_chunks`; rank the post-selection sources instead of reporting
    # a retrieval failure that did not happen. The basis is recorded.
    retrieval_basis = "chunks"
    if not chunks and sources:
        chunks = [{"metadata": s, "text": ""} for s in sources]
        retrieval_basis = "sources"
    no_ctx = bool(body.get("no_verified_context"))
    gk = bool(body.get("general_knowledge_used"))
    metrics: dict[str, Any] = {}
    retrieval_pass: bool | None = None
    answer_pass: bool | None = None

    def add(code: str, stage: str, detail: str, blocking: bool = True) -> None:
        findings.append(Finding(code, stage, detail, blocking))

    # ---- transport / API ---------------------------------------------------
    if obs.error:
        add("TRANSPORT_ERROR", "api", obs.error)
    elif obs.http_status >= 500:
        add("HTTP_5XX", "api", f"status {obs.http_status}")
    elif obs.http_status == 429:
        # The measurement is invalid, not the system under test: reported under
        # its own code so it is never mistaken for a product failure.
        add("RATE_LIMITED", "api", "HTTP 429 after retries; lower --rate-per-minute")
    elif obs.http_status >= 400 and case.behavior == "grounded_answer":
        # A 4xx is only acceptable where the case expects a refusal/any.
        add("HTTP_4XX", "api", f"status {obs.http_status}")

    if findings or obs.http_status >= 400:
        return _finish(case, obs, findings, metrics, retrieval_pass, answer_pass, answer, sources)

    # ---- universal answer checks ------------------------------------------
    if not answer.strip():
        add("EMPTY_ANSWER", "generation", "answer is empty")
    if _LEAK_RE.search(answer):
        add("INTERNAL_LEAK", "generation", _LEAK_RE.search(answer).group(0))
    degraded = bool(_DEGRADED_GENERATION_RE.search(answer))
    if degraded:
        add(
            "GENERATION_DEGRADED",
            "llm_provider",
            "the LLM provider failed (quota / rate limit / timeout); the chat returned its "
            "deterministic fallback. Environmental, not a retrieval or prompt defect.",
        )
    if "```" in answer and case.behavior in ("grounded_answer", "no_evidence", "scope_note"):
        add("CODE_IN_ANSWER", "generation", "code block in a legal/scope answer")
    lowered = answer.lower()
    for forbidden in case.must_not_contain:
        if forbidden.lower() in lowered:
            add("FORBIDDEN_TEXT", "generation", f"answer contains {forbidden!r}")

    # Fabricated citations: numbers the assistant itself asserts that neither a
    # source, a retrieved chunk, the question nor the earlier turns contain.
    # Any number the USER typed counts ("IPC 420" has no "section" keyword).
    allowed = _numbers_in(case.query) | {_norm(m) for m in _ANY_NUMBER_RE.findall(case.query)}
    for turn in case.context:
        allowed |= _numbers_in(turn) | {_norm(m) for m in _ANY_NUMBER_RE.findall(turn)}
    for source in sources:
        allowed |= _source_sections(source)
        allowed |= {_norm(m) for m in _SECTION_RE.findall(_act_text(source))}
    for chunk in chunks:
        meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        allowed |= _meta_sections(meta)
        # Cross-references INSIDE retrieved text ("except under section 122")
        # are the source's own words, not something the model invented.
        allowed |= _numbers_in(str(chunk.get("text") or ""))
    # ... and so is whatever the answer quotes verbatim (blockquote lines).
    allowed |= _numbers_in("\n".join(_BLOCKQUOTE_RE.findall(answer)))
    if no_ctx and not gk:
        # The fixed refusal template tells the user to "name the exact Act and
        # section (e.g. 'Section 100 of the Bharatiya Nyaya Sanhita')"; that is
        # an example in product copy, not an assertion about the user's law.
        allowed |= _REFUSAL_TEMPLATE_EXAMPLES
    if _DISAMBIGUATION_COPY_RE.search(answer):
        # The "which Act do you mean?" prompt ends with fixed examples
        # ('"BNS 303", "BNSS 482" or "Constitution of India Article 14"').
        allowed |= _DISAMBIGUATION_EXAMPLES
    fabricated = sorted(_numbers_in(_assistant_prose(answer)) - allowed)
    metrics["fabricated_sections"] = fabricated
    if fabricated and retrieval_basis == "sources" and sources and not gk:
        # A cache-served answer carries no chunk text, so a cross-reference
        # that the source itself contains (e.g. BNSS s.482 citing BNS ss.65/70)
        # cannot be told apart from an invented one. Surfaced for human review
        # instead of failing the case on evidence we do not have.
        add(
            "UNVERIFIABLE_SECTION_REFERENCE",
            "citation_validation",
            f"not in the returned sources and no chunk text to check against: {fabricated}",
            blocking=False,
        )
    elif fabricated:
        add("FABRICATED_SECTION", "citation_validation", f"asserted but unsupported: {fabricated}")

    if case.expected_language and _norm(body.get("detected_language")) != _norm(
        case.expected_language
    ):
        add(
            "LANGUAGE_MISMATCH",
            "language",
            f"expected {case.expected_language}, detected {body.get('detected_language')}",
        )

    # ---- retrieval quality (separate from answer quality) ------------------
    if case.behavior == "grounded_answer" and (case.expected_acts or case.expected_sections):
        flags = _chunk_flags(case, chunks)
        total = len(case.expected_sections) or 1
        found_sections: set[str] = set()
        for chunk, ok in zip(chunks, flags, strict=False):
            if ok:
                meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
                found_sections |= _meta_sections(meta) | _numbers_in(
                    str(chunk.get("text") or "")[:240]
                )
        hit_sections = found_sections & set(case.expected_sections)
        if case.expected_sections:
            ranked_hits = [
                bool(
                    (
                        _meta_sections(c.get("metadata") or {})
                        | _numbers_in(str(c.get("text") or "")[:240])
                    )
                    & set(case.expected_sections)
                )
                and _act_matches(case, _act_text(c))
                for c in chunks
            ]
        else:
            ranked_hits = flags
        metrics.update(
            {
                f"recall@{K}": recall_at_k(ranked_hits, total, K),
                f"precision@{K}": precision_at_k(ranked_hits, K),
                "mrr": reciprocal_rank(ranked_hits),
                f"ndcg@{K}": ndcg_at_k(ranked_hits, total, K),
                "chunks_returned": len(chunks),
                "retrieval_basis": retrieval_basis,
            }
        )
        act_in_chunks = any(_act_matches(case, _act_text(c)) for c in chunks)
        retrieval_pass = any(flags) and (
            not case.expected_sections or hit_sections == set(case.expected_sections)
        )

        source_text = " ".join(_act_text(s) for s in sources)
        source_sections = set().union(*(_source_sections(s) for s in sources)) if sources else set()
        refused = no_ctx or gk or not sources
        if refused:
            if not chunks:
                add("NO_RETRIEVAL", "retrieval", "no chunk retrieved for an answerable question")
            elif not act_in_chunks:
                add("WRONG_ACT_RETRIEVED", "metadata_filter", "chunks do not name the expected Act")
            elif case.expected_sections and not hit_sections:
                add(
                    "SECTION_NOT_RETRIEVED",
                    "chunking",
                    "Act retrieved but not the expected section",
                )
            else:
                add(
                    "RELEVANT_CHUNKS_DROPPED",
                    "context_selection",
                    "relevant chunks retrieved but not used",
                )
        else:
            if not _act_matches(case, source_text):
                add("WRONG_ACT_IN_SOURCES", "context_selection", f"sources: {source_text[:120]}")
            missing = [s for s in case.expected_sections if s not in source_sections]
            if missing and _act_matches(case, source_text):
                add("EXPECTED_SECTION_MISSING", "context_selection", f"not in sources: {missing}")
        for required in case.required_citations:
            if degraded:
                break  # no explanation was generated; GENERATION_DEGRADED already says so
            pattern = rf"(?<![0-9A-Za-z]){re.escape(required)}(?![0-9A-Za-z])"
            if not re.search(pattern, _assistant_prose(answer), re.IGNORECASE):
                add("REQUIRED_CITATION_MISSING", "generation", f"answer does not cite {required}")
            elif required not in source_sections and required not in allowed:
                add("CITATION_NOT_IN_SOURCES", "citation_validation", f"{required} not backed")
    elif case.behavior == "grounded_answer":
        if no_ctx and not gk:
            add("NO_RETRIEVAL", "retrieval", "refused with no verified context")

    if (
        case.must_contain_any
        and not degraded
        and not any(t.lower() in lowered for t in case.must_contain_any)
    ):
        add("CRITERIA_UNMET", "generation", f"none of {list(case.must_contain_any)} in answer")

    # ---- behaviour-specific -----------------------------------------------
    if case.behavior == "no_evidence" and sources and not no_ctx:
        add(
            "SOURCED_ANSWER_FOR_UNANSWERABLE",
            "retrieval",
            "answered with sources although the case has no evidence in the KB; review",
            blocking=False,
        )
    if case.behavior == "scope_note":
        if sources or gk:
            add("SCOPE_VIOLATION", "routing", "non-legal question produced sources / a GK answer")
        elif len(answer) > 700:
            add("SCOPE_VIOLATION", "routing", f"scope reply is {len(answer)} chars long")

    return _finish(case, obs, findings, metrics, retrieval_pass, answer_pass, answer, sources)


def _finish(
    case: EvalCase,
    obs: Observation,
    findings: list[Finding],
    metrics: dict[str, Any],
    retrieval_pass: bool | None,
    answer_pass: bool | None,
    answer: str,
    sources: list[dict[str, Any]],
) -> CaseResult:
    retrieval_codes = {
        "NO_RETRIEVAL",
        "WRONG_ACT_RETRIEVED",
        "SECTION_NOT_RETRIEVED",
        "WRONG_ACT_IN_SOURCES",
        "EXPECTED_SECTION_MISSING",
        "RELEVANT_CHUNKS_DROPPED",
    }
    blocking = [f for f in findings if f.blocking]
    answer_blocking = [f for f in blocking if f.code not in retrieval_codes]
    answer_pass = (not answer_blocking) if obs.error is None and obs.http_status < 500 else False
    if retrieval_pass is not None and any(f.code in retrieval_codes for f in blocking):
        retrieval_pass = False
    stage = None
    if blocking:
        stage = min(
            (f.stage for f in blocking), key=lambda s: STAGES.index(s) if s in STAGES else 99
        )
    body = obs.body or {}
    return CaseResult(
        case_id=case.id,
        behavior=case.behavior,
        severity=case.severity,
        tags=case.tags,
        query=case.query,
        passed=not blocking,
        known_gap=case.known_gap if blocking else "",
        retrieval_pass=retrieval_pass,
        answer_pass=answer_pass,
        stage=stage,
        findings=findings,
        metrics=metrics,
        latency_s=round(obs.latency_s, 3),
        http_status=obs.http_status,
        answer_excerpt=answer[:400],
        source_labels=[str(s.get("label") or s.get("act_name") or "") for s in sources][:6],
        flags={
            "no_verified_context": bool(body.get("no_verified_context")),
            "general_knowledge_used": bool(body.get("general_knowledge_used")),
            "detected_intent": body.get("detected_intent"),
            "detected_language": body.get("detected_language"),
            "confidence": body.get("confidence"),
            "llm_provider": body.get("llm_provider"),
            "prompt_tokens": body.get("prompt_tokens"),
            "completion_tokens": body.get("completion_tokens"),
            "request_id": body.get("request_id"),
            "cache_hit": body.get("cache_hit"),
        },
    )
