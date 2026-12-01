"""Whole-document analysis: single pass when it fits, map-reduce when it does not.

The failure this replaces: the analysis prompt was built from the first
`document_analysis_max_chars` characters of the document and the rest was
dropped without a word, so a termination or jurisdiction clause near the end
of a long agreement was never read and the result still claimed to describe
"the document".

Flow for a document too long for one call:

1. **Segment** it into page-aware pieces (`document_text.build_segments`). No
   text is dropped.
2. **Map**: every segment is analysed on its own, a few at a time, with bounded
   retries. A segment that cannot be analysed (provider error, no time left,
   segment cap) is recorded with its pages, never skipped silently.
3. **Scan**: `clause_scanner` runs over the whole text regardless, so the
   critical clauses are surfaced even from segments the model never saw.
4. **Reduce**: segment findings are deduplicated and ordered by legal priority,
   then one synthesis call writes the overall summary from those findings. If
   synthesis fails the per-segment findings are still returned.
5. **Disclose**: the outcome carries a coverage record and plain-language
   limitations. `fully_reviewed` is true only if every segment was analysed.
"""

import asyncio
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import structlog

from app.core.config import settings
from app.llm.deadline import MIN_VIABLE_CALL_SECONDS, has_time_for
from app.llm.prompts import prompt_registry
from app.schemas.document import AnalysisCoverage, AnalyzedClause
from app.services.clause_scanner import ClauseHit, category_rank, scan_critical_clauses
from app.services.document_text import Segment, TextBlock, build_segments, locate_page, normalize

log = structlog.get_logger(__name__)

# (prompt, label) -> (parsed JSON object or None, failure kind or None)
JsonCaller = Callable[[str, str], Awaitable[tuple[dict[str, Any] | None, str | None]]]

REQUIRED_LIST_FIELDS = (
    "important_clauses",
    "important_dates",
    "important_names",
    "important_sections",
    "key_risks",
    "action_items",
    "missing_information",
)
_RETRYABLE = {"timeout", "rate_limit", "malformed_output", "empty_response"}

_CATEGORY_LABELS = {
    "termination": "Termination",
    "notice_period": "Notice period",
    "jurisdiction": "Jurisdiction",
    "governing_law": "Governing law",
    "liability": "Liability",
    "indemnity": "Indemnity",
    "dispute_resolution": "Dispute resolution",
    "renewal": "Renewal",
    "penalty": "Penalty",
    "schedule": "Schedule/annexure",
}
_RISK_RANK = {"high": 0, "medium": 1, "low": 2}

_MAX_ITEMS = {
    "important_clauses": 60,
    "important_dates": 60,
    "important_names": 60,
    "important_sections": 60,
    "key_risks": 40,
    "analyzed_clauses": 60,
    "timeline": 40,
}


class SegmentCache(Protocol):
    async def get(self, segment: Segment) -> dict[str, Any] | None: ...

    async def set(self, segment: Segment, data: dict[str, Any]) -> None: ...


@dataclass
class SegmentResult:
    segment: Segment
    data: dict[str, Any] | None = None
    failure: str | None = None
    from_cache: bool = False


@dataclass
class PipelineOutcome:
    findings: dict[str, Any] | None
    method: str
    coverage: AnalysisCoverage
    limitations: list[str] = field(default_factory=list)
    failure_kinds: list[str] = field(default_factory=list)
    synthesis_failed: bool = False
    critical_clauses: list[ClauseHit] = field(default_factory=list)

    @property
    def status(self) -> str:
        if self.findings is None:
            return "fallback"
        if not self.coverage.fully_reviewed or self.synthesis_failed:
            return "partial"
        return "completed"


def validate_analysis_payload(parsed: dict[str, Any]) -> bool:
    """The structural contract of a whole-document analysis reply."""
    if any(not isinstance(parsed.get(name), list) for name in REQUIRED_LIST_FIELDS):
        return False
    return isinstance(parsed.get("structured_data"), dict)


def format_pages(pages: Sequence[int]) -> str:
    """[3,4,5,9] -> "pages 3-5, 9"."""
    ordered = sorted(set(pages))
    if not ordered:
        return ""
    ranges: list[str] = []
    start = previous = ordered[0]
    for page in ordered[1:]:
        if page == previous + 1:
            previous = page
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = page
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ("page " if len(ordered) == 1 else "pages ") + ", ".join(ranges)


def _strings(value: Any) -> list[str]:
    """A model-supplied list coerced to non-empty strings; objects are
    flattened to their text instead of leaking a Python repr."""
    if not isinstance(value, list):
        return []
    items: list[str] = []
    for item in value:
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = " - ".join(str(v).strip() for v in item.values() if isinstance(v, str) and v)
        else:
            text = str(item).strip() if item is not None else ""
        if text:
            items.append(text)
    return items


def _dedupe(items: Sequence[str], limit: int) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        key = normalize(item)[:90]
        if not key or key in seen:
            continue
        seen.add(key)
        result.append(item)
        if len(result) >= limit:
            break
    return result


def add_scanned_clauses(
    important_clauses: list[str], clause_texts: Sequence[str], hits: Sequence[ClauseHit]
) -> list[str]:
    """`important_clauses` plus every keyword-scan hit the model did not already
    report, so a miss in a model call cannot hide termination/jurisdiction."""
    result = list(important_clauses)
    existing = normalize(" ".join([*result, *clause_texts]))
    for hit in hits:
        if normalize(hit.text)[:70] in existing:
            continue
        label = _CATEGORY_LABELS.get(hit.category, hit.category)
        where = f" (p.{hit.page})" if hit.page is not None else ""
        result.append(f"{label}{where}: {hit.text[:240]}")
    return result[: _MAX_ITEMS["important_clauses"]]


class DocumentAnalysisPipeline:
    def __init__(
        self,
        call_json: JsonCaller,
        *,
        max_chars: int | None = None,
        max_segments: int | None = None,
        concurrency: int | None = None,
        retries: int | None = None,
        notice_for: Callable[[Segment], str] | None = None,
        segment_cache: SegmentCache | None = None,
    ) -> None:
        self.call_json = call_json
        self.max_chars = max_chars or settings.document_analysis_max_chars
        self.max_segments = max_segments or settings.document_analysis_max_segments
        self.concurrency = concurrency or settings.document_analysis_concurrency
        self.retries = settings.document_analysis_segment_retries if retries is None else retries
        self.notice_for = notice_for or (lambda _segment: "")
        self.segment_cache = segment_cache

    # ------------------------------------------------------------------ run

    async def run(
        self,
        blocks: Sequence[TextBlock],
        *,
        document_type: str,
        language: str,
        context: str = "None provided",
    ) -> PipelineOutcome:
        segments = build_segments(blocks, self.max_chars)
        hits = scan_critical_clauses(blocks)
        total_chars = sum(len(block.text) for block in blocks)
        all_pages = sorted({block.page for block in blocks if block.page is not None})
        if not segments:
            return PipelineOutcome(
                None,
                "llm_single_pass",
                AnalysisCoverage(
                    segments_total=0,
                    segments_analyzed=0,
                    text_characters=0,
                    pages_total=len(all_pages) or None,
                    fully_reviewed=False,
                ),
                critical_clauses=hits,
            )
        if len(segments) == 1:
            return await self._single_pass(
                segments[0], blocks, hits, total_chars, all_pages, document_type, language, context
            )
        return await self._map_reduce(
            segments, blocks, hits, total_chars, all_pages, document_type, language
        )

    # ---------------------------------------------------------- single pass

    async def _single_pass(
        self,
        segment: Segment,
        blocks: Sequence[TextBlock],
        hits: list[ClauseHit],
        total_chars: int,
        all_pages: list[int],
        document_type: str,
        language: str,
        context: str,
    ) -> PipelineOutcome:
        prompt = prompt_registry.render(
            "document_analysis_prompt",
            document_type=document_type,
            language=language,
            document_text=segment.text,
            injection_notice=self.notice_for(segment),
            context=context,
        )
        parsed, failure = await self._call_with_retries(prompt, "single_pass")
        analysed = parsed is not None and validate_analysis_payload(parsed)
        if parsed is not None and not analysed:
            failure = "malformed_output"
        coverage = AnalysisCoverage(
            segments_total=1,
            segments_analyzed=1 if analysed else 0,
            segments_failed=0 if analysed else 1,
            text_characters=total_chars,
            pages_total=len(all_pages) or None,
            pages_not_analyzed=[] if analysed else list(all_pages),
            fully_reviewed=analysed,
        )
        if not analysed:
            return PipelineOutcome(
                None,
                "llm_single_pass",
                coverage,
                failure_kinds=[failure or "unknown"],
                critical_clauses=hits,
            )
        assert parsed is not None
        parsed["structured_data"] = {**parsed["structured_data"]}
        return PipelineOutcome(
            parsed, "llm_single_pass", coverage, critical_clauses=hits, failure_kinds=[]
        )

    # ------------------------------------------------------------ map-reduce

    async def _map_reduce(
        self,
        segments: list[Segment],
        blocks: Sequence[TextBlock],
        hits: list[ClauseHit],
        total_chars: int,
        all_pages: list[int],
        document_type: str,
        language: str,
    ) -> PipelineOutcome:
        selected = segments[: self.max_segments]
        skipped = segments[self.max_segments :]
        semaphore = asyncio.Semaphore(self.concurrency)

        async def analyse(segment: Segment) -> SegmentResult:
            async with semaphore:
                return await self._analyse_segment(segment, document_type, language)

        results = list(await asyncio.gather(*(analyse(segment) for segment in selected)))
        results.extend(SegmentResult(segment, None, "segment_cap") for segment in skipped)

        analysed = [result for result in results if result.data is not None]
        failed = [result for result in results if result.data is None]
        failed_pages = sorted({page for result in failed for page in result.segment.pages})
        coverage = AnalysisCoverage(
            segments_total=len(segments),
            segments_analyzed=len(analysed),
            segments_failed=len(failed),
            text_characters=total_chars,
            pages_total=len(all_pages) or None,
            pages_not_analyzed=failed_pages,
            fully_reviewed=not failed,
        )
        limitations = self._limitations(failed, len(segments))
        failure_kinds = sorted({result.failure or "unknown" for result in failed})
        if not analysed:
            return PipelineOutcome(
                None,
                "llm_map_reduce",
                coverage,
                limitations,
                failure_kinds,
                critical_clauses=hits,
            )

        merged = self._merge(analysed, blocks, hits)
        synthesis, synthesis_failure = await self._synthesise(
            merged, analysed, coverage, document_type, language
        )
        synthesis_failed = synthesis is None
        if synthesis_failed:
            failure_kinds = sorted({*failure_kinds, f"synthesis_{synthesis_failure}"})
            limitations.append(
                "The final cross-section summary could not be generated; the overview below is "
                "assembled from per-section findings."
            )
        findings = self._compose(merged, synthesis, analysed, coverage)
        return PipelineOutcome(
            findings,
            "llm_map_reduce",
            coverage,
            limitations,
            failure_kinds,
            synthesis_failed,
            critical_clauses=hits,
        )

    async def _analyse_segment(
        self, segment: Segment, document_type: str, language: str
    ) -> SegmentResult:
        if self.segment_cache is not None:
            cached = await self.segment_cache.get(segment)
            if cached is not None:
                return SegmentResult(segment, cached, from_cache=True)
        prompt = prompt_registry.render(
            "document_segment_analysis_prompt",
            document_type=document_type,
            language=language,
            segment_label=segment.label,
            document_text=segment.text,
            injection_notice=self.notice_for(segment),
        )
        parsed, failure = await self._call_with_retries(prompt, f"segment_{segment.index}")
        if parsed is None:
            return SegmentResult(segment, None, failure or "unknown")
        if self.segment_cache is not None:
            await self.segment_cache.set(segment, parsed)
        return SegmentResult(segment, parsed)

    async def _call_with_retries(
        self, prompt: str, label: str
    ) -> tuple[dict[str, Any] | None, str | None]:
        failure: str | None = None
        for attempt in range(self.retries + 1):
            if not has_time_for(MIN_VIABLE_CALL_SECONDS):
                return None, "time_budget"
            parsed, failure = await self.call_json(prompt, label)
            if parsed is not None:
                return parsed, None
            if failure not in _RETRYABLE or attempt >= self.retries:
                break
            await asyncio.sleep(min(2.0, 0.5 * (attempt + 1)))
        return None, failure or "unknown"

    @staticmethod
    def _limitations(failed: list[SegmentResult], total: int) -> list[str]:
        if not failed:
            return []
        pages = sorted({page for result in failed for page in result.segment.pages})
        where = (
            format_pages(pages)
            if pages
            else "parts " + ", ".join(str(r.segment.index + 1) for r in failed)
        )
        reasons = sorted({_FAILURE_TEXT.get(r.failure or "", "an error") for r in failed})
        return [
            (
                f"The AI analysis did not cover {where} ({len(failed)} of {total} sections) because of "
                f"{' / '.join(reasons)}. Findings from those parts are missing."
            )
        ]

    # ---------------------------------------------------------------- merge

    def _merge(
        self,
        analysed: list[SegmentResult],
        blocks: Sequence[TextBlock],
        hits: list[ClauseHit],
    ) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        ordered = sorted(analysed, key=lambda result: result.segment.index)
        for name in (
            "important_clauses",
            "important_dates",
            "important_names",
            "important_sections",
            "key_risks",
        ):
            merged[name] = _dedupe(
                [item for result in ordered for item in _strings((result.data or {}).get(name))],
                _MAX_ITEMS[name],
            )
        merged["clauses"] = self._merge_clauses(ordered, blocks)
        merged["timeline"] = self._merge_timeline(ordered)
        parties: list[str] = []
        obligations: list[str] = []
        for result in ordered:
            data = result.data or {}
            parties.extend(_strings(data.get("parties")))
            obligations.extend(_strings(data.get("obligations")))
            structured = data.get("structured_data")
            if isinstance(structured, dict):
                parties.extend(_strings(structured.get("parties")))
                obligations.extend(_strings(structured.get("obligations")))
        merged["parties"] = _dedupe(parties, 30)
        merged["obligations"] = _dedupe(obligations, 40)
        merged["segment_summaries"] = [
            (result.segment.label, str((result.data or {}).get("segment_summary") or "").strip())
            for result in ordered
        ]
        merged["important_clauses"] = add_scanned_clauses(
            merged["important_clauses"], [c.text for c in merged["clauses"]], hits
        )
        return merged

    def _merge_clauses(
        self, ordered: list[SegmentResult], blocks: Sequence[TextBlock]
    ) -> list[AnalyzedClause]:
        clauses: list[AnalyzedClause] = []
        seen: set[tuple[str, str]] = set()
        for result in ordered:
            raw_clauses = (result.data or {}).get("analyzed_clauses")
            if not isinstance(raw_clauses, list):
                continue
            for raw in raw_clauses:
                if not isinstance(raw, dict):
                    continue
                try:
                    payload = {
                        key: raw[key]
                        for key in (
                            "name",
                            "text",
                            "explanation",
                            "risk_level",
                            "risk_reason",
                            "clause_ref",
                            "category",
                        )
                        if key in raw and isinstance(raw[key], str)
                    }
                    clause = AnalyzedClause.model_validate(payload)
                except ValueError:
                    continue
                key = (normalize(clause.name), normalize(clause.text)[:80])
                if key in seen:
                    continue
                seen.add(key)
                # A page is attached only when the quoted text is really on it.
                clause.page = locate_page(blocks, clause.text)
                clauses.append(clause)
        clauses.sort(
            key=lambda clause: (
                category_rank(clause.category),
                _RISK_RANK.get(clause.risk_level, 3),
                clause.page if clause.page is not None else 10**6,
            )
        )
        return clauses[: _MAX_ITEMS["analyzed_clauses"]]

    @staticmethod
    def _merge_timeline(ordered: list[SegmentResult]) -> list[dict[str, str]]:
        events: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for result in ordered:
            raw_events = (result.data or {}).get("timeline")
            if not isinstance(raw_events, list):
                continue
            for raw in raw_events:
                if not isinstance(raw, dict):
                    continue
                date = str(raw.get("date") or "").strip()
                description = str(raw.get("event_description") or "").strip()
                if not date or not description:
                    continue
                key = (normalize(date), normalize(description)[:80])
                if key in seen:
                    continue
                seen.add(key)
                events.append(
                    {
                        "date": date,
                        "event_description": description,
                        "source_text": str(raw.get("source_text") or "").strip(),
                    }
                )
        return events[: _MAX_ITEMS["timeline"]]

    # ------------------------------------------------------------ synthesis

    async def _synthesise(
        self,
        merged: dict[str, Any],
        analysed: list[SegmentResult],
        coverage: AnalysisCoverage,
        document_type: str,
        language: str,
    ) -> tuple[dict[str, Any] | None, str | None]:
        findings_json = self._findings_json(merged, coverage)
        prompt = prompt_registry.render(
            "document_synthesis_prompt",
            document_type=document_type,
            language=language,
            coverage_note=self._coverage_note(coverage),
            findings_json=findings_json,
        )
        parsed, failure = await self._call_with_retries(prompt, "synthesis")
        if parsed is None:
            return None, failure
        if (
            not isinstance(parsed.get("executive_summary"), str)
            or not parsed["executive_summary"].strip()
        ):
            return None, "malformed_output"
        return parsed, None

    @staticmethod
    def _coverage_note(coverage: AnalysisCoverage) -> str:
        if coverage.fully_reviewed:
            return f"all {coverage.segments_total} sections of the document were analysed."
        pages = format_pages(coverage.pages_not_analyzed)
        missing = f" ({pages})" if pages else ""
        return (
            f"{coverage.segments_analyzed} of {coverage.segments_total} sections were analysed; "
            f"the remaining sections{missing} were NOT analysed, so anything they contain is unknown."
        )

    def _findings_json(self, merged: dict[str, Any], coverage: AnalysisCoverage) -> str:
        """The merged findings as compact JSON, shrunk until it fits one call."""
        budget = max(2_000, self.max_chars - 1_500)
        counts = {"clauses": 40, "list": 30, "summary_chars": 400}
        for _ in range(6):
            payload = {
                "section_summaries": [
                    {"section": label, "summary": summary[: counts["summary_chars"]]}
                    for label, summary in merged["segment_summaries"]
                    if summary
                ],
                "clauses": [
                    {
                        "name": clause.name,
                        "category": clause.category,
                        "clause_ref": clause.clause_ref,
                        "page": clause.page,
                        "risk": clause.risk_level,
                        "text": clause.text[:240],
                    }
                    for clause in merged["clauses"][: counts["clauses"]]
                ],
                "important_clauses": merged["important_clauses"][: counts["list"]],
                "important_dates": merged["important_dates"][: counts["list"]],
                "parties": merged["parties"][: counts["list"]],
                "obligations": merged["obligations"][: counts["list"]],
                "key_risks": merged["key_risks"][: counts["list"]],
            }
            text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
            if len(text) <= budget:
                return text
            counts = {
                "clauses": max(8, counts["clauses"] // 2),
                "list": max(6, counts["list"] // 2),
                "summary_chars": max(120, counts["summary_chars"] // 2),
            }
        return text[:budget]

    def _compose(
        self,
        merged: dict[str, Any],
        synthesis: dict[str, Any] | None,
        analysed: list[SegmentResult],
        coverage: AnalysisCoverage,
    ) -> dict[str, Any]:
        fraction = coverage.segments_analyzed / max(1, coverage.segments_total)
        if synthesis is not None:
            structured = synthesis.get("structured_data")
            structured = dict(structured) if isinstance(structured, dict) else {}
            summary = str(synthesis.get("executive_summary") or "").strip()
            legal = str(synthesis.get("legal_summary") or "").strip()
            risks = _dedupe(merged["key_risks"] + _strings(synthesis.get("key_risks")), 40)
            actions = _dedupe(_strings(synthesis.get("action_items")), 20)
            missing = _dedupe(_strings(synthesis.get("missing_information")), 20)
            conflicts = _dedupe(_strings(synthesis.get("conflicts")), 20)
            try:
                confidence_value = synthesis.get("confidence")
                confidence = float(confidence_value) if confidence_value is not None else 0.6
            except (TypeError, ValueError):
                confidence = 0.6
        else:
            structured = {}
            overview = " ".join(
                summary_text for _label, summary_text in merged["segment_summaries"] if summary_text
            )
            summary = overview[:900] or "The document was analysed section by section."
            legal = (
                "A cross-section legal summary could not be generated. Review the clauses and "
                "risks below, which were extracted section by section."
            )
            risks = merged["key_risks"]
            actions = [
                "Verify the findings against the original document.",
                "Consult a qualified advocate.",
            ]
            missing = []
            conflicts = []
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence)) * min(1.0, fraction)
        structured.setdefault("parties", merged["parties"])
        structured.setdefault("obligations", merged["obligations"])
        if conflicts:
            structured["conflicts"] = conflicts
        clause_dicts = [clause.model_dump() for clause in merged["clauses"]]
        return {
            "executive_summary": summary,
            "legal_summary": legal,
            "important_clauses": merged["important_clauses"],
            "important_dates": merged["important_dates"],
            "important_names": merged["important_names"],
            "important_sections": merged["important_sections"],
            "key_risks": risks,
            "action_items": actions,
            "missing_information": missing,
            "structured_data": structured,
            "analyzed_clauses": clause_dicts,
            "timeline": merged["timeline"],
            "confidence": round(confidence, 2),
        }


_FAILURE_TEXT = {
    "timeout": "a provider timeout",
    "rate_limit": "provider rate limiting",
    "malformed_output": "an unreadable model reply",
    "empty_response": "an empty model reply",
    "provider_error": "a provider error",
    "time_budget": "the request time budget running out",
    "segment_cap": "the per-document section limit",
    "exception": "an internal error",
}
