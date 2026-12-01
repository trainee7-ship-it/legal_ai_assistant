"""Benchmark advocate-style drafts across providers and languages.

Examples:
    uv run python scripts/run_draft_quality_benchmark.py --preset english5
    uv run python scripts/run_draft_quality_benchmark.py --preset multilingual \
        --providers gemini,gemini:gemini-3.6-flash

The runner never changes application provider settings. Each provider is
instantiated only for its benchmark cases, and every artifact is namespaced
under the selected output directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.config import settings
from app.drafting import native_grammars as _native_grammars  # noqa: F401
from app.drafting.advocate_pilot_audit import evaluate_advocate_pilot
from app.drafting.engine import LegalDraftEngine, estimated_page_count
from app.drafting.language_quality import audit_language_quality, supplied_value_words
from app.drafting.matrix_qa import EmptyLegalRetriever
from app.drafting.templates import get_template
from app.llm.factory import LLMFactory
from app.schemas.drafting import DraftPreviewRequest

ENGLISH5_TEMPLATES = (
    "legal_notice",
    "civil_plaint",
    "bail_application",
    "service_agreement",
    "rent_agreement",
)
MULTILINGUAL_TEMPLATES = ("legal_notice", "rent_agreement")
MULTILINGUAL_LANGUAGES = ("hindi", "telugu", "tamil", "bengali")


@dataclass(frozen=True)
class Pricing:
    input_per_million_usd: float = 0.0
    output_per_million_usd: float = 0.0


@dataclass(frozen=True)
class BenchmarkRow:
    provider: str
    template_id: str
    language: str
    status: str
    advocate_score: int
    generation_mode: str
    word_count: int
    minimum_words: int
    estimated_pages: int
    latency_seconds: float
    language_findings: tuple[str, ...]
    critical_findings: tuple[str, ...]
    estimated_input_tokens: int
    estimated_output_tokens: int
    estimated_cost_usd: float | None
    artifact_path: str
    error: str | None = None


@dataclass(frozen=True)
class ProviderSummary:
    provider: str
    cases: int
    passed: int
    language_failures: int
    fallback_cases: int
    average_score: float
    average_latency_seconds: float


def provider_summaries(rows: list[BenchmarkRow]) -> list[ProviderSummary]:
    """Rank providers by filing-quality reliability, then quality and speed."""
    summaries: list[ProviderSummary] = []
    for provider in dict.fromkeys(row.provider for row in rows):
        provider_rows = [row for row in rows if row.provider == provider]
        summaries.append(
            ProviderSummary(
                provider=provider,
                cases=len(provider_rows),
                passed=sum(row.status == "PASS" for row in provider_rows),
                language_failures=sum(bool(row.language_findings) for row in provider_rows),
                fallback_cases=sum(row.generation_mode != "llm" for row in provider_rows),
                average_score=round(
                    sum(row.advocate_score for row in provider_rows) / len(provider_rows), 1
                ),
                average_latency_seconds=round(
                    sum(row.latency_seconds for row in provider_rows) / len(provider_rows), 2
                ),
            )
        )
    return sorted(
        summaries,
        key=lambda item: (
            -item.passed,
            item.language_failures,
            item.fallback_cases,
            -item.average_score,
            item.average_latency_seconds,
            item.provider,
        ),
    )


def parse_csv(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


def safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_") or "default"


def load_pricing(path: Path | None) -> dict[str, Pricing]:
    if path is None:
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Pricing JSON must be an object keyed by provider specification.")
    return {
        str(provider): Pricing(
            float(values.get("input_per_million_usd", 0)),
            float(values.get("output_per_million_usd", 0)),
        )
        for provider, values in payload.items()
        if isinstance(values, dict)
    }


def estimate_cost(
    fields: dict[str, str], output: str, pricing: Pricing | None
) -> tuple[int, int, float | None]:
    # Explicitly an estimate: prompt scaffolding varies by template. The
    # fixed allowance covers headings, policies and drafting instructions.
    input_tokens = max(1, (sum(len(value) for value in fields.values()) + 10_000) // 4)
    output_tokens = max(1, len(output) // 4)
    if pricing is None:
        return input_tokens, output_tokens, None
    cost = (
        input_tokens * pricing.input_per_million_usd
        + output_tokens * pricing.output_per_million_usd
    ) / 1_000_000
    return input_tokens, output_tokens, round(cost, 6)


async def run_case(
    *,
    provider: str,
    template_id: str,
    language: str,
    fields: dict[str, str],
    output_dir: Path,
    pricing: Pricing | None,
) -> BenchmarkRow:
    template = get_template(template_id)
    if template is None:
        raise RuntimeError(f"Unknown template: {template_id}")
    engine = LegalDraftEngine()
    engine.llm = LLMFactory.create_resilient(
        provider=provider,
        timeout_seconds=settings.draft_llm_timeout_seconds,
    )
    # Provider comparison must not vary with Redis/Mongo/embedding readiness.
    engine.retriever = EmptyLegalRetriever()
    started = time.perf_counter()
    try:
        rendered = await engine._render_sections(
            template,
            DraftPreviewRequest(draft_id=template_id, language=language, fields=fields),
        )
        latency = time.perf_counter() - started
        text = engine._render_full_text(rendered.sections, language, template)
        protected = supplied_value_words(fields.values())
        language_findings = audit_language_quality(text, language, protected)
        advocate = evaluate_advocate_pilot(
            template,
            fields,
            rendered.sections,
            language=language,
            generation_mode=rendered.generation_mode,
            verified_legal_context=rendered.legal_context,
        )
        artifact = (
            output_dir
            / "drafts"
            / safe_name(provider)
            / language
            / f"{template_id}.txt"
        )
        artifact.parent.mkdir(parents=True, exist_ok=True)
        artifact.write_text(text, encoding="utf-8")
        sections_path = artifact.with_suffix(".sections.json")
        sections_path.write_text(
            json.dumps(rendered.sections, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        input_tokens, output_tokens, cost = estimate_cost(fields, text, pricing)
        status = (
            "PASS"
            if advocate.status == "PASS"
            and not language_findings
            and rendered.generation_mode == "llm"
            else "FAIL"
        )
        return BenchmarkRow(
            provider=provider,
            template_id=template_id,
            language=language,
            status=status,
            advocate_score=advocate.score,
            generation_mode=rendered.generation_mode,
            word_count=int(advocate.metrics["word_count"]),
            minimum_words=int(advocate.metrics["minimum_words"]),
            estimated_pages=estimated_page_count(rendered.sections),
            latency_seconds=round(latency, 2),
            language_findings=tuple(finding.code for finding in language_findings),
            critical_findings=advocate.critical_findings,
            estimated_input_tokens=input_tokens,
            estimated_output_tokens=output_tokens,
            estimated_cost_usd=cost,
            artifact_path=str(artifact.resolve()),
            error=rendered.generation_error,
        )
    except Exception as exc:  # noqa: BLE001 - benchmark records every provider failure
        return BenchmarkRow(
            provider=provider,
            template_id=template_id,
            language=language,
            status="ERROR",
            advocate_score=0,
            generation_mode="error",
            word_count=0,
            minimum_words=0,
            estimated_pages=0,
            latency_seconds=round(time.perf_counter() - started, 2),
            language_findings=(),
            critical_findings=(),
            estimated_input_tokens=0,
            estimated_output_tokens=0,
            estimated_cost_usd=None,
            artifact_path="",
            error=f"{type(exc).__name__}: {exc}",
        )


async def run_benchmark(
    *,
    providers: tuple[str, ...],
    languages: tuple[str, ...],
    templates: tuple[str, ...],
    output_dir: Path,
    pricing: dict[str, Pricing],
    inter_case_delay: float,
) -> list[BenchmarkRow]:
    cases = json.loads(
        (ROOT / "config" / "advocate_pilot_cases.json").read_text(encoding="utf-8")
    )
    rows: list[BenchmarkRow] = []
    for provider in providers:
        for language in languages:
            for template_id in templates:
                if rows and inter_case_delay > 0:
                    await asyncio.sleep(inter_case_delay)
                rows.append(
                    await run_case(
                        provider=provider,
                        template_id=template_id,
                        language=language,
                        fields=cases[template_id],
                        output_dir=output_dir,
                        pricing=pricing.get(provider),
                    )
                )
    return rows


def markdown_report(rows: list[BenchmarkRow], generated_at: str) -> str:
    summaries = provider_summaries(rows)
    lines = [
        "# Draft quality benchmark",
        "",
        f"Generated: {generated_at}",
        "",
        "## Provider recommendation",
        "",
        (
            f"Recommended for this benchmark: `{summaries[0].provider}`. "
            "Ranking prioritizes passed cases and language safety, followed by LLM reliability, quality score, and latency."
            if summaries
            else "No provider results were available."
        ),
        "",
        "| Provider | Passed | Language failures | Fallback/error cases | Avg. score | Avg. seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for summary in summaries:
        lines.append(
            f"| `{summary.provider}` | {summary.passed}/{summary.cases} | "
            f"{summary.language_failures} | {summary.fallback_cases} | "
            f"{summary.average_score:.1f} | {summary.average_latency_seconds:.2f} |"
        )
    lines.extend([
        "",
        "## Case results",
        "",
        "| Provider | Draft | Language | Score | Status | Mode | Words/Min | Pages | Seconds | Language QA | Est. cost |",
        "|---|---|---|---:|---|---|---:|---:|---:|---|---:|",
    ])
    for row in rows:
        cost = "-" if row.estimated_cost_usd is None else f"${row.estimated_cost_usd:.6f}"
        language_qa = ", ".join(row.language_findings) or "PASS"
        lines.append(
            f"| `{row.provider}` | `{row.template_id}` | {row.language} | {row.advocate_score} | "
            f"{row.status} | {row.generation_mode} | {row.word_count}/{row.minimum_words} | "
            f"{row.estimated_pages} | {row.latency_seconds:.2f} | {language_qa} | {cost} |"
        )
    lines.extend(["", "## Failures", ""])
    failures = [row for row in rows if row.status != "PASS"]
    if not failures:
        lines.append("None.")
    for row in failures:
        details = [*row.critical_findings]
        if row.error:
            details.append(row.error)
        if row.language_findings:
            details.append("Language: " + ", ".join(row.language_findings))
        lines.append(
            f"- `{row.provider}` / `{row.template_id}` / `{row.language}`: "
            + ("; ".join(details) or row.status)
        )
    lines.extend(
        [
            "",
            "Cost figures are estimates based on character-derived token counts and the optional pricing file.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", choices=("english5", "multilingual"), default="english5")
    parser.add_argument("--providers", help="Comma-separated provider specs, e.g. gemini,gemini:model")
    parser.add_argument("--languages", help="Comma-separated language override")
    parser.add_argument("--templates", help="Comma-separated template override")
    parser.add_argument("--pricing-json", type=Path)
    parser.add_argument("--inter-case-delay", type=float, default=10.0)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    default_provider = settings.draft_llm_provider or settings.llm_provider
    providers = parse_csv(args.providers) if args.providers else (default_provider,)
    if args.languages:
        languages = parse_csv(args.languages)
    else:
        languages = ("english",) if args.preset == "english5" else MULTILINGUAL_LANGUAGES
    if args.templates:
        templates = parse_csv(args.templates)
    else:
        templates = (
            ENGLISH5_TEMPLATES if args.preset == "english5" else MULTILINGUAL_TEMPLATES
        )
    output_dir = args.output_dir or Path("output") / "draft-quality-benchmark" / args.preset
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(UTC).isoformat()
    rows = asyncio.run(
        run_benchmark(
            providers=providers,
            languages=languages,
            templates=templates,
            output_dir=output_dir,
            pricing=load_pricing(args.pricing_json),
            inter_case_delay=max(0.0, args.inter_case_delay),
        )
    )
    payload: dict[str, Any] = {
        "generated_at": generated_at,
        "preset": args.preset,
        "providers": providers,
        "languages": languages,
        "templates": templates,
        "results": [asdict(row) for row in rows],
    }
    (output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "report.md").write_text(
        markdown_report(rows, generated_at), encoding="utf-8"
    )
    failures = sum(row.status != "PASS" for row in rows)
    print(
        json.dumps(
            {
                "cases": len(rows),
                "passed": len(rows) - failures,
                "failed": failures,
                "report": str((output_dir / "report.md").resolve()),
            }
        )
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
