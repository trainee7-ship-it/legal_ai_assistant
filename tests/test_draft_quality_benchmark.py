from pathlib import Path

import pytest

from scripts.run_draft_quality_benchmark import (
    BenchmarkRow,
    Pricing,
    estimate_cost,
    load_pricing,
    markdown_report,
    parse_csv,
    provider_summaries,
    safe_name,
)


def test_csv_and_provider_path_normalization() -> None:
    assert parse_csv("gemini, gemini:model,gemini") == ("gemini", "gemini:model")
    assert safe_name("gemini:gemini-3.6-flash") == "gemini_gemini-3.6-flash"


def test_cost_estimate_is_optional_and_uses_supplied_pricing() -> None:
    fields = {"facts": "x" * 400}
    input_tokens, output_tokens, absent = estimate_cost(fields, "y" * 800, None)
    assert input_tokens > 0 and output_tokens == 200 and absent is None

    _, _, cost = estimate_cost(fields, "y" * 800, Pricing(1.0, 2.0))
    assert cost is not None and cost > 0


def test_pricing_file_validation(tmp_path: Path) -> None:
    path = tmp_path / "pricing.json"
    path.write_text(
        '{"gemini":{"input_per_million_usd":1,"output_per_million_usd":2}}',
        encoding="utf-8",
    )
    assert load_pricing(path)["gemini"] == Pricing(1.0, 2.0)
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(TypeError):
        load_pricing(path)


def test_markdown_report_exposes_quality_and_failure_reason() -> None:
    row = BenchmarkRow(
        provider="gemini",
        template_id="rent_agreement",
        language="telugu",
        status="FAIL",
        advocate_score=82,
        generation_mode="deterministic",
        word_count=626,
        minimum_words=1300,
        estimated_pages=3,
        latency_seconds=12.5,
        language_findings=(),
        critical_findings=("Substantive depth 626/1300 words",),
        estimated_input_tokens=3000,
        estimated_output_tokens=900,
        estimated_cost_usd=None,
        artifact_path="draft.txt",
        error=None,
    )
    report = markdown_report([row], "2026-11-19T00:00:00Z")
    assert "rent_agreement" in report
    assert "626/1300" in report
    assert "Substantive depth" in report
    assert "Recommended for this benchmark: `gemini`" in report


def test_provider_ranking_prioritizes_language_safety_and_llm_reliability() -> None:
    def row(provider: str, *, language_failure: bool, mode: str, score: int) -> BenchmarkRow:
        return BenchmarkRow(
            provider=provider,
            template_id="legal_notice",
            language="hindi",
            status="FAIL",
            advocate_score=score,
            generation_mode=mode,
            word_count=500,
            minimum_words=660,
            estimated_pages=2,
            latency_seconds=10,
            language_findings=("unexpected_english",) if language_failure else (),
            critical_findings=(),
            estimated_input_tokens=1,
            estimated_output_tokens=1,
            estimated_cost_usd=None,
            artifact_path="draft.txt",
        )

    summaries = provider_summaries(
        [
            row("unsafe-high-score", language_failure=True, mode="llm", score=99),
            row("safe-llm", language_failure=False, mode="llm", score=90),
            row("safe-fallback", language_failure=False, mode="deterministic", score=95),
        ]
    )
    assert [item.provider for item in summaries] == [
        "safe-llm",
        "safe-fallback",
        "unsafe-high-score",
    ]
