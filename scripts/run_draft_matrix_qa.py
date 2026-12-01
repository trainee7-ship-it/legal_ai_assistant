"""Run all-template x all-language deterministic draft QA.

Usage:
    python scripts/run_draft_matrix_qa.py
    python scripts/run_draft_matrix_qa.py --write-drafts
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from app.drafting.engine import LegalDraftEngine
from app.drafting.matrix_qa import run_export_smoke, run_matrix_sync, write_draft_artifacts


def _markdown(results: list, generated_at: str, export_results: list | None = None) -> str:
    counts = Counter(result.status for result in results)
    support_counts = Counter(result.support_level for result in results)
    failures = [result for result in results if result.status not in {"PASS", "SKIP"}]
    language_failures = [
        result for result in results
        if any(issue.startswith("language_quality:") for issue in result.issues)
    ]
    structural_failures = [
        result for result in failures
        if any(not issue.startswith("language_quality:") for issue in result.issues)
    ]
    language_counts = Counter(result.language for result in language_failures)
    lines = [
        "# Draft matrix QA",
        "",
        f"Generated: {generated_at}",
        f"Cases: {len(results)}",
        (
            f"PASS: {counts['PASS']} | FAIL: {counts['FAIL']} | ERROR: {counts['ERROR']} | "
            f"SKIP (labels need a live LLM): {counts['SKIP']}"
        ),
        (
            f"Fully-localized cases: {support_counts['full']} | "
            f"Body-only localization cases: {support_counts['body_only']}"
        ),
        "",
        (
            "> PASS requires structural/export correctness and no obvious English-prose leakage. Statute names, "
            "citations, identifiers, names and conventional legal acronyms are allowed."
        ),
        "",
        f"Language-quality failures: {len(language_failures)} | Other failures: {len(structural_failures)}",
        "",
        "## Language-quality summary",
        "",
    ]
    if language_counts:
        lines.extend(f"- `{language}`: {count}" for language, count in sorted(language_counts.items()))
    else:
        lines.append("None.")
    lines.extend([
        "",
        "## Failures",
        "",
    ])
    if not failures:
        lines.append("None.")
    else:
        lines.extend(
            f"- `{item.template_id}` / `{item.language}`: {', '.join(item.issues)}"
            for item in failures
        )
    if export_results is not None:
        export_counts = Counter(result.status for result in export_results)
        lines.extend([
            "", "## Export smoke", "",
            (
                f"Cases: {len(export_results)} | PASS: {export_counts['PASS']} | "
                f"WARNING: {export_counts['WARNING']} | FAIL: {export_counts['FAIL']} | "
                f"ERROR: {export_counts['ERROR']} | "
                f"SKIP: {export_counts['SKIP']}"
            ),
            "",
        ])
        export_failures = [result for result in export_results if result.status in {"FAIL", "ERROR"}]
        if not export_failures:
            lines.append("No unexpected export failures.")
        else:
            lines.extend(
                f"- `{item.template_id}` / `{item.language}` / `{item.format}`: {', '.join(item.issues)}"
                for item in export_failures
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("output/draft-matrix/latest"))
    parser.add_argument("--write-drafts", action="store_true")
    parser.add_argument("--export-smoke", action="store_true")
    parser.add_argument("--live", action="store_true", help="Generate a notice and an agreement per language using the configured provider.")
    parser.add_argument("--full-visual-matrix", action="store_true")
    parser.add_argument(
        "--languages",
        nargs="+",
        help="Optional language subset for a focused report, for example: --languages hindi",
    )
    args = parser.parse_args()

    generated_at = datetime.now(UTC).isoformat()
    requested: set[str] | None = None
    if args.languages:
        requested = {language.strip().lower() for language in args.languages}
        from app.drafting.matrix_qa import ACCEPTED_DRAFT_LANGUAGES

        available = set(ACCEPTED_DRAFT_LANGUAGES)
        unknown = requested - available
        if unknown:
            parser.error(f"unknown draft languages: {', '.join(sorted(unknown))}")
    languages = tuple(sorted(requested)) if requested else None
    results = run_matrix_sync(LegalDraftEngine(), languages, live=args.live)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_results = (
        run_export_smoke(results, args.output_dir, full_visual_matrix=args.full_visual_matrix)
        if args.export_smoke or args.full_visual_matrix else None
    )
    payload = {
        "generated_at": generated_at,
        "case_count": len(results),
        "summary": dict(Counter(result.status for result in results)),
        "support_summary": dict(Counter(result.support_level for result in results)),
        "results": [result.as_dict(include_text=False) for result in results],
    }
    if export_results is not None:
        payload["export_summary"] = dict(Counter(result.status for result in export_results))
        payload["export_results"] = [result.as_dict() for result in export_results]
    (args.output_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "report.md").write_text(
        _markdown(results, generated_at, export_results), encoding="utf-8"
    )
    if args.write_drafts:
        write_draft_artifacts(results, args.output_dir)

    failures = sum(result.status not in {"PASS", "SKIP"} for result in results)
    if export_results is not None:
        failures += sum(result.status in {"FAIL", "ERROR"} for result in export_results)
    print(f"Draft matrix: {len(results)} cases, {failures} failures")
    print(f"Report: {(args.output_dir / 'report.md').resolve()}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
