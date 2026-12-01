"""Generate and score the five lawyer-style pilot drafts."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The API imports this registration module during normal application boot.
# This standalone pilot must do the same or it silently falls back to generic
# category grammars (most visibly, civil-plaint headings for bail drafts).
from app.drafting import native_grammars as _native_grammars  # noqa: F401
from app.drafting.advocate_pilot_audit import evaluate_advocate_pilot
from app.drafting.engine import LegalDraftEngine
from app.drafting.matrix_qa import EmptyLegalRetriever, OfflineDraftLLM
from app.drafting.templates import get_template
from app.schemas.drafting import DraftPreviewRequest


def _markdown(results: list[dict[str, object]], mode: str) -> str:
    lines = [
        "# Advocate Draft Pilot",
        "",
        f"Generation mode requested: **{mode}**  ",
        f"PASS: **{sum(item['status'] == 'PASS' for item in results)}**  ",
        f"FAIL: **{sum(item['status'] == 'FAIL' for item in results)}**",
        "",
        "| Draft | Score | Status | Words | Minimum | Critical findings |",
        "|---|---:|---|---:|---:|---|",
    ]
    for item in results:
        metrics = item["metrics"]
        assert isinstance(metrics, dict)
        critical = item["critical_findings"]
        assert isinstance(critical, (list, tuple))
        lines.append(
            f"| `{item['template_id']}` | {item['score']} | {item['status']} | "
            f"{metrics['word_count']} | {metrics['minimum_words']} | "
            f"{'<br>'.join(critical) or '-'} |"
        )
    return "\n".join(lines) + "\n"


async def _run(
    mode: str,
    language: str,
    selected_templates: set[str] | None = None,
    inter_draft_delay: float = 0,
) -> list[dict[str, object]]:
    cases = json.loads(
        (ROOT / "config" / "advocate_pilot_cases.json").read_text(encoding="utf-8")
    )
    engine = LegalDraftEngine()
    if mode == "offline":
        engine.llm = OfflineDraftLLM()
        engine.retriever = EmptyLegalRetriever()
    results: list[dict[str, object]] = []
    for template_id, fields in cases.items():
        if selected_templates and template_id not in selected_templates:
            continue
        if results and mode == "live" and inter_draft_delay > 0:
            await asyncio.sleep(inter_draft_delay)
        template = get_template(template_id)
        if template is None:
            raise RuntimeError(f"Unknown pilot template: {template_id}")
        rendered = await engine._render_sections(
            template,
            DraftPreviewRequest(draft_id=template_id, fields=fields, language=language),
        )
        drafts_output = ROOT / "output" / "advocate_pilot" / "drafts"
        drafts_output.mkdir(parents=True, exist_ok=True)
        rendered_text = engine._render_full_text(rendered.sections, language, template)
        (drafts_output / f"{template_id}.{language}.txt").write_text(
            rendered_text, encoding="utf-8"
        )
        (drafts_output / f"{template_id}.{language}.sections.json").write_text(
            json.dumps(rendered.sections, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        # Preserve the original convenient filenames for the established
        # English pilot while keeping multilingual artifacts side by side.
        if language == "english":
            (drafts_output / f"{template_id}.txt").write_text(
                rendered_text, encoding="utf-8"
            )
            (drafts_output / f"{template_id}.sections.json").write_text(
                json.dumps(rendered.sections, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        result = evaluate_advocate_pilot(
            template,
            fields,
            rendered.sections,
            language=language,
            generation_mode=rendered.generation_mode,
            verified_legal_context=rendered.legal_context,
        )
        results.append(result.as_dict())
    return results


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument("--language", default="english")
    parser.add_argument(
        "--templates",
        help="Comma-separated pilot template IDs; omitted means all five.",
    )
    parser.add_argument(
        "--merge-existing",
        action="store_true",
        help="Replace selected results inside the existing report instead of dropping the others.",
    )
    parser.add_argument(
        "--inter-draft-delay",
        type=float,
        default=10.0,
        help="Seconds between live drafts to avoid provider RPM bursts.",
    )
    parser.add_argument(
        "--report-suffix",
        help="Write report.<suffix>.json/md instead of replacing the main English report.",
    )
    args = parser.parse_args()
    output = ROOT / "output" / "advocate_pilot"
    output.mkdir(parents=True, exist_ok=True)
    selected = (
        {item.strip() for item in args.templates.split(",") if item.strip()}
        if args.templates
        else None
    )
    known_order = list(
        json.loads(
            (ROOT / "config" / "advocate_pilot_cases.json").read_text(encoding="utf-8")
        ).keys()
    )
    known = set(known_order)
    if selected and not selected <= known:
        parser.error("Unknown template IDs: " + ", ".join(sorted(selected - known)))
    results = asyncio.run(
        _run(args.mode, args.language, selected, max(0.0, args.inter_draft_delay))
    )
    if args.merge_existing and selected:
        report_stem = "report" + (f".{args.report_suffix}" if args.report_suffix else "")
        report_path = output / f"{report_stem}.json"
        if not report_path.exists():
            parser.error("--merge-existing requires an existing report.json")
        previous = json.loads(report_path.read_text(encoding="utf-8")).get("results", [])
        replacements = {item["template_id"]: item for item in results}
        previous_by_id = {item["template_id"]: item for item in previous}
        results = [
            replacements.get(template_id, previous_by_id.get(template_id))
            for template_id in known_order
            if replacements.get(template_id, previous_by_id.get(template_id)) is not None
        ]
    payload = {"mode": args.mode, "language": args.language, "results": results}
    report_stem = "report" + (f".{args.report_suffix}" if args.report_suffix else "")
    (output / f"{report_stem}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output / f"{report_stem}.md").write_text(
        _markdown(results, args.mode), encoding="utf-8"
    )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 1 if any(item["status"] == "FAIL" for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
