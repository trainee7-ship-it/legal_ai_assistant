"""Audit every registered draft template without network or database access.

Usage: python scripts/audit_all_draft_templates.py [output-directory]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.core.windows_runtime import repair_windows_host_env

repair_windows_host_env()

from app.drafting.engine import LegalDraftEngine
from app.drafting.matrix_qa import run_matrix_sync
from app.drafting.template_quality_audit import build_report, markdown_report
from app.drafting.templates import list_templates


def main() -> int:
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "output" / "draft_quality_audit"
    output.mkdir(parents=True, exist_ok=True)
    templates = list_templates()
    cases = run_matrix_sync(LegalDraftEngine(), ("english",))
    report = build_report(templates, cases)
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output / "report.md").write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    print(output / "report.md")
    # Audit command succeeds when the full inventory was processed. Findings
    # are its product and are prioritized in the report, not a script crash.
    return 0 if report["summary"]["generated_case_count"] == len(templates) else 2


if __name__ == "__main__":
    raise SystemExit(main())
