"""Render every golden draft to PDF, lint it, and write one HTML contact sheet.

    python scripts/render_golden_drafts.py [output_dir]

Opens in seconds, needs no LLM and no server: the fixtures in
tests/fixtures/draft_golden/*.json hold recorded draft sections. Add a fixture by
dropping in another {template_id, template_name, language, sections} JSON file.
"""

from __future__ import annotations

import base64
import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    import pymupdf

    out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "output" / "golden"
    out.mkdir(parents=True, exist_ok=True)
    cards, failed = [], 0
    from app.drafting.golden import load_fixtures, render_fixture

    for name, fixture in load_fixtures():
        pdf = out / f"{name}.pdf"
        issues = render_fixture(fixture, pdf)
        errors = [i for i in issues if i.severity == "error"]
        failed += bool(errors)
        images = []
        with pymupdf.open(pdf) as document:
            for page in document:
                png = page.get_pixmap(dpi=60).tobytes("png")
                images.append(f"<img src='data:image/png;base64,{base64.b64encode(png).decode()}'>")
        notes = "".join(f"<li class='{i.severity}'>{html.escape(str(i))}</li>" for i in issues)
        cards.append(
            f"<section><h2>{html.escape(name)} {'FAIL' if errors else 'ok'}</h2>"
            f"<ul>{notes or '<li>no issues</li>'}</ul><div class='pages'>{''.join(images)}</div></section>"
        )
        print(f"{'FAIL' if errors else 'ok  '} {name}: " + "; ".join(str(i) for i in issues))
    sheet = out / "contact_sheet.html"
    sheet.write_text(
        "<!doctype html><meta charset='utf-8'><title>Golden drafts</title><style>"
        "body{font:14px sans-serif;margin:16px}.pages{display:flex;gap:8px;overflow-x:auto}"
        "img{border:1px solid #999;height:520px}.error{color:#b00}.warning{color:#a60}"
        "section{margin-bottom:28px}</style>" + "".join(cards),
        encoding="utf-8",
    )
    print(f"\ncontact sheet: {sheet}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
