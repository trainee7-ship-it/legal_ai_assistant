"""Summarize checkpointed QA evidence and package final review drafts."""

import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pymupdf
from PIL import Image, ImageDraw

from scripts.qa_20_draft_edit_live import save_report


def main():
    base = Path("output/qa-20-draft-edits-20261012")
    data = save_report(base)
    commands = json.loads((base / "chat-edit-results.json").read_text(encoding="utf-8"))
    manual = []
    pdf_checks = []
    previews = []
    for case in data["cases"]:
        directory = base / (case["template_id"] + "_" + case["language"])
        response_path = directory / "v3/response.json"
        if not response_path.exists():
            continue
        response = json.loads(response_path.read_text(encoding="utf-8"))
        sections = response["sections"]
        for heading, text in sections.items():
            if (
                case["language"] == "hindi"
                and case["template_id"] in {"rent_agreement", "last_will_and_testament"}
                and heading in {"Recitals", "Parties"}
                and "निष्पादित" in text
                and response["fields"].get("execution_date") == "not decided"
            ):
                manual.append(
                    {
                        "issue": "unconfirmed_execution_assertion",
                        "case": directory.name,
                        "section": heading,
                        "excerpt": text,
                    }
                )
            if "who have signed below" in text and "not signed" in response["fields"].get(
                "facts", ""
            ):
                manual.append(
                    {
                        "issue": "will_completed_attestation",
                        "case": directory.name,
                        "section": heading,
                        "excerpt": text[:350],
                    }
                )
            if (
                heading == "Verification"
                and case["template_id"]
                in {"bail_application", "civil_plaint", "child_custody_petition"}
                and "complaint/application" in text
            ):
                manual.append(
                    {
                        "issue": "generic_pleading_verification",
                        "case": directory.name,
                        "section": heading,
                        "excerpt": text,
                    }
                )
            if heading in {"Signatures", "Date"} and "not decided" in text:
                manual.append(
                    {
                        "issue": "undecided_date_printed",
                        "case": directory.name,
                        "section": heading,
                        "excerpt": text[:300],
                    }
                )
            if (
                case["template_id"] == "divorce_petition"
                and heading == "Facts of the Case"
                and ("not confirmed" in text or "not decided" in text)
            ):
                manual.append(
                    {
                        "issue": "divorce_review_fields_in_body",
                        "case": directory.name,
                        "section": heading,
                        "excerpt": text[:1800],
                    }
                )
        if case["template_id"] == "divorce_petition" and response["full_text"].rfind(
            "**Title**"
        ) > response["full_text"].find("**Signature Block**"):
            manual.append(
                {"issue": "divorce_chat_title_at_end", "case": directory.name, "section": "Title"}
            )
        pdf_path = directory / "v3/draft.pdf"
        if pdf_path.exists():
            with pymupdf.open(pdf_path) as document:
                outside = []
                for number, page in enumerate(document, 1):
                    for block in page.get_text("blocks"):
                        if (
                            block[0] < -2
                            or block[1] < -2
                            or block[2] > page.rect.width + 2
                            or block[3] > page.rect.height + 2
                        ):
                            outside.append(number)
                pdf_checks.append(
                    {
                        "case": directory.name,
                        "pages": len(document),
                        "text_outside_page": sorted(set(outside)),
                    }
                )
            image = directory / "v3/page-1.png"
            if image.exists():
                previews.append((directory.name, image))
    (base / "manual-findings.json").write_text(
        json.dumps(manual, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (base / "pdf-layout-checks.json").write_text(json.dumps(pdf_checks, indent=2), encoding="utf-8")
    for offset in range(0, len(previews), 12):
        sheet = Image.new("RGB", (1500, 1850), "#d9d9d9")
        draw = ImageDraw.Draw(sheet)
        for index, (label, path) in enumerate(previews[offset : offset + 12]):
            image = Image.open(path).convert("RGB")
            image.thumbnail((475, 425))
            x, y = (index % 3) * 500 + 12, (index // 3) * 460 + 25
            draw.text((x, y - 17), label, fill="black")
            sheet.paste(image, (x, y))
        sheet.save(base / f"contact-sheet-{offset // 12 + 1}.png")
    counts = Counter(finding["issue"] for finding in manual)
    pdf_issue_stages = sum(
        "pdf_identifier_loss" in stage["issues"]
        for case in data["cases"]
        for stage in case["stages"]
    )
    lines = [
        "# Draft QA findings — continued 13 October 2026",
        "",
        "## Coverage",
        "",
        f"- 20 draft types × English/Hindi = 40 cases; {data['complete_three_version_sequences']} complete three-version sequences.",
        f"- Initial generation plus two structured edits per case. Current snapshots: {dict(data['generation_modes'])}.",
        "- Real configured provider calls were used; rate limits, language rejection and deterministic fallbacks are recorded, not counted as successful AI generation.",
        f"- 80 natural-language edit-handler checks: {commands['commands'] - commands['failed']} passed, {commands['failed']} flagged. This lane uses an offline body provider and isolated storage; it tests routing/persistence, not live AI quality.",
        "- 40 alternate Hindi colon-style commands were also parsed for comparison.",
        "- No production DB writes, browser tests, RAG coverage checks, court-rule research, or advocate approval. All supplied identities and facts are fictional.",
        "",
        "## Priority findings",
        "",
        "| Priority | Finding | Evidence | Suggested change |",
        "|---|---|---|---|",
        "| P0 | English name edit changes document type | 19 commands such as `change Applicant Name to Vivek Mehra` switched to Name Change Affidavit rather than changing the current document | Prefer a resolved current-draft field edit; switch only when a different document is explicitly requested |",
        "| P0 | Hindi edit value is lost | 38 of 40 tested `… नया मूल्य कर दो` commands recognized a field but returned no replacement value; the colon alternative parsed correctly in 40/40 | Preserve matched original label spans when removing possessive words; test both Hindi sentence forms |",
        f"| P0 | Will asserts completed witness signing | {counts['will_completed_attestation']} final draft(s) say witnesses have signed despite source facts saying execution/attestation has not occurred | Render an unsigned attestation form; assert completion only from confirmed execution data |",
        "| P1 | Hindi fallback can be blocked by vocabulary localization | Original run failed before body generation in 16 Hindi cases; fresh provider retry completed police complaint and subsequent cases | Bundle native Hindi schema/authority/profile labels and avoid runtime translation dependency for an offline draft |",
        f"| P1 | Execution is asserted while signing is undecided | {counts['unconfirmed_execution_assertion']} Hindi rent/will recital(s) say the document is executed; the rent sample inserts the preparation date although `execution_date` is `not decided` | Keep preparation date separate from signing/execution; check execution claims against confirmed state |",
        f"| P1 | Hindi PDF copy/search text is corrupted | {pdf_issue_stages} initial/final export checks report identifier loss; visual sample is readable but extracted text repeats syllables, e.g. `किरण शर्मा` becomes `किकिरण शर्मार्मा` | Fix font glyph-to-Unicode mapping; verify copy/search with multiple PDF readers, not visual rendering alone |",
        f"| P1 | Pending review fields leak into divorce facts | {counts['divorce_review_fields_in_body']} final draft(s) include administrative labels such as proposed court/signing-date status in Facts | Keep intake/review-only keys out of verbatim-field supplementation and factual body rendering |",
        f"| P1 | Other pleadings still use complaint verification | {counts['generic_pleading_verification']} final English bail/civil/custody drafts use `complaint/application`; the divorce-specific change does not cover them | Use family-specific verification and closing blocks for all pleadings |",
        f"| P2 | Undecided signing date prints literally | {counts['undecided_date_printed']} final signing/date blocks contain `not decided` | Normalize all supported undecided values to a blank signing-date field |",
        f"| P2 | Divorce chat title appears after signature | {counts['divorce_chat_title_at_end']} final chat previews append a Title section at the end; the PDF title is correctly placed | Treat Title as document metadata in the chat renderer rather than an unknown trailing section |",
        f"| P2 | New supplied reference can be omitted | {data['issue_counts'].get('edit_reference_missing', 0)} stages omit `QA2026EDIT` added through the content field | Classify references as structured fields and verify requested anchors survive regeneration; this marker is not a legal conclusion |",
        "",
        "## Important interpretation",
        "",
        "- Direct structured edits and natural-language edit routing are different tests. A passing field API does not demonstrate that a conversational instruction reaches it.",
        "- One natural-language handler check failed because the deliberately offline provider could not supply missing Hindi localization; treat it as a localization blocker, not another parser failure.",
        "- Cross-field edits can leave old names/amounts in an unchanged narrative. The main structured amount test updates the matching source narrative too; a separate smoke attempt with contradictory fields is preserved for review.",
        "- Fallback output remains useful for resilience testing, but does not establish live model legal quality. Advice, jurisdiction and filing readiness require a separate review.",
        "- PDF bounds checks and contact sheets supplement sampled page inspection; they do not certify every page or every legal statement.",
        "",
        "## Evidence files",
        "",
        "- `results.json`, `summary.csv`: case/stage results and real provider metadata.",
        "- `chat-edit-results.json`: raw commands, parsed values, returned template/stage and persistence checks.",
        "- `manual-findings.json`: section excerpts supporting the manual findings.",
        "- `pdf-layout-checks.json`, `contact-sheet-*.png`: layout evidence.",
        "- `<type>_<language>/v1`, `v2`, `v3`: initial, identity-edit and content-edit snapshots; initial/final PDF/TXT and final DOCX.",
        "- `prior-attempt-*.json`: retained failed attempts. One pacing-harness failure was corrected and is excluded from current product counts.",
        "",
        "Start fixes with current-draft edit precedence, Hindi value extraction and unsigned will attestation, then address localization and PDF Unicode mapping.",
    ]
    (base / "FINDINGS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    bundle = base / "QA_20_DRAFTS_HINDI_ENGLISH.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED) as archive:
        for case in data["cases"]:
            case_name = case["template_id"] + "_" + case["language"]
            for name in ("draft.pdf", "draft.docx", "draft.txt", "response.json"):
                path = base / case_name / "v3" / name
                if path.exists():
                    archive.write(path, "final-drafts/" + case_name + "/" + name)
        for name in (
            "FINDINGS.md",
            "summary.csv",
            "results.json",
            "chat-edit-results.json",
            "manual-findings.json",
            "pdf-layout-checks.json",
        ):
            archive.write(base / name, name)
    print(
        json.dumps(
            {
                "sequences": data["complete_three_version_sequences"],
                "modes": data["generation_modes"],
                "manual_findings": dict(counts),
                "final_pdfs": len(pdf_checks),
                "bundle": str(bundle),
            }
        )
    )


if __name__ == "__main__":
    main()
