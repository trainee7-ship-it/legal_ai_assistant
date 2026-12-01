"""Generate fictional multilingual samples through the real drafting engine."""
import asyncio
import json
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from app.core.windows_runtime import repair_windows_host_env

repair_windows_host_env()
from app.core.logger import configure_logging
from app.drafting import advocate_register
from app.drafting.engine import LegalDraftEngine
from app.drafting.export import ExportOptions
from app.drafting.templates import get_template
from app.schemas.drafting import DraftGenerateResponse, DraftPreviewRequest

sys.stdout.reconfigure(encoding="utf-8")

SAMPLES = [
    ("rent_agreement", "english", {
        "party_a_name": "Aarav Mehta", "party_a_address": "12 Sample Lane, Jaipur, Rajasthan",
        "party_b_name": "Neha Sharma", "party_b_address": "24 Example Road, Jaipur, Rajasthan",
        "rented_premises_address": "Flat 3, 12 Sample Lane, Jaipur, Rajasthan",
        "monthly_rent_amount": "15000", "security_deposit_amount": "30000",
        "tenancy_start_date": "2026-11-01", "term_duration": "11 months", "governing_law_state": "Rajasthan", "place": "Jaipur",
        "terms": "Residential use only. Term from 1 November 2026 to 30 September 2027. Rent of INR 15,000 payable by the 5th of each month by bank transfer. Refundable security deposit INR 30,000, returned within 15 days after vacant possession, less documented unpaid dues or damage beyond normal wear. Tenant pays electricity and water bills. Landlord handles structural repairs; tenant handles routine upkeep. No subletting. Either party may end the tenancy with 30 days written notice. Both parties agree to these terms."
    }),
    ("legal_notice", "hindi", {
        "applicant_name": "आरव शर्मा", "applicant_address": "12 नमूना मार्ग, जयपुर, राजस्थान", "applicant_mobile": "9000000001",
        "respondent_name": "नमूना फर्नीचर स्टोर", "respondent_address": "24 उदाहरण मार्ग, जयपुर, राजस्थान",
        "facts": "मैंने 1 सितंबर 2026 को सोफा खरीदने के लिए 45000 रुपये बैंक हस्तांतरण से दिए। रसीद संख्या DEMO-101 है। सामान 15 सितंबर 2026 तक देना तय था। 10 अक्टूबर 2026 तक सामान नहीं मिला। 20 सितंबर और 5 अक्टूबर 2026 को लिखित संदेश भेजे, लेकिन धनवापसी नहीं हुई।",
        "expected_relief": "नोटिस प्राप्त होने के 15 दिनों के भीतर पूरे 45000 रुपये वापस किए जाएं। भुगतान रसीद और संदेशों की प्रतियां उपलब्ध हैं।", "place": "जयपुर"
    }),
    ("rti_application", "tamil", {
        "applicant_name": "அருண் குமார்", "applicant_address": "12 மாதிரி தெரு, சென்னை, தமிழ்நாடு", "applicant_mobile": "9000000002",
        "public_authority_name": "பொதுத் தகவல் அலுவலர், சென்னை மாநகராட்சி",
        "information_sought": "1. மாதிரி தெருவில் 1 ஏப்ரல் 2026 முதல் 30 செப்டம்பர் 2026 வரை மேற்கொள்ளப்பட்ட சாலைப் பழுதுபார்ப்பு பணிகளுக்கான அனுமதி ஆணைகளின் சான்றளிக்கப்பட்ட நகல்கள்.\n2. ஒப்பந்ததாரரின் பெயர் மற்றும் ஒப்பந்தத் தொகையை காட்டும் பதிவுகளின் சான்றளிக்கப்பட்ட நகல்கள்.\n3. இதுவரை வழங்கப்பட்ட பணத் தொகை மற்றும் பணிநிறைவு அறிக்கையின் சான்றளிக்கப்பட்ட நகல்கள். தனிப்பட்ட விளக்கங்கள் வேண்டாம்; ஏற்கெனவே உள்ள பதிவுகள் மட்டுமே தேவை.", "place": "சென்னை"
    }),
    ("police_complaint", "assamese", {
        "applicant_name": "ৰাহুল দাস", "applicant_address": "12 নমুনা পথ, গুৱাহাটী, অসম", "applicant_mobile": "9000000003",
        "police_station": "পানবজাৰ আৰক্ষী থানা, গুৱাহাটী", "incident_location": "নমুনা বজাৰৰ বাছ ষ্টপ, গুৱাহাটী",
        "facts": "8 অক্টোবৰ 2026 তাৰিখে সন্ধিয়া 6 বজাত বাছ ষ্টপত মোৰ বেগৰ পৰা মোবাইল ফোনটো কোনো অচিনাক্ত ব্যক্তিয়ে লৈ যায়। ফোনৰ মডেল Sample Phone X আৰু IMEI 123456789012345। ফোনটোৰ ক্ৰয় ৰচিদ মোৰ ওচৰত আছে। মই সন্দেহ কৰা কোনো নিৰ্দিষ্ট ব্যক্তিৰ নাম দিব পৰা নাই।",
        "expected_relief": "অভিযোগটো গ্ৰহণ কৰি আইন অনুসৰি তদন্ত কৰা হওক আৰু ফোনটো উদ্ধাৰৰ বাবে ব্যৱস্থা লোৱা হওক। অভিযোগ গ্ৰহণৰ লিখিত স্বীকৃতি বিচাৰিছোঁ।", "place": "গুৱাহাটী"
    }),
    ("resignation_letter", "urdu", {
        "applicant_name": "علی خان", "designation": "اکاؤنٹس اسسٹنٹ", "applicant_mobile": "9000000004",
        "information_sought": "میں ذاتی وجوہات کی بنا پر اپنے عہدے سے استعفیٰ پیش کرتا ہوں۔ میری ملازمت کی شرائط کے مطابق نوٹس کی مدت 30 دن ہے۔ آخری کام کا دن 9 نومبر 2026 رکھنے کی درخواست ہے۔ اس تاریخ تک ذمہ داریوں اور ریکارڈ کی حوالگی مکمل کروں گا۔ استعفے کی وصولی اور آخری کام کے دن کی تحریری تصدیق کی درخواست ہے۔", "employment_end_date": "2026-11-09", "place": "لکھنؤ"
    }),
]

async def main():
    configure_logging()
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=repo.parent / "output" / "pdf" / "demo_drafts")
    output = parser.parse_args().output_dir
    scratch = repo.parent / "temp" / "five_demo_drafts_quality8"
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    engine = LegalDraftEngine()
    results = []
    for index, (template_id, language, fields) in enumerate(SAMPLES, 1):
        print(f"START {index} {template_id} {language}", flush=True)
        request = DraftPreviewRequest(draft_id=template_id, language=language, fields=fields)
        from app.drafting.public_localization import prime_public_labels
        for attempt in range(3):
            if await prime_public_labels(language, get_template(template_id), engine.llm):
                break
            print(f"RETRY public labels {language} {attempt + 1}", flush=True)
        saved = scratch / f"{index}_response.json"
        response = DraftGenerateResponse.model_validate_json(saved.read_text(encoding="utf-8")) if saved.exists() else await engine.preview(request)
        if response.generation_mode == "deterministic":
            previous = response.sections
            response.sections = engine._deterministic_sections(get_template(template_id), request)
            for key in ("Signature Block", "Signature", "Verification", "Request"):
                if key in previous:
                    response.sections[key] = previous[key]
            if "Request" in response.sections:
                response.sections.pop("Prayer", None)
        # Re-exporting a cached fictional AI sample must apply the current
        # local guards, rather than preserve an older unsafe clause verbatim.
        from app.drafting.engine import _word_count, clock, format_localized_date
        from app.drafting.quality_policy import (
            clean_generated_sections,
            remove_duplicate_supplemental_fields,
        )

        template = get_template(template_id)
        response.sections = clean_generated_sections(response.sections, fields, language, "None retrieved.", template, format_localized_date(clock.today(), language))
        if template.category == "Application" and "Applicant Details" in response.sections:
            response.sections["Applicant Details"] = engine._applicant_block(fields, language)
            if fields.get("public_authority_name"):
                response.sections["To"] = fields["public_authority_name"]
        engine._ensure_verbatim_fields(response.sections, template, fields, language)
        response.sections = remove_duplicate_supplemental_fields(response.sections, template, fields, language)
        from app.drafting.agreement_layout import overview, prepare_agreement

        if template.category == "Contract":
            response.sections["Signatures"] = engine._contract_signatures_block(fields, language, template_id)
            response.sections = prepare_agreement(template, fields, response.sections, language)
        response.audit_findings = engine._audit_findings(template, response.sections, fields)
        response.full_text = engine._render_full_text(response.sections, language, template)
        response.word_count = _word_count(response.sections)
        response = DraftGenerateResponse.model_validate(response.model_dump())
        (scratch / f"{index}_response.json").write_text(response.model_dump_json(indent=2), encoding="utf-8")
        (scratch / f"{index}_inputs.json").write_text(request.model_dump_json(indent=2), encoding="utf-8")
        if response.status != "complete" or not response.sections:
            raise RuntimeError(f"Incomplete {template_id}: {response.missing_fields}")
        template = get_template(template_id)
        path = output / f"{index:02}_{template_id}_{language}.pdf"
        from app.drafting.export import profile_for_template

        options = ExportOptions(generated_on=format_localized_date(clock.today(), language), flowing_letter=template.category == "Notice" or template_id in advocate_register.FLOWING_LETTER_DRAFTS or (template.category == "Application" and profile_for_template(template) == "letter"),
                                layout_profile=profile_for_template(template),
                                review_pending=response.review_status == "pending", review_label=response.ui_text["review_pending"])
        from dataclasses import replace

        options = replace(options, template_id=template_id, overview_rows=overview(template, fields, language))
        engine.exporters["pdf"].export(response.template_name, response.sections, path, language, options)
        import pymupdf
        doc = pymupdf.open(path)
        response.estimated_page_count = len(doc)
        (scratch / f"{index}_response.json").write_text(response.model_dump_json(indent=2), encoding="utf-8")
        for page_index, page in enumerate(doc):
            page.get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3)).save(scratch / f"{index}_page_{page_index + 1}.png")
        row = {"template": template_id, "language": language, "mode": response.generation_mode, "pages": len(doc), "words": response.word_count, "audit_findings": response.audit_findings, "pdf": str(path)}
        results.append(row)
        (scratch / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print("DONE " + json.dumps(row, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    asyncio.run(main())
