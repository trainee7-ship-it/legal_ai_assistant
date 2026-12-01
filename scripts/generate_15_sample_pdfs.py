"""Create fifteen fictional demonstration drafts using the configured engine."""

import asyncio
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.core.windows_runtime import repair_windows_host_env

repair_windows_host_env()
from app.drafting.engine import LegalDraftEngine, clock, format_localized_date
from app.drafting.export import ExportOptions, profile_for_template
from app.drafting.agreement_layout import overview
from app.drafting.templates import get_template
from app.schemas.drafting import DraftPreviewRequest
from generate_five_demo_drafts import SAMPLES
import pymupdf

OUT = ROOT / "output/pdf/sample_drafts_15"
QA = ROOT / "tmp/pdfs/sample_drafts_15"


def samples():
    en = dict(
        applicant_name="Aarav Mehta (Sample)",
        applicant_address="12 Sample Lane, Jaipur, Rajasthan",
        applicant_mobile="9000000001",
        place="Jaipur",
        designation="Accounts Assistant",
        bank_name="Sample Bank, Jaipur Branch",
        account_number="DEMO-ACCOUNT-001",
    )
    hi = dict(
        applicant_name="आरव शर्मा (नमूना)",
        applicant_address="12 नमूना मार्ग, जयपुर, राजस्थान",
        applicant_mobile="9000000001",
        place="जयपुर",
        designation="लेखा सहायक",
        bank_name="नमूना बैंक, जयपुर शाखा",
        account_number="DEMO-ACCOUNT-002",
    )
    rows = [SAMPLES[0], SAMPLES[1], SAMPLES[2]]

    def add(t, l, **f):
        rows.append((t, l, {**(hi if l == "hindi" else en), **f}))

    add(
        "employment_leave_application",
        "hindi",
        information_sought="पारिवारिक कार्यक्रम के लिए 5 नवंबर 2026 से 7 नवंबर 2026 तक तीन दिन का अर्जित अवकाश मंजूर किया जाए। लंबित काम 4 नवंबर तक सहकर्मी को सौंप दूँगा। 9 नवंबर 2026 को कार्यालय में उपस्थित होऊँगा।",
    )
    add(
        "experience_certificate_request",
        "english",
        information_sought="Please issue an experience certificate confirming my employment as Accounts Assistant from 1 April 2024 to 30 September 2026 at Demo Services Pvt Ltd. Please record only verified employment dates and duties. I need the certificate for a future job application and request a digital copy at sample@example.test.",
    )
    add(
        "employment_noc_request",
        "hindi",
        information_sought="मैं नमूना सर्विसेज में 1 अप्रैल 2024 से लेखा सहायक के पद पर कार्यरत हूँ। 15 नवंबर 2026 को निर्धारित उच्च अध्ययन प्रवेश साक्षात्कार में भाग लेने के लिए अनापत्ति प्रमाणपत्र जारी करने का अनुरोध है। प्रमाणपत्र केवल साक्षात्कार में भाग लेने के उद्देश्य से चाहिए।",
    )
    add(
        "account_closure_application",
        "english",
        information_sought="Please close my savings account DEMO-ACCOUNT-001 because I no longer require it. Please inform me of any outstanding charges before closure, pay the remaining balance by account-payee cheque in my name, and provide written confirmation after closure. I will surrender the unused cheque book and debit card at the branch.",
    )
    add(
        "residence_certificate_application",
        "hindi",
        information_sought="मैं 1 अप्रैल 2022 से 12 नमूना मार्ग, जयपुर, राजस्थान पर निवास करता हूँ। शैक्षणिक प्रवेश हेतु निवास प्रमाणपत्र जारी करने का अनुरोध है। पहचान प्रमाण और किरायानामा की प्रतियां आवेदन के साथ प्रस्तुत की जाएंगी। आवश्यक सत्यापन के लिए उपलब्ध हूँ।",
    )
    add(
        "noc_application",
        "english",
        information_sought="Please issue a no-dues certificate for the education loan linked to DEMO-ACCOUNT-001. The final instalment of INR 5,000 was paid on 20 October 2026 under reference DEMO-PAY-001. Please verify the ledger and inform me if any amount remains outstanding before issuing the certificate.",
    )
    add(
        "address_affidavit",
        "hindi",
        affidavit_purpose="पते के सत्यापन हेतु",
        facts="मैं 32 वर्ष का हूँ और 1 अप्रैल 2022 से 12 नमूना मार्ग, जयपुर, राजस्थान में किरायेदार के रूप में रहता हूँ। यही मेरा वर्तमान पत्राचार पता है। पते के समर्थन में किरायानामा उपलब्ध है। यह शपथपत्र पते के सत्यापन के लिए प्रस्तुत किया जाना है।",
    )
    add(
        "lost_document_affidavit",
        "english",
        lost_document_name="Class XII marksheet",
        document_identifier="DEMO-CERT-2020-014",
        loss_date="2026-10-12",
        loss_place="Sample Market, Jaipur",
        affidavit_purpose="Application for a duplicate marksheet from the issuing school",
        facts="I am 32 years old. My original Class XII marksheet, number DEMO-CERT-2020-014, issued by Demo Senior Secondary School in 2020, was lost from my document folder while travelling through Sample Market, Jaipur on 12 October 2026. I searched my bag and the route but did not find it. I need a duplicate for my educational records. This is a fictional demonstration statement, not a sworn or attested document.",
    )
    add(
        "demand_notice",
        "hindi",
        respondent_name="नमूना ट्रेडर्स",
        respondent_address="24 उदाहरण मार्ग, जयपुर, राजस्थान",
        facts="1 अगस्त 2026 को नमूना ट्रेडर्स ने कार्यालय सामग्री का आदेश दिया। मैंने 5 अगस्त 2026 को 18000 रुपये की सामग्री पहुंचाई। प्राप्ति रसीद और बिल DEMO-INV-018 उपलब्ध हैं। भुगतान की सहमत तिथि 5 सितंबर 2026 थी। 10 सितंबर और 1 अक्टूबर 2026 को लिखित स्मरण भेजा। 28 अक्टूबर 2026 तक कोई भुगतान प्राप्त नहीं हुआ है।",
        expected_relief="नोटिस प्राप्त होने के 15 दिनों के भीतर बकाया 18000 रुपये का भुगतान और भुगतान की लिखित पुष्टि की जाए। ब्याज या अतिरिक्त क्षतिपूर्ति की मांग नहीं है।",
    )
    add(
        "cyber_crime_complaint",
        "english",
        city="Jaipur",
        incident_date="2026-10-20",
        fraud_amount="8000",
        transaction_id="DEMO-TXN-008",
        police_station="Cyber Crime Police Station, Jaipur",
        facts="On 20 October 2026 at about 11 am, an unknown caller claimed to arrange a refund for an online purchase and sent a payment link. After I entered payment details, INR 8,000 was debited from my Sample Bank account under reference DEMO-TXN-008. I did not intend to make this payment. I informed the bank the same day and requested blocking of the affected payment facility. Screenshots, the message and bank debit record are available. Please record my complaint, investigate the transaction and help trace the funds. No particular person is identified as responsible.",
    )
    add(
        "police_complaint",
        "marathi",
        applicant_name="अमोल पाटील (नमुना)",
        applicant_address="12 नमुना मार्ग, पुणे, महाराष्ट्र",
        police_station="शिवाजीनगर पोलीस ठाणे, पुणे",
        incident_location="नमुना बाजार बस थांबा, पुणे",
        place="पुणे",
        facts="20 ऑक्टोबर 2026 रोजी सायंकाळी सहा वाजता बस थांब्यावर माझ्या बॅगेत ठेवलेला मोबाईल अज्ञात व्यक्तीने काढून नेला. फोनचा नमुना क्रमांक DEMO-PHONE-014 आहे. खरेदीची पावती उपलब्ध आहे. कोणत्याही विशिष्ट व्यक्तीवर संशय नाही. घटनेनंतर मी सेवा पुरवठादाराला सिम बंद करण्याची विनंती केली.",
        expected_relief="माझी तक्रार नोंदवून कायद्यानुसार तपास करावा आणि फोन शोधण्यासाठी योग्य कार्यवाही करावी. तक्रार प्राप्त झाल्याची लेखी पोच द्यावी.",
    )
    add(
        "resignation_letter",
        "bengali",
        applicant_name="অরিন্দম দাস (নমুনা)",
        designation="হিসাব সহকারী",
        place="কলকাতা",
        information_sought="ব্যক্তিগত কারণে আমি নমুনা সার্ভিসেস প্রতিষ্ঠানের হিসাব সহকারী পদ থেকে পদত্যাগ করছি। চুক্তি অনুযায়ী ত্রিশ দিনের নোটিশ দিচ্ছি এবং 27 নভেম্বর 2026 তারিখকে শেষ কর্মদিবস হিসেবে অনুমোদনের অনুরোধ করছি। ওই তারিখের মধ্যে দায়িত্ব ও নথিপত্র হস্তান্তর করব। পদত্যাগপত্র প্রাপ্তির এবং শেষ কর্মদিবসের লিখিত নিশ্চিতকরণ চাই।",
        employment_end_date="2026-11-27",
    )
    return rows


async def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--five-hindi-english", action="store_true")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Generate new model responses instead of reusing cached drafts",
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output_dir = OUT.parent / "sample_drafts_5_official" if args.five_hindi_english else OUT
    output_dir = args.output_dir or output_dir
    selected = [
        (index, item)
        for index, item in enumerate(samples(), 1)
        if not args.five_hindi_english or index in {1, 2, 4, 5, 7}
    ]
    output_dir.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    engine = LegalDraftEngine()

    class LabelClient:
        async def chat(self, *args, **kwargs):
            result = await engine.llm.chat(*args, **kwargs)
            (QA / "last_label_response.txt").write_text(result.content, encoding="utf-8")
            # Some models insert Markdown stars into JSON key names.
            # Repair only that exact formatting error; retain translated values.
            import re

            try:
                payload = json.loads(
                    re.sub(r"^```(?:json)?\s*|\s*```$", "", result.content.strip())
                )
                original = json.loads(args[0][0].content.split("\n", 1)[1])
                repaired = {key.replace("*", ""): value for key, value in payload.items()}
                if set(repaired) == set(original):
                    result = result.model_copy(
                        update={"content": json.dumps(repaired, ensure_ascii=False)}
                    )
            except (ValueError, IndexError, AttributeError):
                pass
            return result

    label_client = LabelClient()
    semaphore = asyncio.Semaphore(2)

    async def one(i, item):
        async with semaphore:
            tid, lang, fields = item
            stem = f"{i:02}_{tid}_{lang}"
            print("START " + stem, flush=True)
            request = DraftPreviewRequest(draft_id=tid, language=lang, fields=fields)
            saved = QA / (stem + ".json")
            from app.schemas.drafting import DraftGenerateResponse
            from app.drafting.public_localization import prime_public_labels

            for attempt in range(4):
                if await prime_public_labels(lang, get_template(tid), label_client):
                    break
                print(f"RETRY labels {stem} {attempt + 1}", flush=True)
            response = (
                DraftGenerateResponse.model_validate_json(saved.read_text(encoding="utf-8"))
                if saved.exists() and not args.fresh
                else await engine.preview(request)
            )
            saved.write_text(response.model_dump_json(indent=2), encoding="utf-8")
            if response.status != "complete" or not response.sections:
                raise RuntimeError(f"{stem}: {response.missing_fields}")
            template = get_template(tid)
            options = ExportOptions(
                template_id=tid,
                layout_profile=profile_for_template(template),
                generated_on=format_localized_date(clock.today(), lang),
                flowing_letter=template.category == "Notice" or template.category == "Application",
                overview_rows=overview(template, fields, lang),
            )
            path = output_dir / (stem + ".pdf")
            engine.exporters["pdf"].export(
                response.template_name, response.sections, path, lang, options
            )
            with pymupdf.open(path) as doc:
                for n, page in enumerate(doc):
                    page.get_pixmap(matrix=pymupdf.Matrix(0.8, 0.8)).save(
                        QA / f"{stem}_{n + 1}.png"
                    )
                row = dict(
                    file=path.name,
                    template=tid,
                    language=lang,
                    pages=len(doc),
                    mode=response.generation_mode,
                    words=response.word_count,
                    review_status=response.review_status,
                )
            print("DONE " + json.dumps(row), flush=True)
            return row

    results = await asyncio.gather(*(one(i, item) for i, item in selected), return_exceptions=True)
    failures = [str(row) for row in results if isinstance(row, Exception)]
    rows = [row for row in results if not isinstance(row, Exception)]
    (output_dir / "manifest.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures:
        raise RuntimeError(failures)
    with zipfile.ZipFile(
        output_dir.parent
        / (
            (output_dir.name + ".zip")
            if args.output_dir
            else "5_hindi_english_official_drafts.zip"
            if args.five_hindi_english
            else "15_multilingual_sample_drafts.zip"
        ),
        "w",
        zipfile.ZIP_DEFLATED,
    ) as bundle:
        for path in sorted(output_dir.glob("*")):
            bundle.write(path, path.name)
    print(f"COMPLETE {len(rows)} PDFs", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
