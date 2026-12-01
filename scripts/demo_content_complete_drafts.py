"""Real drafting-provider examples using only fictional, detailed source facts."""
import argparse
import asyncio
import json
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from app.core.windows_runtime import repair_windows_host_env

repair_windows_host_env()
from app.core.config import settings
from app.core.logger import configure_logging
from app.drafting.engine import LegalDraftEngine, _word_count, clock, format_localized_date
from app.drafting.export import ExportOptions
from app.drafting.field_label_translations import localized_field_label
from app.drafting.templates import get_template
from app.schemas.drafting import DraftGenerateResponse, DraftPreviewRequest


async def main():
    configure_logging()
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    # This fictional content test does not determine law or retrieve statutes.
    # The setting is changed only in this process; no .env or DB is modified.
    settings.draft_legal_context_enabled = False
    output = repo.parent / "output/pdf/content_complete"
    scratch = repo.parent / "temp/content_complete"
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    cases = [
        ("english", {
            "applicant_name": "Demo Buyer", "applicant_address": "12 Example Road, Jaipur, Rajasthan", "applicant_mobile": "9000000008",
            "respondent_name": "Demo Furniture Store", "respondent_address": "24 Sample Road, Jaipur, Rajasthan", "place": "Jaipur", "claim_amount": "45000",
            "facts": "On 1 September 2026 I ordered a dining table and four chairs from Demo Furniture Store for INR 45,000. Before payment the store sent a written quotation identifying the items and promising delivery by 15 September 2026. I paid the full amount by bank transfer on 1 September 2026. The store issued invoice DEMO-1001 and acknowledged the payment in writing. No items arrived on the promised date. On 16 September 2026 I sent a message asking for delivery. On 18 September 2026 the store replied that delivery would take place by 25 September 2026. That revised date also passed without delivery. On 26 September 2026 I asked the store either to deliver the complete order or refund my payment. On 30 September 2026 the store said it would arrange a refund but gave no payment date. I sent a final reminder on 5 October 2026. As of 10 October 2026 no furniture and no refund had been received. I request return of my payment, rather than a further delivery promise.",
            "background_details": "The order was for household use. The items and delivery date were recorded in the written quotation before payment.",
            "chronology_details": "Order and payment: 1 September 2026; initial delivery promise: 15 September 2026; revised promise: 25 September 2026; refund requested: 26 September 2026; latest position confirmed: 10 October 2026.",
            "prior_actions": "Messages were sent on 16 September, 26 September and 5 October 2026. The store responded on 18 September and 30 September 2026 as described in the facts.",
            "available_documents": "Quotation; invoice DEMO-1001; bank-transfer receipt; copies of the described messages.", "payment_status": "The full INR 45,000 was paid; no refund has been received.",
            "expected_relief": "Refund INR 45,000 within 15 days after receiving this notice, with written confirmation of the refund. No interest, compensation or notice charges are requested.",
        }),
        ("hindi", {
            "applicant_name": "नमूना खरीदार", "applicant_address": "12 उदाहरण मार्ग, जयपुर, राजस्थान", "applicant_mobile": "9000000009",
            "respondent_name": "नमूना फर्नीचर स्टोर", "respondent_address": "24 नमूना मार्ग, जयपुर, राजस्थान", "place": "जयपुर", "claim_amount": "32000",
            "facts": "मैंने 1 सितंबर 2026 को नमूना फर्नीचर स्टोर से एक पलंग और एक अलमारी खरीदने का आदेश दिया। कुल कीमत 32000 रुपये तय हुई। भुगतान से पहले स्टोर ने सामान का विवरण और 15 सितंबर 2026 तक आपूर्ति का वादा लिखित रूप में दिया। मैंने 1 सितंबर 2026 को पूरी राशि बैंक हस्तांतरण से दी। स्टोर ने रसीद DEMO-1002 जारी की और भुगतान मिलने की लिखित पुष्टि की। तय तारीख तक कोई सामान नहीं मिला। 16 सितंबर 2026 को मैंने संदेश भेजकर आपूर्ति की स्थिति पूछी। 18 सितंबर 2026 को स्टोर ने 25 सितंबर 2026 तक सामान देने का नया वादा किया। यह तारीख भी बिना आपूर्ति के बीत गई। 26 सितंबर 2026 को मैंने पूरी राशि वापस करने का अनुरोध किया। 30 सितंबर 2026 को स्टोर ने धनवापसी की व्यवस्था करने की बात कही, लेकिन भुगतान की तारीख नहीं बताई। मैंने 5 अक्टूबर 2026 को अंतिम अनुस्मारक भेजा। 10 अक्टूबर 2026 तक न सामान मिला और न धनवापसी हुई। अब मैं आपूर्ति के नए वादे के बजाय अपने भुगतान की वापसी चाहता हूँ।",
            "background_details": "खरीद घरेलू उपयोग के लिए थी। सामान, कीमत और आपूर्ति की तारीख भुगतान से पहले लिखित रूप में तय हुई थी।",
            "chronology_details": "आदेश और भुगतान: 1 सितंबर 2026। पहली आपूर्ति तारीख: 15 सितंबर 2026। संशोधित तारीख: 25 सितंबर 2026। धनवापसी का अनुरोध: 26 सितंबर 2026। अंतिम स्थिति: 10 अक्टूबर 2026।",
            "prior_actions": "16 सितंबर, 26 सितंबर और 5 अक्टूबर 2026 को संदेश भेजे। स्टोर ने 18 सितंबर और 30 सितंबर 2026 को ऊपर बताए उत्तर दिए।",
            "available_documents": "लिखित प्रस्ताव, रसीद DEMO-1002, बैंक हस्तांतरण की रसीद और बताए गए संदेशों की प्रतियाँ।", "payment_status": "पूरे 32000 रुपये दिए जा चुके हैं और कोई धनवापसी नहीं मिली है।",
            "expected_relief": "नोटिस मिलने के 15 दिनों के भीतर पूरे 32000 रुपये वापस किए जाएँ और लिखित पुष्टि दी जाए। ब्याज, मुआवजा या नोटिस शुल्क नहीं माँगा गया है।",
        }),
    ]
    engine = LegalDraftEngine()
    import pymupdf

    results = []
    for language, fields in cases:
        print("START " + language, flush=True)
        request = DraftPreviewRequest(draft_id="legal_notice", language=language, fields=fields)
        saved = scratch / f"{language}_response.json"
        response = DraftGenerateResponse.model_validate_json(saved.read_text(encoding="utf-8")) if args.reuse and saved.exists() else await engine.preview(request)
        if args.reuse:
            template = get_template("legal_notice")
            from app.drafting.public_localization import prime_public_labels

            if not await prime_public_labels(language, template, engine.llm):
                raise RuntimeError("Public labels are not ready for this language")
            response.sections.pop("Consequences", None)
            label = localized_field_label(template.draft_id, template.get_field("payment_status"), language)
            if "Facts of the Case" in response.sections:
                import re

                paragraphs = response.sections["Facts of the Case"].split("\n\n")
                response.sections["Facts of the Case"] = "\n\n".join(paragraph for paragraph in paragraphs if not re.sub(r"^\d+[.)]\s*", "", paragraph).startswith(label + ":"))
            response.word_count = _word_count(response.sections)
            response.full_text = engine._render_full_text(response.sections, language, template)
            response.audit_findings = engine._audit_findings(template, response.sections, fields)
            response = DraftGenerateResponse.model_validate(response.model_dump())
        if response.status != "complete":
            raise RuntimeError("The demo is missing required details")
        (scratch / f"{language}_response.json").write_text(response.model_dump_json(indent=2), encoding="utf-8")
        path = output / f"legal_notice_{language}_complete.pdf"
        options = ExportOptions(layout_profile="letter", flowing_letter=True, template_id="legal_notice", generated_on=format_localized_date(clock.today(), language))
        engine.exporters["pdf"].export(response.template_name, response.sections, path, language, options)
        with pymupdf.open(path) as document:
            for n, page in enumerate(document, 1):
                page.get_pixmap(matrix=pymupdf.Matrix(1.2, 1.2)).save(scratch / f"{language}_{n}.png")
            row = {"language": language, "mode": response.generation_mode, "words": response.word_count, "pages": len(document), "content_status": response.content_status}
            results.append(row)
            print(json.dumps(row), flush=True)
        (scratch / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
