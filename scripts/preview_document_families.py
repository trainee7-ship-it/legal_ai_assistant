"""Fictional format previews, using the application's real PDF exporter.

No attachment text, case facts, advocate identity or statutory claims are
copied into these layout-only examples. No model call is required.
"""
import sys
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo))
from app.core.windows_runtime import repair_windows_host_env

repair_windows_host_env()
from app.drafting.export import ExportOptions, PdfDraftExporter, profile_for_template
from app.drafting.templates import get_template


def main():
    output = repo.parent / "output/pdf/balanced_drafts"
    scratch = repo.parent / "temp/balanced_family_previews"
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    examples = [
        ("police_complaint", "english", "Application to Record a Police Complaint", {
            "Recipient": "The Station House Officer\nDemo Police Station\nJaipur, Rajasthan",
            "Subject": "Request to record a complaint regarding a missing wallet",
            "Introduction": "Sir/Madam,",
            "Complainant Details": "I, Demo Applicant, residing at 12 Example Road, Jaipur, Rajasthan, submit the following account:",
            "Facts of the Case": "On 1 October 2026, at approximately 6:00 PM, I noticed that my wallet was missing while returning from Demo Market.\n\nI checked my bag and the route I had travelled but could not locate it. The wallet contained a demo identification card.\n\nI do not know how it went missing and cannot identify any person responsible.",
            "Request": "Please record this complaint, make appropriate inquiries, and provide an acknowledgment. I can provide further details when required.",
            "Signature Block": "Yours faithfully,\n\nSignature: ____________________\nDemo Applicant\nMobile: 9000000006\nPlace: Jaipur",
            "Enclosures": "1. Copy of the demo identification record.",
        }),
        ("consumer_complaint", "hindi", "उपभोक्ता शिकायत", {
            "Recipient": "माननीय अध्यक्ष,\nजिला उपभोक्ता विवाद प्रतितोष आयोग,\nजयपुर, राजस्थान।",
            "Subject": "खरीदे गए घरेलू उपकरण में खराबी के संबंध में शिकायत।",
            "Complainant Details": "नमूना आवेदक\n12 उदाहरण मार्ग, जयपुर, राजस्थान\nमोबाइल: 9000000007",
            "Introduction": "महोदय, मैं नीचे दिए गए खरीद और शिकायत के विवरण आयोग के समक्ष प्रस्तुत करता हूँ।",
            "Facts of the Case": "1. मैंने 1 सितंबर 2026 को नमूना उपकरण दुकान से एक घरेलू मिक्सर खरीदा। भुगतान की राशि ₹5,000 थी और रसीद संख्या DEMO-20 है।\n\n2. 3 सितंबर 2026 को उपकरण चालू नहीं हुआ। मैंने उसी दिन दुकान को लिखित संदेश भेजकर समस्या बताई।\n\n3. 10 सितंबर 2026 को दुकान ने उपकरण जाँच के लिए लिया। 10 अक्टूबर 2026 तक मुझे उपकरण वापस नहीं मिला और धनवापसी भी नहीं हुई।\n\n4. खरीद रसीद, लिखित संदेश और उपकरण जमा करने की पर्ची की प्रतियाँ उपलब्ध हैं।",
            "Prayer": "अतः आयोग से विनम्र अनुरोध है कि:\n\n(क) प्रस्तुत अभिलेखों और दोनों पक्षों के कथनों पर विचार किया जाए।\n\n(ख) शिकायत सही पाए जाने पर ₹5,000 की धनवापसी की उचित राहत प्रदान की जाए।",
            "Verification": "मैं पुष्टि करता हूँ कि इस नमूना शिकायत में दिया गया विवरण ऊपर प्रस्तुत अभिलेखों और मेरे बताए घटनाक्रम के अनुसार लिखा गया है।",
            "Signature Block": "स्थान: जयपुर\nदिनांक: 10 अक्टूबर 2026\n\nहस्ताक्षर: ____________________\nनमूना आवेदक",
            "Enclosures": "1. खरीद रसीद DEMO-20 की प्रति।\n2. लिखित संदेशों की प्रतियाँ।\n3. उपकरण जमा करने की पर्ची की प्रति।",
        }),
    ]
    import pymupdf

    for index, (template_id, language, title, sections) in enumerate(examples, 1):
        options = ExportOptions(layout_profile=profile_for_template(get_template(template_id)), flowing_letter=template_id == "police_complaint", generated_on="10 October 2026" if language == "english" else "10 अक्टूबर 2026", template_id=template_id)
        path = output / f"{template_id}_{language}_format_preview.pdf"
        PdfDraftExporter().export(title, sections, path, language, options)
        with pymupdf.open(path) as document:
            for page_number, page in enumerate(document, 1):
                page.get_pixmap(matrix=pymupdf.Matrix(1.3, 1.3)).save(scratch / f"{index}_page_{page_number}.png")
            print(f"{path.name}: {len(document)} pages", flush=True)


if __name__ == "__main__":
    main()
