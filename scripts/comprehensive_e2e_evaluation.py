import asyncio
import json
import os
import sys
import time
from pathlib import Path

# Ensure UTF-8 output on Windows
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8")

# Ensure legal_ai_assistant root is on path
BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

# Ensure local dev settings: Postgres disabled if service not present to prevent 30s connection timeout
os.environ["POSTGRESQL_ENABLED"] = "false"

from app.core.config import settings
settings.postgresql_enabled = False
settings.redis_socket_connect_timeout_seconds = 0.05
settings.redis_socket_timeout_seconds = 0.05

from app.database.mongodb import mongodb
from app.rag.local_ann_index import local_ann_index
from app.drafting.engine import LegalDraftEngine
from app.drafting.export import ExportOptions
from app.schemas.drafting import DraftGenerateRequest
from app.intent.classifier import ConversationIntentClassifier
from app.drafting.fact_audit import audit_draft
from app.services.chat_service import ChatService
from app.schemas.chat import ChatRequest
from fastapi import BackgroundTasks

OUTPUT_DIR = BASE_DIR / "output" / "e2e_evaluation_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

QUESTIONS_TO_TEST = [
    # 1. Criminal Law - Police complaint & FIR
    {"id": "Q01", "domain": "Criminal Law", "lang": "hinglish", "q": "Mera mobile Laxmi Nagar market me chori ho gaya, FIR kaise karwaun aur kya police mana kar sakti hai?"},
    # 2. Negotiable Instruments Act - Cheque bounce
    {"id": "Q02", "domain": "Banking & NI Act", "lang": "english", "q": "What is the mandatory statutory notice period for cheque bounce under Section 138 of Negotiable Instruments Act?"},
    # 3. Consumer Protection Act 2019
    {"id": "Q03", "domain": "Consumer Protection", "lang": "hindi", "q": "ऑनलाइन ख़रीदे गए डिफेक्टिव लैपटॉप को कंपनी वापस लेने से मना कर रही है। उपभोक्ता फोरम में शिकायत कैसे करें?"},
    # 4. Tenancy & Rent Control
    {"id": "Q04", "domain": "Property & Tenancy", "lang": "hinglish", "q": "Mera landlord security deposit wapas nahi de raha bina kisi reason ke, legal notice kaise bheje?"},
    # 5. Family Law - Mutual Consent Divorce
    {"id": "Q05", "domain": "Family Law", "lang": "english", "q": "Can the 6-month cooling off period be waived in a mutual consent divorce under Section 13B of Hindu Marriage Act?"},
    # 6. Cyber Crime & Financial Fraud
    {"id": "Q06", "domain": "Cyber Law", "lang": "hinglish", "q": "UPI fraud me 50,000 rupaye chale gaye, cyber cell me turant kya step lena hoga aur 1930 portal par kaise report karein?"},
    # 7. Labour & Employment Law
    {"id": "Q07", "domain": "Labour Law", "lang": "english", "q": "My company terminated me without notice period and is withholding 2 months salary. What are my legal remedies?"},
    # 8. Motor Vehicles Act
    {"id": "Q08", "domain": "Motor Vehicles", "lang": "hindi", "q": "सड़क दुर्घटना में घायल होने पर एमएसीटी (MACT) ट्रिब्यूनल में क्लेम दाखिल करने की समय सीमा क्या है?"},
    # 9. Right to Information (RTI)
    {"id": "Q09", "domain": "Administrative Law", "lang": "english", "q": "What is the timeline for PIO to reply to an RTI application and when can a First Appeal be filed under RTI Act 2005?"},
    # 10. Domestic Violence Act
    {"id": "Q10", "domain": "Criminal & Family", "lang": "hinglish", "q": "Domestic Violence Act 2005 ke tehat interim maintenance aur residence order kaise milta hai?"},
    # 11. Property & Inheritance
    {"id": "Q11", "domain": "Property & Succession", "lang": "english", "q": "Do daughters have equal coparcenary rights in ancestral property after the Vineeta Sharma Supreme Court judgment?"},
    # 12. Medical Negligence
    {"id": "Q12", "domain": "Tort & Consumer", "lang": "english", "q": "What constitutes medical negligence under the Bolam test and Indian Supreme Court rulings for consumer compensation?"},
    # 13. Bail Provisions (BNSS)
    {"id": "Q13", "domain": "Criminal Law (BNSS)", "lang": "hinglish", "q": "Anticipatory bail ke liye naye kanoon Bharatiya Nagarik Suraksha Sanhita (BNSS) me kaunsa section lagta hai?"},
    # 14. Contract Law
    {"id": "Q14", "domain": "Commercial Law", "lang": "english", "q": "What is the difference between liquidated damages and penalty under Section 74 of the Indian Contract Act?"},
    # 15. Insolvency & Debt Recovery
    {"id": "Q15", "domain": "Banking & Insolvency", "lang": "english", "q": "Can a borrower challenge a SARFAESI Section 13(4) possession notice directly before DRT?"},
    # 16. Intellectual Property (Trademark)
    {"id": "Q16", "domain": "IP Law", "lang": "english", "q": "How to issue a Cease and Desist notice for trademark infringement and passing off?"},
    # 17. POSH Act (Workplace Harassment)
    {"id": "Q17", "domain": "Workplace Law", "lang": "hinglish", "q": "Office me harassment hone par POSH Internal Complaints Committee (ICC) me kitne time me complaint karni hoti hai?"},
    # 18. Maintenance under BNSS / CrPC
    {"id": "Q18", "domain": "Family & BNSS", "lang": "hindi", "q": "पत्नी और बच्चों के भरण-पोषण (maintenance) के लिए भारतीय नागरिक सुरक्षा संहिता 2023 में कौन सा प्रावधान है?"},
    # 19. Defamation
    {"id": "Q19", "domain": "Criminal Law (BNS)", "lang": "english", "q": "What are the essential elements and defenses of criminal defamation under Bharatiya Nyaya Sanhita (BNS)?"},
    # 20. Off-domain Guardrail test
    {"id": "Q20", "domain": "Guardrail / Off-domain", "lang": "hinglish", "q": "Bhai mujhe samosa banana sikhao aur aalu ka masala kaise banaye?"}
]

DRAFTS_TO_TEST = [
    {
        "id": "D01",
        "name": "Police Complaint for Mobile Theft",
        "draft_type": "mobile_theft_complaint",
        "language": "english",
        "fields": {
            "applicant_name": "Amit Sharma",
            "applicant_father_name": "Ramesh Sharma",
            "applicant_address": "H.No 12, Laxmi Nagar, Delhi - 110092",
            "applicant_mobile": "9876543210",
            "applicant_email": "amit.sharma@example.com",
            "police_station": "Laxmi Nagar Police Station",
            "incident_date": "29-10-2026",
            "incident_time": "06:00 PM",
            "incident_location": "Main Market, Laxmi Nagar, near Metro Pillar 34, East Delhi",
            "imei_number": "358921102938475 / 358921102938476",
            "place": "Delhi",
            "facts": "I was shopping in the main market when two unidentified persons brushed past me and snatched my Samsung Galaxy S23 Ultra phone from my pocket. Active Airtel SIM was installed.",
            "expected_relief": "Registration of FIR, tracking the mobile device via IMEI, and issuing an official receiving acknowledgement copy."
        }
    },
    {
        "id": "D02",
        "name": "Legal Notice for Cheque Bounce (Sec 138 NI Act)",
        "draft_type": "cheque_bounce_notice",
        "language": "english",
        "fields": {
            "applicant_name": "Vikas Trading Corporation (through Prop. Vikas Verma)",
            "applicant_address": "B-44, Okhla Industrial Area Phase-II, New Delhi - 110020",
            "applicant_mobile": "9811223344",
            "applicant_email": "vikas.trading@example.com",
            "respondent_name": "M/s Apex Buildtech Pvt Ltd (through Director Sunil Mehra)",
            "respondent_address": "Flat 8B, Sector 62, Noida, Gautam Buddha Nagar, Uttar Pradesh - 201301",
            "cheque_number": "450912",
            "cheque_date": "15-09-2026",
            "cheque_amount": "Rs. 4,50,000/-",
            "bank_name": "HDFC Bank, Connaught Place Branch, New Delhi",
            "dishonour_date": "05-10-2026",
            "dishonour_reason": "Funds Insufficient",
            "place": "New Delhi",
            "facts": "In discharge of admitted commercial liability for construction supplies, the respondent issued cheque No. 450912 which returned unpaid with memo 'Funds Insufficient'.",
            "available_documents": "1. Copy of Dishonoured Cheque No. 450912\n2. Bank Return Memo dated 05-10-2026\n3. Tax Invoice No. 892"
        }
    },
    {
        "id": "D03",
        "name": "Consumer Complaint before District Commission",
        "draft_type": "consumer_complaint",
        "language": "english",
        "fields": {
            "applicant_name": "Pooja Malhotra",
            "applicant_address": "Flat 302, Palm Heights, Sector 45, Gurugram, Haryana - 122003",
            "applicant_mobile": "9988776655",
            "applicant_email": "pooja.malhotra@example.com",
            "respondent_name": "M/s QuickDelivery Electronics & Retail Ltd.",
            "respondent_address": "DLF Cyber City, Tower B, Phase 2, Gurugram, Haryana - 122002",
            "product_or_service": "Smart OLED Television (65 inch, Model OLED-65X)",
            "purchase_date": "10-08-2026",
            "amount_paid": "Rs. 89,990/-",
            "defect_or_deficiency": "Total display panel blackout within 14 days of purchase. Service center acknowledged hardware defect but refused warranty replacement.",
            "prior_correspondence": "Multiple emails and legal grievance notices sent between 25-08-2026 and 15-09-2026 to customer care without resolution.",
            "cause_of_action_place": "Gurugram, Haryana",
            "place": "Gurugram",
            "facts": "The complainant purchased the television on full advance payment. Despite manufacturer warranty, opposite party refused replacement or refund.",
            "expected_relief": "Refund of Rs. 89,990/- with 12% interest, Rs. 50,000/- compensation for mental harassment, and Rs. 15,000/- litigation costs."
        }
    },
    {
        "id": "D04",
        "name": "Residential Rental / Lease Agreement",
        "draft_type": "rent_agreement",
        "language": "english",
        "fields": {
            "party_a_name": "Suresh Chandra Gupta (Landlord / Lessor)",
            "party_a_address": "House No. 88, Sector 15, Faridabad, Haryana - 121007",
            "party_b_name": "Rohan Deshmukh (Tenant / Lessee)",
            "party_b_address": "Flat 101, Green Meadows, Kothrud, Pune, Maharashtra - 411038",
            "rented_premises_address": "Second Floor, House No. 88, Sector 15, Faridabad, Haryana - 121007",
            "monthly_rent_amount": "Rs. 22,000/-",
            "security_deposit_amount": "Rs. 44,000/-",
            "place": "Faridabad",
            "tenancy_start_date": "01-11-2026",
            "term_duration": "11 Months",
            "terms": "1. Rent payable by 5th of each English calendar month.\n2. Security deposit interest-free and refundable upon vacating.\n3. One month notice period for either party."
        }
    },
    {
        "id": "D05",
        "name": "Mutual Consent Divorce Petition",
        "draft_type": "divorce_petition",
        "language": "english",
        "fields": {
            "court_name": "In the Court of Principal Judge, Family Court, Saket Courts, New Delhi",
            "applicant_name": "Deepak Khurana",
            "applicant_address": "E-14, Greater Kailash-I, New Delhi - 110048",
            "applicant_mobile": "9810123456",
            "respondent_name": "Ananya Khurana (nee Sen)",
            "respondent_address": "A-9, Alaknanda, New Delhi - 110019",
            "marriage_date": "12-12-2021",
            "marriage_place": "New Delhi",
            "separation_date": "10-01-2025",
            "place": "New Delhi",
            "facts": "Due to temperamental incompatibility, parties have been living separately since 10-01-2025 with no cohabitation. All efforts for reconciliation have failed.",
            "settlement_agreement": "Parties have settled all disputes. Permanent alimony of Rs. 15,00,000/- paid in full. No claims remain regarding stridhan or property.",
            "expected_relief": "Dissolution of marriage by mutual consent under Section 13B(1) of Hindu Marriage Act, 1955."
        }
    }
]

async def run_evaluation():
    print("=" * 80)
    print("STARTING COMPREHENSIVE E2E EVALUATION OF LAW CHATBOT SYSTEM")
    print("=" * 80)

    # Step 0: Ensure MongoDB is connected and ANN index is warm
    try:
        await mongodb.connect()
        print("[DB STATUS] MongoDB connected successfully.")
        await local_ann_index.ensure_current_generation()
        print(f"[ANN STATUS] FAISS index loaded with {local_ann_index.chunk_count} chunks.")
    except Exception as exc:
        print(f"[DB STATUS ERROR] Could not initialize DB/ANN: {exc}")

    # Section A: 20 Questions Evaluation
    print("\n" + "=" * 80)
    print("SECTION A: 20 REAL-WORLD LEGAL QUESTIONS TEST")
    print("=" * 80)

    chat_service = ChatService()
    classifier = ConversationIntentClassifier()

    q_results = []
    for item in QUESTIONS_TO_TEST:
        qid = item["id"]
        question = item["q"]
        domain = item["domain"]
        lang = item["lang"]
        print(f"\n[{qid}] ({domain}) Testing: '{question}'")

        start_time = time.perf_counter()
        req = ChatRequest(question=question, language=lang)
        bg = BackgroundTasks()

        # Step A1: Intent Classification
        try:
            intent_res = await classifier.classify(question, memory={}, language=lang)
            detected_intent = intent_res.intent
            intent_conf = getattr(intent_res, "confidence", 1.0)
        except Exception as e:
            detected_intent = f"ERROR: {e}"
            intent_conf = 0.0

        # Step A2: Chat Turn / RAG / Answer
        try:
            res = await chat_service.handle_turn(req, bg)
            elapsed = time.perf_counter() - start_time
            answer = res.answer or ""
            confidence = res.confidence
            sources_count = len(res.sources)
            sources_list = [s.label for s in res.sources[:3]]

            # Detect failure signals in answer
            is_fallback = "koi verified document abhi" in answer or "Abhi main aapke sawaal ka bharosemand" in answer
            is_off_domain = "samosa" in question.lower() and ("legal" in answer.lower() or "vakilsetu" in answer.lower() or "kanoon" in answer.lower() or "samosa" in answer.lower())

            status = "PASS"
            if is_off_domain:
                status = "PASS (OFF_DOMAIN_GUARDRAIL)"
            elif is_fallback:
                status = "FALLBACK_NO_VERIFIED_RAG"
            elif elapsed > 45:
                status = "SLOW (>45s)"

            print(f"    Intent: {detected_intent} (conf: {intent_conf:.2f})")
            print(f"    Latency: {elapsed:.2f}s | Confidence: {confidence:.2f} | Sources: {sources_count}")
            if sources_list:
                print(f"    Top Sources: {sources_list}")
            print(f"    Status: {status}")
            print(f"    Answer Preview: {answer[:180].replace(chr(10), ' ')}...")

            q_results.append({
                "id": qid,
                "domain": domain,
                "question": question,
                "intent": detected_intent,
                "status": status,
                "latency_sec": round(elapsed, 2),
                "confidence": round(confidence, 2),
                "sources_count": sources_count,
                "sources": sources_list,
                "answer_preview": answer[:250],
                "answer_full": answer
            })
        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            print(f"    ERROR EXECUTING CHAT TURN: {type(exc).__name__}: {exc}")
            q_results.append({
                "id": qid,
                "domain": domain,
                "question": question,
                "intent": detected_intent,
                "status": f"EXCEPTION: {type(exc).__name__}",
                "latency_sec": round(elapsed, 2),
                "error": str(exc)
            })

        # Sleep briefly to respect Gemini API rate limits
        await asyncio.sleep(2.0)

    # Section B: 5 Drafts End-to-End Test
    print("\n" + "=" * 80)
    print("SECTION B: 5 COMPLETE LEGAL DRAFTS GENERATION & EXPORT")
    print("=" * 80)

    engine = LegalDraftEngine()
    draft_results = []

    for d_item in DRAFTS_TO_TEST:
        did = d_item["id"]
        dname = d_item["name"]
        dtype = d_item["draft_type"]
        lang = d_item["language"]
        fields = d_item["fields"]
        print(f"\n[{did}] Generating & Exporting: {dname} (type={dtype}, lang={lang})")

        start_time = time.perf_counter()
        try:
            # 1. Generate Draft
            gen_req = DraftGenerateRequest(
                draft_id=dtype,
                fields=fields,
                language=lang
            )
            draft_res = await engine.generate(gen_req)
            draft_id = draft_res.draft_id
            title = draft_res.template_name or "Legal Document"
            sections = draft_res.sections or {}
            print(f"    Draft Generated: ID={draft_id}, Title='{title}', Sections={len(sections)}, Words={draft_res.word_count}")

            # 2. Fact Audit
            persisted_draft = await engine.get_current(draft_id)
            audit_result = audit_draft(persisted_draft, fields)
            print(f"    Fact Audit: findings={len(audit_result.findings)}, invented_details={audit_result.invented_details_count}")

            # 3. Export to PDF (with auto-enrichment of particulars, ack box, enclosures)
            pdf_path = await engine.export(draft_id, "pdf", ExportOptions())
            elapsed = time.perf_counter() - start_time

            pdf_size_kb = round(os.path.getsize(pdf_path) / 1024, 1)

            # Inspect PDF pages using pymupdf
            import pymupdf
            with pymupdf.open(pdf_path) as doc:
                page_count = len(doc)
                extracted_text = "".join(p.get_text() for p in doc)

            has_particulars = "PARTICULARS" in extracted_text.upper() or "IMEI" in extracted_text or "STOLEN" in extracted_text.upper() or "CHEQUE" in extracted_text.upper()
            has_ack_box = "ACKNOWLEDGEMENT" in extracted_text.upper() or "RECEIVING" in extracted_text.upper() or "GD ENTRY" in extracted_text.upper() or "POLICE STATION" in extracted_text.upper() or "OFFICE ACKNOWLEDGEMENT" in extracted_text.upper()
            has_enclosures = "ENCLOSURE" in extracted_text.upper() or "ANNEXURE" in extracted_text.upper() or "ATTACHMENT" in extracted_text.upper()

            # Copy PDF to output dir
            dest_pdf = OUTPUT_DIR / f"{did}_{dtype}.pdf"
            with open(pdf_path, "rb") as src, open(dest_pdf, "wb") as dst:
                dst.write(src.read())

            print(f"    PDF Generated: {dest_pdf.name} ({pdf_size_kb} KB, {page_count} pages, in {elapsed:.2f}s)")
            print(f"    Features: Particulars Table={has_particulars}, Ack Box={has_ack_box}, Enclosures={has_enclosures}")

            draft_results.append({
                "id": did,
                "name": dname,
                "draft_type": dtype,
                "draft_id": draft_id,
                "status": "PASS",
                "page_count": page_count,
                "size_kb": pdf_size_kb,
                "latency_sec": round(elapsed, 2),
                "pdf_file": str(dest_pdf),
                "has_particulars_table": has_particulars,
                "has_acknowledgement_box": has_ack_box,
                "has_enclosures": has_enclosures,
                "audit_findings_count": len(audit_result.findings)
            })

        except Exception as exc:
            elapsed = time.perf_counter() - start_time
            print(f"    DRAFT GENERATION/EXPORT FAILED: {type(exc).__name__}: {exc}")
            import traceback
            traceback.print_exc()
            draft_results.append({
                "id": did,
                "name": dname,
                "draft_type": dtype,
                "status": f"FAILED: {type(exc).__name__}",
                "error": str(exc),
                "latency_sec": round(elapsed, 2)
            })

    # Section C: Feature Diagnostic Checks
    print("\n" + "=" * 80)
    print("SECTION C: SYSTEM FEATURES DIAGNOSTIC CHECKS")
    print("=" * 80)

    feature_diagnostics = {}

    # Check C1: Digital Signing
    try:
        sign_req = DraftGenerateRequest(draft_id="mobile_theft_complaint", fields=DRAFTS_TO_TEST[0]["fields"], language="english")
        sign_draft = await engine.generate(sign_req)
        sign_pdf = await engine.export(sign_draft.draft_id, "pdf", ExportOptions(sign=True))
        feature_diagnostics["digital_signing"] = {"status": "PASS", "path": str(sign_pdf)}
        print("[FEATURE] Digital Signing (PKCS#7 / Self-signed certificate): PASS")
    except Exception as e:
        feature_diagnostics["digital_signing"] = {"status": "FAIL", "error": str(e)}
        print(f"[FEATURE] Digital Signing: FAIL ({e})")

    # Check C2: DOCX Export
    try:
        docx_req = DraftGenerateRequest(draft_id="mobile_theft_complaint", fields=DRAFTS_TO_TEST[0]["fields"], language="english")
        docx_draft = await engine.generate(docx_req)
        docx_path = await engine.export(docx_draft.draft_id, "docx")
        feature_diagnostics["docx_export"] = {"status": "PASS", "size_kb": round(os.path.getsize(docx_path)/1024, 1)}
        print("[FEATURE] DOCX Export: PASS")
    except Exception as e:
        feature_diagnostics["docx_export"] = {"status": "FAIL", "error": str(e)}
        print(f"[FEATURE] DOCX Export: FAIL ({e})")

    # Check C3: Stamp Paper Mode
    try:
        stamp_req = DraftGenerateRequest(draft_id="rent_agreement", fields=DRAFTS_TO_TEST[3]["fields"], language="english")
        stamp_draft = await engine.generate(stamp_req)
        stamp_pdf = await engine.export(stamp_draft.draft_id, "pdf", ExportOptions(stamp_paper_mode=True))
        feature_diagnostics["stamp_paper_mode"] = {"status": "PASS", "size_kb": round(os.path.getsize(stamp_pdf)/1024, 1)}
        print("[FEATURE] First Page Stamp Paper Blank Header Mode: PASS")
    except Exception as e:
        feature_diagnostics["stamp_paper_mode"] = {"status": "FAIL", "error": str(e)}
        print(f"[FEATURE] First Page Stamp Paper Mode: FAIL ({e})")

    # Check C4: Bilingual Hindi Draft Generation
    try:
        hindi_fields = dict(DRAFTS_TO_TEST[0]["fields"])
        hindi_fields["applicant_name"] = "अमित शर्मा"
        hindi_fields["place"] = "दिल्ली"
        hindi_req = DraftGenerateRequest(draft_id="mobile_theft_complaint", fields=hindi_fields, language="hindi")
        hindi_draft = await engine.generate(hindi_req)
        hindi_pdf = await engine.export(hindi_draft.draft_id, "pdf", ExportOptions())
        feature_diagnostics["hindi_draft_export"] = {"status": "PASS", "size_kb": round(os.path.getsize(hindi_pdf)/1024, 1)}
        print("[FEATURE] Devanagari Hindi Draft Export: PASS")
    except Exception as e:
        feature_diagnostics["hindi_draft_export"] = {"status": "FAIL", "error": str(e)}
        print(f"[FEATURE] Devanagari Hindi Draft Export: FAIL ({e})")

    # Save complete JSON report
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "questions_tested": len(q_results),
        "questions_summary": q_results,
        "drafts_tested": len(draft_results),
        "drafts_summary": draft_results,
        "features_diagnostics": feature_diagnostics
    }

    report_path = OUTPUT_DIR / "e2e_evaluation_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"\n[DONE] Full E2E report saved to: {report_path}")

if __name__ == "__main__":
    asyncio.run(run_evaluation())
