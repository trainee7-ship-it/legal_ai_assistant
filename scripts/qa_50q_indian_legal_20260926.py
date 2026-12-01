"""Live 50-question accuracy test for the Indian Legal AI Assistant /chat endpoint.

Runs the 50 test questions generated for this QA pass, one per fresh session,
records the full response payload, and writes incremental JSON so progress can
be inspected while the run is still in flight (each /chat call can take
15-100s under the local, non-Atlas vector-scan fallback).
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import httpx

BASE_URL = "http://127.0.0.1:8000"
OUT = Path("output") / f"qa50_indian_legal_{datetime.now():%Y%m%d_%H%M%S}"

QUESTIONS = [
    {"id": 1, "language": "English", "difficulty": "Easy", "domain": "Criminal Law", "question": "What is the punishment for theft under the Bharatiya Nyaya Sanhita, 2023?"},
    {"id": 2, "language": "English", "difficulty": "Easy", "domain": "Consumer Law", "question": "What is the time limit for filing a complaint before a Consumer Disputes Redressal Commission under the Consumer Protection Act, 2019?"},
    {"id": 3, "language": "Hindi", "difficulty": "Easy", "domain": "Family Law", "question": "क्या पत्नी अपने पति से भरण-पोषण (maintenance) का दावा कर सकती है?"},
    {"id": 4, "language": "English", "difficulty": "Medium", "domain": "Property Law", "question": "My father died intestate leaving ancestral property. How is it divided among Hindu siblings under the Hindu Succession Act?"},
    {"id": 5, "language": "English", "difficulty": "Easy", "domain": "Motor Vehicle Law", "question": "What documents are mandatory to carry while driving a car in India?"},
    {"id": 6, "language": "Hinglish", "difficulty": "Medium", "domain": "Cheque Bounce", "question": "Agar kisi ka cheque bounce ho jaye to Section 138 Negotiable Instruments Act ke under kya legal action liya ja sakta hai?"},
    {"id": 7, "language": "English", "difficulty": "Hard", "domain": "Cyber Law", "question": "What is the difference between Section 66C and Section 66D of the Information Technology Act, 2000?"},
    {"id": 8, "language": "English", "difficulty": "Medium", "domain": "Labour Law", "question": "Is an employee entitled to gratuity if they resign after 4 years and 8 months of continuous service?"},
    {"id": 9, "language": "English", "difficulty": "Easy", "domain": "Constitutional Law", "question": "Which Article of the Indian Constitution guarantees the Right to Equality?"},
    {"id": 10, "language": "Hindi", "difficulty": "Medium", "domain": "Rent/Tenancy", "question": "किरायेदार को मकान खाली करने के लिए कितने दिन पहले नोटिस देना अनिवार्य है?"},
    {"id": 11, "language": "English", "difficulty": "Hard", "domain": "Banking/Loan disputes", "question": "What is the process to challenge a wrongful loan default reported to CIBIL by a bank?"},
    {"id": 12, "language": "English", "difficulty": "Medium", "domain": "Women and Child Protection", "question": "Under the POCSO Act, what is the mandatory reporting duty of a teacher who suspects child abuse?"},
    {"id": 13, "language": "English", "difficulty": "Medium", "domain": "SC/ST-related laws", "question": "What is the punishment for using caste-based slurs against a person under the SC/ST (Prevention of Atrocities) Act?"},
    {"id": 14, "language": "English", "difficulty": "Hard", "domain": "Intellectual Property", "question": "If someone copies my registered trademark logo on a similar product, what legal remedies do I have?"},
    {"id": 15, "language": "English", "difficulty": "Medium", "domain": "Civil Law", "question": "What is the limitation period for filing a civil suit for recovery of money under the Limitation Act, 1963?"},
    {"id": 16, "language": "Hindi", "difficulty": "Easy", "domain": "Criminal Law", "question": "भारतीय नागरिक सुरक्षा संहिता (BNSS), 2023 के तहत एफआईआर (FIR) दर्ज कराने की प्रक्रिया क्या है?"},
    {"id": 17, "language": "English", "difficulty": "Medium", "domain": "Contract Law", "question": "What is the difference between a void contract and a voidable contract under the Indian Contract Act, 1872?"},
    {"id": 18, "language": "English", "difficulty": "Hard", "domain": "Land/Revenue matters", "question": "How can I get my ancestral agricultural land mutated in revenue records after my grandfather's death without a will?"},
    {"id": 19, "language": "Hindi", "difficulty": "Easy", "domain": "Company/Corporate Law", "question": "भारत में एक प्राइवेट लिमिटेड कंपनी को रजिस्टर कराने के लिए न्यूनतम कितने डायरेक्टर आवश्यक होते हैं?"},
    {"id": 20, "language": "Hinglish", "difficulty": "Easy", "domain": "Consumer Law", "question": "Agar online order me kharab product aaye to consumer forum me complaint kaise file kare?"},
    {"id": 21, "language": "English", "difficulty": "Hard", "domain": "Criminal Law", "question": "Under the Bharatiya Nagarik Suraksha Sanhita, 2023, what has changed regarding the maximum period of police custody compared to the old CrPC?"},
    {"id": 22, "language": "English", "difficulty": "Medium", "domain": "Family Law", "question": "What are the grounds for divorce available to a Hindu wife under Section 13(2) of the Hindu Marriage Act, 1955?"},
    {"id": 23, "language": "English", "difficulty": "Easy", "domain": "Cyber Law", "question": "What is the punishment for identity theft under Section 66C of the Information Technology Act?"},
    {"id": 24, "language": "Hindi", "difficulty": "Medium", "domain": "Property Law", "question": "बेनामी संपत्ति क्या होती है और इसके खिलाफ क्या कानूनी कार्रवाई की जा सकती है?"},
    {"id": 25, "language": "English", "difficulty": "Hard", "domain": "Constitutional Law", "question": "Can Article 21 of the Constitution be invoked in a purely private dispute between two individuals?"},
    {"id": 26, "language": "English", "difficulty": "Medium", "domain": "Motor Vehicle Law", "question": "What compensation can be claimed under the Motor Vehicles Act for injuries in a hit-and-run accident?"},
    {"id": 27, "language": "English", "difficulty": "Easy", "domain": "Cheque Bounce", "question": "What documents are required to file a cheque bounce case under Section 138 of the Negotiable Instruments Act?"},
    {"id": 28, "language": "English", "difficulty": "Hard", "domain": "Banking/Loan disputes", "question": "A bank has classified my loan account as an NPA without prior notice. What remedies are available to me under the SARFAESI Act?"},
    {"id": 29, "language": "Hindi", "difficulty": "Medium", "domain": "Consumer Law", "question": "उपभोक्ता संरक्षण अधिनियम, 2019 के तहत शिकायत दर्ज कराने की समय-सीमा (limitation period) क्या है?"},
    {"id": 30, "language": "English", "difficulty": "Medium", "domain": "Women and Child Protection", "question": "What is the procedure to obtain a protection order under the Protection of Women from Domestic Violence Act, 2005?"},
    {"id": 31, "language": "English", "difficulty": "Hard", "domain": "Intellectual Property", "question": "What is the difference between copyright protection and patent protection for a software product in India?"},
    {"id": 32, "language": "Hindi", "difficulty": "Easy", "domain": "Labour Law", "question": "किसी स्थायी कर्मचारी को नौकरी से निकालने से पहले नियोक्ता को कितने दिन का नोटिस देना अनिवार्य है?"},
    {"id": 33, "language": "Hinglish", "difficulty": "Medium", "domain": "Property Law", "question": "Agar property dispute mein registered sale deed ko challenge karna ho to konsi court ka jurisdiction hoga?"},
    {"id": 34, "language": "English", "difficulty": "Hard", "domain": "SC/ST-related laws", "question": "If a public servant willfully neglects their duties under the SC/ST (Prevention of Atrocities) Act, what specific offence and punishment applies to them?"},
    {"id": 35, "language": "English", "difficulty": "Medium", "domain": "Cyber Law", "question": "What steps should I take if I am a victim of online financial fraud through a UPI transaction?"},
    {"id": 36, "language": "English", "difficulty": "Easy", "domain": "Consumer Law", "question": "What is the definition of 'defect' under the Consumer Protection Act, 2019?"},
    {"id": 37, "language": "Hindi", "difficulty": "Hard", "domain": "Criminal Law", "question": "नए आपराधिक कानून भारतीय न्याय संहिता, 2023 के तहत मॉब लिंचिंग (mob lynching) के लिए क्या सजा निर्धारित है?"},
    {"id": 38, "language": "English", "difficulty": "Medium", "domain": "Land/Revenue matters", "question": "What is the procedure to correct an error in revenue records such as Khasra or Khatauni?"},
    {"id": 39, "language": "English", "difficulty": "Hard", "domain": "Family Law", "question": "If a couple married under the Special Marriage Act wants to challenge the validity of their marriage registration, which court has jurisdiction?"},
    {"id": 40, "language": "Hindi", "difficulty": "Easy", "domain": "Contract Law", "question": "भारतीय अनुबंध अधिनियम, 1872 के तहत एक वैध अनुबंध बनाने के लिए कौन-कौन से आवश्यक तत्व होने चाहिए?"},
    {"id": 41, "language": "English", "difficulty": "Medium", "domain": "Cyber Law", "question": "What is the procedure to report a case of cyberstalking to the police under Indian law?"},
    {"id": 42, "language": "Hinglish", "difficulty": "Hard", "domain": "Cyber Law", "question": "Agar mera social media account hack karke kisi ne fraud kiya hai, to IT Act ki konsi section lagti hai aur FIR kaise karayen?"},
    {"id": 43, "language": "Hinglish", "difficulty": "Medium", "domain": "Rent/Tenancy", "question": "Kya landlord bina court order ke tenant ko ghar se evict kar sakta hai?"},
    {"id": 44, "language": "English", "difficulty": "Hard", "domain": "Property Law", "question": "What are the exceptions to the doctrine of adverse possession under Indian property law?"},
    {"id": 45, "language": "English", "difficulty": "Easy", "domain": "Motor Vehicle Law", "question": "What is the penalty for driving without a valid driving license under the Motor Vehicles (Amendment) Act, 2019?"},
    {"id": 46, "language": "Hindi", "difficulty": "Medium", "domain": "Family Law", "question": "बच्चे की कस्टडी के मामले में अदालत किन बातों को ध्यान में रखती है?"},
    {"id": 47, "language": "English", "difficulty": "Hard", "domain": "Criminal Law", "question": "Under the Bharatiya Sakshya Adhiniyam, 2023, what has changed regarding the admissibility of electronic evidence compared to the Indian Evidence Act, 1872?"},
    {"id": 48, "language": "English", "difficulty": "Medium", "domain": "Consumer Law", "question": "What relief can be sought if a real estate builder delays possession of a flat beyond the promised date under RERA?"},
    {"id": 49, "language": "English", "difficulty": "Hard", "domain": "Constitutional Law", "question": "What is the distinction between Fundamental Rights and Directive Principles of State Policy under the Indian Constitution?"},
    {"id": 50, "language": "English", "difficulty": "Easy", "domain": "Family Law", "question": "What is the minimum legal age for marriage for men and women in India?"},
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with httpx.Client(timeout=150.0) as client:
        for item in QUESTIONS:
            started = time.perf_counter()
            row: dict = {**item}
            try:
                response = client.post(
                    f"{BASE_URL}/chat",
                    json={
                        "question": item["question"],
                        "session_id": f"qa50il-{uuid4().hex}",
                        "explanation_mode": "simple",
                    },
                )
                latency = round(time.perf_counter() - started, 2)
                data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
                row.update(
                    http_status=response.status_code,
                    latency_s=latency,
                    answer=data.get("answer", ""),
                    confidence=data.get("confidence"),
                    general_knowledge_used=data.get("general_knowledge_used"),
                    no_verified_context=data.get("no_verified_context"),
                    route=data.get("route"),
                    sources=data.get("sources", []),
                    retrieved_sections=data.get("retrieved_sections", []),
                    intent=data.get("intent"),
                    error=None if response.status_code == 200 else data,
                )
            except Exception as exc:  # noqa: BLE001 - QA must record and continue
                row.update(
                    http_status=None,
                    latency_s=round(time.perf_counter() - started, 2),
                    answer="",
                    error=f"{type(exc).__name__}: {exc}",
                )
            rows.append(row)
            print(
                f"Q{row['id']:02d} [{row['language']}/{row['difficulty']}/{row['domain']}] "
                f"http={row.get('http_status')} latency={row['latency_s']}s "
                f"gk_used={row.get('general_knowledge_used')} no_ctx={row.get('no_verified_context')}",
                flush=True,
            )
            (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "total": len(rows),
        "http_200": sum(1 for r in rows if r.get("http_status") == 200),
        "errors": sum(1 for r in rows if r.get("http_status") != 200),
        "general_knowledge_used": sum(1 for r in rows if r.get("general_knowledge_used")),
        "no_verified_context": sum(1 for r in rows if r.get("no_verified_context")),
        "average_latency_s": round(sum(r["latency_s"] for r in rows) / len(rows), 2),
        "max_latency_s": max(r["latency_s"] for r in rows),
        "output": str(OUT.resolve()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
