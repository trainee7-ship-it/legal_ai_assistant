"""One-shot live QA: 50 new questions across ten Indian-law categories.

Scores deterministic grounding accuracy: HTTP 200, no refusal/GK fallback,
the expected provision is exposed, and at least one cited source belongs to
the expected Act.  Each request uses a fresh session.
"""
from __future__ import annotations

import asyncio
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:8000"
OUT = Path("output") / f"qa50_new_category_{datetime.now():%Y%m%d_%H%M%S}"

# category, question, expected provision, any acceptable source-identity token
CASES = [
    # BNS
    ("BNS", "BNS Section 63 mein rape ki statutory definition kya hai?", "63", ("NYAYA",)),
    ("BNS", "Bharatiya Nyaya Sanhita Section 64 kis punishment se sambandhit hai?", "64", ("NYAYA",)),
    ("BNS", "Dowry death ke ingredients BNS Section 80 ke mutabik samjhaiye.", "80", ("NYAYA",)),
    ("BNS", "BNS Section 303 ki theft definition simple Hinglish mein batao.", "303", ("NYAYA",)),
    ("BNS", "Cheating aur dishonest inducement BNS ki Section 318 mein kaise defined hain?", "318", ("NYAYA",)),
    # BNSS
    ("BNSS", "BNSS Section 35 ke tahat warrant ke bina arrest ki conditions kya hain?", "35", ("NAGARIK", "SURAKSHA")),
    ("BNSS", "Zero FIR aur cognizable information ke liye BNSS Section 173 kya procedure deta hai?", "173", ("NAGARIK", "SURAKSHA")),
    ("BNSS", "BNSS Section 187 mein statutory/default bail timeline ka rule kya hai?", "187", ("NAGARIK", "SURAKSHA")),
    ("BNSS", "Anticipatory bail par BNSS Section 482 ka scope kya hai?", "482", ("NAGARIK", "SURAKSHA")),
    ("BNSS", "BNSS Section 530 electronic mode mein proceedings ke baare mein kya kehta hai?", "530", ("NAGARIK", "SURAKSHA")),
    # BSA
    ("BSA", "BSA Section 2 mein document aur evidence ki definitions kahan di gayi hain?", "2", ("SAKSHYA",)),
    ("BSA", "Expert opinion ki relevancy Bharatiya Sakshya Adhiniyam Section 39 mein kaise treated hai?", "39", ("SAKSHYA",)),
    ("BSA", "BSA Section 61 electronic record ko sirf digital hone ki wajah se reject karne deta hai kya?", "61", ("SAKSHYA",)),
    ("BSA", "Electronic record admissibility certificate ke liye BSA Section 63 kya mangta hai?", "63", ("SAKSHYA",)),
    ("BSA", "BSA Section 104 ke under burden of proof ka general principle kya hai?", "104", ("SAKSHYA",)),
    # Constitution
    ("Constitution", "Constitution Article 14 ke two equality guarantees kaun se hain?", "14", ("CONSTITUTION",)),
    ("Constitution", "Article 19(1) citizens ko kaun si principal freedoms deta hai?", "19", ("CONSTITUTION",)),
    ("Constitution", "Life and personal liberty ko Article 21 kis language mein protect karta hai?", "21", ("CONSTITUTION",)),
    ("Constitution", "Arrest aur detention safeguards Constitution Article 22 mein kya hain?", "22", ("CONSTITUTION",)),
    ("Constitution", "Supreme Court jaane ka constitutional remedy Article 32 mein kaise protected hai?", "32", ("CONSTITUTION",)),
    # Contract
    ("Contract", "Indian Contract Act Section 10 ke under agreement kab contract banta hai?", "10", ("CONTRACT",)),
    ("Contract", "Contract Act Section 11 ke mutabik kaun contract karne ke competent hain?", "11", ("CONTRACT",)),
    ("Contract", "Impossibility aur frustration ka rule Contract Act Section 56 mein kya hai?", "56", ("CONTRACT",)),
    ("Contract", "Breach se naturally arising loss par Contract Act Section 73 kya compensation deta hai?", "73", ("CONTRACT",)),
    ("Contract", "Penalty clause ke case mein Contract Act Section 74 ka reasonable compensation rule samjhao.", "74", ("CONTRACT",)),
    # Consumer
    ("Consumer", "Consumer Protection Act Section 35 ke under complaint kaun file kar sakta hai?", "35", ("CONSUMER",)),
    ("Consumer", "District Commission complaint decide karte waqt Section 38 mein kya procedure follow karti hai?", "38", ("CONSUMER",)),
    ("Consumer", "Consumer complaint ki limitation Consumer Protection Act Section 69 mein kitni hai?", "69", ("CONSUMER",)),
    ("Consumer", "District Commission ki pecuniary jurisdiction ka provision Consumer Act Section 34 mein kya kehta hai?", "34", ("CONSUMER",)),
    ("Consumer", "Consumer Protection Act Section 2 mein deficiency ka meaning kya hai?", "2", ("CONSUMER",)),
    # RTI
    ("RTI", "RTI Act Section 6 ke mutabik information request kaise submit hoti hai?", "6", ("RIGHT TO INFORMATION", "RTI")),
    ("RTI", "RTI Section 7 mein PIO response time ka statutory rule kya hai?", "7", ("RIGHT TO INFORMATION", "RTI")),
    ("RTI", "RTI Act Section 8 ki disclosure exemptions ka basic scope kya hai?", "8", ("RIGHT TO INFORMATION", "RTI")),
    ("RTI", "First aur second appeal RTI Section 19 ke under kaise hoti hai?", "19", ("RIGHT TO INFORMATION", "RTI")),
    ("RTI", "PIO par penalty lagane ka power RTI Act Section 20 mein kya hai?", "20", ("RIGHT TO INFORMATION", "RTI")),
    # Negotiable Instruments
    ("NI_Act", "NI Act Section 138 cheque dishonour offence ke essential conditions kya hain?", "138", ("NEGOTIABLE",)),
    ("NI_Act", "NI Act Section 139 holder ke favour mein kaunsi presumption banata hai?", "139", ("NEGOTIABLE",)),
    ("NI_Act", "Company ke cheque bounce mein NI Act Section 141 liability kaise fix karta hai?", "141", ("NEGOTIABLE",)),
    ("NI_Act", "Section 138 complaint ki cognizance aur limitation NI Act Section 142 mein kya hai?", "142", ("NEGOTIABLE",)),
    ("NI_Act", "NI Act Section 143A ke under interim compensation kab order ho sakti hai?", "143A", ("NEGOTIABLE",)),
    # Transfer of Property
    ("Property", "Transfer of Property Act Section 41 ostensible owner transfer ko kab protect karta hai?", "41", ("TRANSFER", "PROPERTY")),
    ("Property", "TPA Section 52 ka lis pendens rule pending suit mein transfer par kya effect dalta hai?", "52", ("TRANSFER", "PROPERTY")),
    ("Property", "TPA Section 54 ke mutabik contract for sale ownership interest create karta hai kya?", "54", ("TRANSFER", "PROPERTY")),
    ("Property", "Transfer of Property Act Section 105 lease ko kaise define karta hai?", "105", ("TRANSFER", "PROPERTY")),
    ("Property", "TPA Section 107 ke under lease banane ke formal requirements kya hain?", "107", ("TRANSFER", "PROPERTY")),
    # Information Technology
    ("Cyber", "IT Act Section 43 unauthorized access aur data damage par kya civil consequence deta hai?", "43", ("INFORMATION TECHNOLOGY",)),
    ("Cyber", "IT Act Section 66 computer-related offence kab banta hai?", "66", ("INFORMATION TECHNOLOGY",)),
    ("Cyber", "Identity theft ke liye Information Technology Act Section 66C kya punishment deta hai?", "66C", ("INFORMATION TECHNOLOGY",)),
    ("Cyber", "Online personation fraud IT Act Section 66D mein kaise punish hota hai?", "66D", ("INFORMATION TECHNOLOGY",)),
    ("Cyber", "Electronic form mein obscene material publish karne par IT Act Section 67 kya kehta hai?", "67", ("INFORMATION TECHNOLOGY",)),
]


def source_blob(data: dict) -> str:
    return " ".join(str(v) for s in data.get("sources") or [] for v in s.values() if v is not None).upper()


def provisions(data: dict) -> set[str]:
    found = {str(v).upper() for v in data.get("retrieved_sections") or [] if v is not None}
    for source in data.get("sources") or []:
        for key in ("section", "article", "provision_number"):
            value = source.get(key)
            if value is not None:
                found.add(str(value).upper())
    return found


async def run_one(client: httpx.AsyncClient, index: int, case: tuple) -> dict:
    category, question, expected, tokens = case
    started = time.perf_counter()
    try:
        response = await client.post(
            "/chat",
            json={"question": question, "session_id": f"qa50new-{index}-{time.time_ns()}", "explanation_mode": "simple"},
            timeout=90,
        )
        data = response.json()
        got_provisions = provisions(data)
        blob = source_blob(data)
        failures: list[str] = []
        if response.status_code != 200:
            failures.append(f"HTTP {response.status_code}")
        if data.get("no_verified_context"):
            failures.append("no_verified_context")
        if data.get("general_knowledge_used"):
            failures.append("general_knowledge_used")
        if expected.upper() not in got_provisions:
            failures.append(f"missing provision {expected}")
        if not any(token in blob for token in tokens):
            failures.append(f"wrong/missing source ({'/'.join(tokens)})")
        return {
            "id": f"N{index:02d}", "category": category, "question": question,
            "expected_provision": expected, "status": "PASS" if not failures else "FAIL",
            "failures": failures, "http_status": response.status_code,
            "latency_s": round(time.perf_counter() - started, 2),
            "confidence": data.get("confidence"), "provisions": sorted(got_provisions),
            "no_verified_context": data.get("no_verified_context"),
            "general_knowledge_used": data.get("general_knowledge_used"),
            "sources": data.get("sources") or [], "answer": data.get("answer") or "",
        }
    except Exception as exc:  # noqa: BLE001 - QA records and continues
        return {
            "id": f"N{index:02d}", "category": category, "question": question,
            "expected_provision": expected, "status": "FAIL",
            "failures": [f"{type(exc).__name__}: {exc}"],
            "latency_s": round(time.perf_counter() - started, 2),
        }


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(5)
    async with httpx.AsyncClient(base_url=BASE_URL) as client:
        async def bounded(index: int, case: tuple) -> dict:
            async with semaphore:
                row = await run_one(client, index, case)
                print(f"{row['id']} {row['category']} {row['status']} {row['latency_s']}s {'; '.join(row['failures'])}", flush=True)
                return row
        rows = await asyncio.gather(*(bounded(i, case) for i, case in enumerate(CASES, 1)))

    categories = {}
    for category in dict.fromkeys(row[0] for row in CASES):
        subset = [row for row in rows if row["category"] == category]
        passed = sum(row["status"] == "PASS" for row in subset)
        categories[category] = {"passed": passed, "total": len(subset), "accuracy_pct": round(100 * passed / len(subset), 1)}
    passed = sum(row["status"] == "PASS" for row in rows)
    latencies = [row["latency_s"] for row in rows]
    summary = {
        "total": len(rows), "passed": passed, "failed": len(rows) - passed,
        "grounded_retrieval_accuracy_pct": round(100 * passed / len(rows), 1),
        "average_latency_s": round(statistics.mean(latencies), 2),
        "median_latency_s": round(statistics.median(latencies), 2),
        "max_latency_s": max(latencies), "categories": categories,
    }
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "output": str(OUT.resolve())}, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
