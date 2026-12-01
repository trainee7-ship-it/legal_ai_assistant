"""Live 50-question grounded-answer regression for the legal chat endpoint."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import httpx

BASE_URL = "http://127.0.0.1:8000"
OUT = Path("output") / f"qa50_legal_{datetime.now():%Y%m%d_%H%M%S}"

# (question, expected provision, source identity token)
CASES = [
    ("Explain Section 20 of BNS", "20", "NYAYA"),
    ("secton 21 of bns simple words me batao", "21", "NYAYA"),
    ("BNS section 22 kya kehta hai?", "22", "NYAYA"),
    ("secton 23 of bns", "23", "NYAYA"),
    ("Explain BNS Section 24", "24", "NYAYA"),
    ("Bharatiya Nyaya Sanhita section 25 explain karo", "25", "NYAYA"),
    ("What does Section 26 of the BNS provide?", "26", "NYAYA"),
    ("BNS sec 27 ka meaning kya hai?", "27", "NYAYA"),
    ("Explain section 28 of Bharatiya Nyaya Sanhita", "28", "NYAYA"),
    ("BNS section 29 in simple language", "29", "NYAYA"),
    ("Section 30 of BNS kya hai?", "30", "NYAYA"),
    ("Explain BNS section 31", "31", "NYAYA"),
    ("Bharatiya Nyaya Sanhita Section 32", "32", "NYAYA"),
    ("BNS section 34 private defence explain", "34", "NYAYA"),
    ("BNS Section 35 ka provision batao", "35", "NYAYA"),
    ("Explain Section 36 BNS", "36", "NYAYA"),
    ("BNS sec 37 kab lagu hota hai?", "37", "NYAYA"),
    ("Section 38 of BNS explain in Hindi", "38", "NYAYA"),
    ("Explain Section 39 of Bharatiya Nyaya Sanhita", "39", "NYAYA"),
    ("BNS section 40 kya kehta hai", "40", "NYAYA"),
    ("BNSS Section 35 arrest ka rule kya hai?", "35", "NAGARIK"),
    ("Explain section 36 of BNSS", "36", "NAGARIK"),
    ("BNSS sec 38 right to advocate explain", "38", "NAGARIK"),
    ("Bharatiya Nagarik Suraksha Sanhita section 43", "43", "NAGARIK"),
    ("BNSS Section 47 grounds of arrest", "47", "NAGARIK"),
    ("Explain BNSS section 48", "48", "NAGARIK"),
    ("BNSS section 53 medical examination", "53", "NAGARIK"),
    ("Section 58 BNSS 24 hours rule explain", "58", "NAGARIK"),
    ("BNSS secton 173 FIR registration kya hai", "173", "NAGARIK"),
    ("Explain Section 176 of BNSS", "176", "NAGARIK"),
    ("BNSS section 187 remand provision", "187", "NAGARIK"),
    ("Section 193 BNSS police report explain", "193", "NAGARIK"),
    ("BSA Section 2 definitions explain", "2", "SAKSHYA"),
    ("Explain section 22 of Bharatiya Sakshya Adhiniyam", "22", "SAKSHYA"),
    ("BSA section 39 expert opinion kya hai", "39", "SAKSHYA"),
    ("Bharatiya Sakshya Adhiniyam Section 61 electronic record", "61", "SAKSHYA"),
    ("Explain BSA section 63 electronic evidence", "63", "SAKSHYA"),
    ("BSA section 104 burden of proof", "104", "SAKSHYA"),
    ("Negotiable Instruments Act Section 138 cheque bounce punishment", "138", "NEGOTIABLE"),
    ("NI Act section 139 presumption explain", "139", "NEGOTIABLE"),
    ("Explain section 141 of Negotiable Instruments Act", "141", "NEGOTIABLE"),
    ("RTI Act Section 6 application procedure", "6", "INFORMATION"),
    ("Explain Section 7 of Right to Information Act", "7", "INFORMATION"),
    ("RTI section 8 exemptions kya hain", "8", "INFORMATION"),
    ("RTI Act section 19 appeal procedure", "19", "INFORMATION"),
    ("Constitution Article 14 explain", "14", "CONSTITUTION"),
    ("Article 19 of Constitution of India kya rights deta hai", "19", "CONSTITUTION"),
    ("Explain Article 21 Constitution of India", "21", "CONSTITUTION"),
    ("Constitution Article 22 arrest rights", "22", "CONSTITUTION"),
    ("Article 32 constitutional remedies explain", "32", "CONSTITUTION"),
]


def source_text(data: dict) -> str:
    return " ".join(
        str(value)
        for source in data.get("sources", [])
        for value in source.values()
        if value is not None
    ).upper()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with httpx.Client(timeout=90.0) as client:
        for index, (question, provision, source_token) in enumerate(CASES, 1):
            started = time.perf_counter()
            try:
                response = client.post(
                    f"{BASE_URL}/chat",
                    json={"question": question, "session_id": f"qa50-{uuid4().hex}", "explanation_mode": "simple"},
                )
                data = response.json()
                sources = source_text(data)
                provisions = {
                    str(item.get(key) or "")
                    for item in data.get("sources", [])
                    for key in ("section", "article")
                } | {str(item) for item in data.get("retrieved_sections", [])}
                failures = []
                if response.status_code != 200:
                    failures.append(f"HTTP {response.status_code}")
                if data.get("no_verified_context"):
                    failures.append("no_verified_context")
                if data.get("general_knowledge_used"):
                    failures.append("general_knowledge_used")
                if provision not in provisions:
                    failures.append(f"missing provision {provision}")
                if source_token not in sources:
                    failures.append(f"wrong/missing source {source_token}")
                row = {
                    "id": f"Q{index:02d}", "question": question,
                    "status": "PASS" if not failures else "FAIL",
                    "failures": failures, "latency_s": round(time.perf_counter() - started, 2),
                    "http_status": response.status_code, "confidence": data.get("confidence"),
                    "general_knowledge_used": data.get("general_knowledge_used"),
                    "no_verified_context": data.get("no_verified_context"),
                    "provisions": sorted(provisions), "source_text": sources[:500],
                    "answer": data.get("answer", ""),
                }
            except Exception as exc:  # noqa: BLE001 - QA must record and continue
                row = {
                    "id": f"Q{index:02d}", "question": question, "status": "FAIL",
                    "failures": [f"{type(exc).__name__}: {exc}"],
                    "latency_s": round(time.perf_counter() - started, 2),
                }
            rows.append(row)
            print(f"{row['id']} {row['status']} {row['latency_s']}s {'; '.join(row['failures'])}", flush=True)
            (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    passed = sum(row["status"] == "PASS" for row in rows)
    summary = {
        "total": len(rows), "passed": passed, "failed": len(rows) - passed,
        "average_latency_s": round(sum(row["latency_s"] for row in rows) / len(rows), 2),
        "max_latency_s": max(row["latency_s"] for row in rows),
        "output": str(OUT.resolve()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
