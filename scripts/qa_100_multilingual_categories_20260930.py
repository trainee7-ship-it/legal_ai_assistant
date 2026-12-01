"""Fresh UTF-8 live benchmark: 10 legal categories x 10 Indian languages."""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:8000"
OUT = Path("output") / f"qa100_multilingual_categories_{datetime.now(UTC):%Y%m%d_%H%M%S}"

CATEGORIES = [
    ("BNS", "Bharatiya Nyaya Sanhita", ["63", "64", "80", "303", "318"], ("NYAYA",)),
    ("BNSS", "Bharatiya Nagarik Suraksha Sanhita", ["35", "173", "187", "482", "530"], ("NAGARIK", "SURAKSHA")),
    ("BSA", "Bharatiya Sakshya Adhiniyam", ["2", "39", "61", "63", "104"], ("SAKSHYA",)),
    ("Constitution", "Constitution of India Article", ["14", "19", "21", "22", "32"], ("CONSTITUTION",)),
    ("Contract", "Indian Contract Act Section", ["10", "11", "56", "73", "74"], ("CONTRACT",)),
    ("Consumer", "Consumer Protection Act Section", ["2", "34", "35", "38", "69"], ("CONSUMER",)),
    ("RTI", "Right to Information Act Section", ["6", "7", "8", "19", "20"], ("RIGHT TO INFORMATION", "RTI")),
    ("NI Act", "Negotiable Instruments Act Section", ["138", "139", "141", "142", "143A"], ("NEGOTIABLE",)),
    ("Property", "Transfer of Property Act Section", ["41", "52", "54", "105", "107"], ("TRANSFER", "PROPERTY")),
    ("Cyber", "Information Technology Act Section", ["43", "66", "66C", "66D", "67"], ("INFORMATION TECHNOLOGY",)),
]

LANGUAGE_TEMPLATES = [
    ("English", "Explain {act} {section} in simple words."),
    ("Hindi", "{act} {section} को सरल हिंदी में समझाइए।"),
    ("Hinglish", "{act} {section} simple Hinglish mein samjhao."),
    ("Bengali", "{act} {section} সহজ বাংলায় ব্যাখ্যা করুন।"),
    ("Marathi", "{act} {section} सोप्या मराठीत समजावून सांगा."),
    ("Tamil", "{act} {section} எளிய தமிழில் விளக்கவும்."),
    ("Telugu", "{act} {section} ను సులభమైన తెలుగులో వివరించండి."),
    ("Gujarati", "{act} {section} સરળ ગુજરાતીમાં સમજાવો."),
    ("Kannada", "{act} {section} ಅನ್ನು ಸರಳ ಕನ್ನಡದಲ್ಲಿ ವಿವರಿಸಿ."),
    ("Urdu", "{act} {section} کو آسان اردو میں سمجھائیں۔"),
]


def provisions(data: dict) -> set[str]:
    found = {str(value).upper() for value in data.get("retrieved_sections") or [] if value is not None}
    for source in data.get("sources") or []:
        for key in ("section", "article", "provision_number"):
            if source.get(key) is not None:
                found.add(str(source[key]).upper())
    return found


def source_blob(data: dict) -> str:
    return " ".join(str(value) for source in data.get("sources") or [] for value in source.values() if value).upper()


async def run_one(client: httpx.AsyncClient, sem: asyncio.Semaphore, case: dict) -> dict:
    queued_at = time.perf_counter()
    async with sem:
        started = time.perf_counter()
        queue_wait_s = started - queued_at
        try:
            payload = {
                "question": case["question"],
                "session_id": f"qa100ml-{case['id']}-{time.time_ns()}",
                "explanation_mode": "simple",
            }
            rate_limit_wait_s = 0.0
            response = await client.post("/chat", json=payload, timeout=120)
            if response.status_code == 429:
                # A warm-cache run can legitimately finish the first 60
                # cases in seconds and hit the production 60/minute global
                # guard. Respect the server contract rather than scoring
                # throttling as a legal-answer failure. Keep this wait out
                # of service latency so the report still measures the API.
                retry_after = max(1, int(response.headers.get("Retry-After", "60")))
                rate_limit_wait_s = float(retry_after)
                await asyncio.sleep(retry_after)
                started = time.perf_counter()
                response = await client.post("/chat", json=payload, timeout=120)
            data = response.json()
            got = provisions(data)
            blob = source_blob(data)
            failures = []
            if response.status_code != 200:
                failures.append(f"HTTP {response.status_code}")
            if data.get("no_verified_context"):
                failures.append("no_verified_context")
            if data.get("general_knowledge_used"):
                failures.append("general_knowledge_used")
            if case["section"].upper() not in got:
                failures.append(f"missing provision {case['section']}")
            if not any(token in blob for token in case["tokens"]):
                failures.append("wrong/missing source")
            row = {
                **case,
                "status": "PASS" if not failures else "FAIL",
                "failures": failures,
                "http_status": response.status_code,
                "service_latency_s": round(time.perf_counter() - started, 2),
                "queue_wait_s": round(queue_wait_s, 2),
                "rate_limit_wait_s": round(rate_limit_wait_s, 2),
                "detected_language": data.get("detected_language"),
                "provisions": sorted(got),
                "sources": data.get("sources") or [],
                "answer": data.get("answer") or "",
            }
        except Exception as exc:  # noqa: BLE001
            row = {
                **case,
                "status": "FAIL",
                "failures": [f"{type(exc).__name__}: {exc}"],
                "service_latency_s": round(time.perf_counter() - started, 2),
                "queue_wait_s": round(queue_wait_s, 2),
                "rate_limit_wait_s": round(rate_limit_wait_s, 2),
            }
        print(
            case["id"], case["category"], case["language"], row["status"],
            "service", row["service_latency_s"], "queue", row["queue_wait_s"], flush=True,
        )
        return row


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []
    number = 1
    for category, act, sections, tokens in CATEGORIES:
        for language_index, (language, template) in enumerate(LANGUAGE_TEMPLATES):
            section = sections[language_index % len(sections)]
            cases.append({
                "id": f"M{number:03d}",
                "category": category,
                "language": language,
                "question": template.format(act=act, section=section),
                "section": section,
                "tokens": tokens,
            })
            number += 1
    sem = asyncio.Semaphore(5)
    async with httpx.AsyncClient(base_url=BASE_URL) as client:
        rows = await asyncio.gather(*(run_one(client, sem, case) for case in cases))
    passed = sum(row["status"] == "PASS" for row in rows)
    latencies = [row["service_latency_s"] for row in rows]
    queue_waits = [row["queue_wait_s"] for row in rows]
    rate_limit_waits = [row["rate_limit_wait_s"] for row in rows]
    by_category = {
        category: {
            "passed": sum(row["status"] == "PASS" for row in rows if row["category"] == category),
            "total": sum(row["category"] == category for row in rows),
        }
        for category, *_ in CATEGORIES
    }
    by_language = {
        language: {
            "passed": sum(row["status"] == "PASS" for row in rows if row["language"] == language),
            "total": sum(row["language"] == language for row in rows),
        }
        for language, _ in LANGUAGE_TEMPLATES
    }
    summary = {
        "total": len(rows), "passed": passed, "failed": len(rows) - passed,
        "accuracy_pct": round(100 * passed / len(rows), 1),
        "average_service_latency_s": round(statistics.mean(latencies), 2),
        "median_service_latency_s": round(statistics.median(latencies), 2),
        "max_service_latency_s": max(latencies),
        "average_queue_wait_s": round(statistics.mean(queue_waits), 2),
        "max_queue_wait_s": max(queue_waits),
        "rate_limited_cases": sum(wait > 0 for wait in rate_limit_waits),
        "max_rate_limit_wait_s": max(rate_limit_waits),
        "categories": by_category, "languages": by_language,
    }
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "output": str(OUT.resolve())}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
