"""Live QA: five representative questions across ten legal categories."""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import httpx

BASE_URL = "http://127.0.0.1:8000"
OUT = Path("output") / f"qa50_category_{datetime.now():%Y%m%d_%H%M%S}"

CASES: dict[str, list[str]] = {
    "BNS": [
        "BNS mein culpable homicide aur murder mein kya antar hai?",
        "Attempt to murder ki saza BNS mein kya hai?",
        "Criminal intimidation ke essential ingredients kya hain?",
        "BNS mein grievous hurt kise maana gaya hai?",
        "Snatching aur theft mein kya legal difference hai?",
    ],
    "BNSS": [
        "Arrest hone par accused ke legal rights kya hain?",
        "Police arrested person ko kitne samay mein Magistrate ke saamne pesh karegi?",
        "Police bina warrant arrest kab kar sakti hai?",
        "Default bail kab milti hai?",
        "Anticipatory bail ke liye kis court mein application di ja sakti hai?",
    ],
    "Constitution": [
        "Article 14 equality before law ka kya meaning hai?",
        "Article 19 mein citizens ko kaun-kaun si freedoms milti hain?",
        "Article 21 mein right to privacy shamil hai kya?",
        "Preventive detention aur normal arrest mein kya difference hai?",
        "Article 32 aur Article 226 ki writ jurisdiction mein kya antar hai?",
    ],
    "Civil_Commercial": [
        "Civil court ki jurisdiction CPC ki kis provision se decide hoti hai?",
        "Government ke khilaf civil suit se pehle notice dena zaroori hai kya?",
        "Temporary injunction ke liye kya conditions hoti hain?",
        "First appeal aur second appeal mein kya difference hai?",
        "Commercial dispute kis court mein file hota hai?",
    ],
    "Property": [
        "Property sale agreement aur sale deed mein kya difference hai?",
        "Kya agreement to sell se property ownership transfer ho jati hai?",
        "Immovable property ki sale deed register karana zaroori hai kya?",
        "Lease aur licence mein kya difference hai?",
        "Tenant rent na de to landlord legal eviction kaise kar sakta hai?",
    ],
    "Contract": [
        "Valid contract ke essential elements kya hain?",
        "Agreement aur contract mein kya difference hai?",
        "Kya oral agreement legally enforceable hota hai?",
        "Minor ke saath kiya gaya contract valid hota hai kya?",
        "Breach of contract par compensation kaise calculate hoti hai?",
    ],
    "Family_Succession": [
        "Hindu male bina will ke mar jaye to property ka distribution kaise hota hai?",
        "Hindu female bina will ke mar jaye to property ka distribution kaise hota hai?",
        "Hindu Succession Act mein daughter ke coparcenary rights kya hain?",
        "Class I aur Class II heirs mein kya difference hai?",
        "Will valid hone ke liye kitne witnesses chahiye?",
    ],
    "Consumer_Employment": [
        "Defective product ke liye consumer complaint kaise file karun?",
        "Online shopping platform refund deny kare to kya remedy hai?",
        "Defect aur deficiency in service mein kya difference hai?",
        "Employer salary na de to employee kya legal action le sakta hai?",
        "Workplace sexual harassment complaint ke liye POSH Act mein kya process hai?",
    ],
    "Cyber_Privacy": [
        "Online identity theft aur impersonation par kaunsa cyber law lagta hai?",
        "Unauthorized computer access par IT Act mein kya remedy hai?",
        "Personal data leak ho jaye to victim kya action le sakta hai?",
        "Social media account hack ho jaye to complaint kaise karein?",
        "Kya right to privacy absolute fundamental right hai?",
    ],
    "Evidence": [
        "Electronic evidence court mein admissible hone ke liye BSA ke kya requirements hain?",
        "WhatsApp chats ko court mein prove kaise kiya ja sakta hai?",
        "Email aur screenshots electronic evidence ke roop mein valid hain kya?",
        "BSA Section 63 electronic record ke baare mein kya kehta hai?",
        "Burden of proof ka general rule kya hai?",
    ],
}


async def run_one(client: httpx.AsyncClient, category: str, number: int, question: str) -> dict:
    started = time.perf_counter()
    try:
        response = await client.post(
            "/chat",
            json={"question": question, "session_id": f"qa50cat-{category}-{number}-{time.time_ns()}"},
            timeout=55,
        )
        data = response.json()
        answer = str(data.get("answer") or "")
        lowered = answer.lower()
        state_prompt = "which state" in lowered or "kis state" in lowered or "matter kis state" in lowered
        extractive = "verification status:" in lowered
        timeout_message = "took longer than expected" in lowered or "could not be completed" in lowered
        return {
            "category": category,
            "number": number,
            "question": question,
            "http_status": response.status_code,
            "latency_s": round(time.perf_counter() - started, 2),
            "general_knowledge_used": bool(data.get("general_knowledge_used")),
            "no_verified_context": bool(data.get("no_verified_context")),
            "source_count": len(data.get("sources") or []),
            "confidence": data.get("confidence"),
            "state_clarification": state_prompt,
            "extractive_fallback": extractive,
            "timeout_message": timeout_message,
            "answer": answer,
            "sources": data.get("sources") or [],
        }
    except Exception as exc:  # noqa: BLE001 - QA records every failure and continues
        return {
            "category": category,
            "number": number,
            "question": question,
            "latency_s": round(time.perf_counter() - started, 2),
            "error": f"{type(exc).__name__}: {exc}",
        }


async def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(5)

    async with httpx.AsyncClient(base_url=BASE_URL) as client:
        async def bounded(category: str, number: int, question: str) -> dict:
            async with semaphore:
                result = await run_one(client, category, number, question)
                print(
                    f"{category} Q{number}: {result['latency_s']}s "
                    f"GK={result.get('general_knowledge_used')} sources={result.get('source_count')} "
                    f"state={result.get('state_clarification')} error={result.get('error')}",
                    flush=True,
                )
                return result

        results = await asyncio.gather(*(
            bounded(category, number, question)
            for category, questions in CASES.items()
            for number, question in enumerate(questions, 1)
        ))

    latencies = [row["latency_s"] for row in results]
    summary = {
        "total": len(results),
        "http_or_transport_errors": sum(bool(row.get("error")) or row.get("http_status") != 200 for row in results),
        "general_knowledge": sum(bool(row.get("general_knowledge_used")) for row in results),
        "no_verified_context": sum(bool(row.get("no_verified_context")) for row in results),
        "state_clarifications": sum(bool(row.get("state_clarification")) for row in results),
        "extractive_fallbacks": sum(bool(row.get("extractive_fallback")) for row in results),
        "timeout_messages": sum(bool(row.get("timeout_message")) for row in results),
        "average_latency_s": round(statistics.mean(latencies), 2),
        "median_latency_s": round(statistics.median(latencies), 2),
        "p95_latency_s": sorted(latencies)[min(len(latencies) - 1, int(len(latencies) * 0.95))],
        "max_latency_s": max(latencies),
    }
    (OUT / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({**summary, "output": str(OUT.resolve())}, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
