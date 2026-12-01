"""25-question live verification matrix for the KB retrieval/grounding/
citation/latency fix pass (2026-09-28). Runs the exact questions listed in
the ticket's section N, one per fresh session, and records every field the
ticket's verification section asks for.
"""

from __future__ import annotations

import json
import statistics
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx

BASE_URL = "http://127.0.0.1:8000"
OUT = Path("output") / f"qa25_kb_fix_{datetime.now(tz=UTC):%Y%m%d_%H%M%S}"

QUESTIONS = [
    "Article 19 mein citizens ko kaun-kaun si freedoms milti hain?",
    "Article 21 mein right to privacy shamil hai kya?",
    "Preventive detention aur normal arrest mein kya difference hai?",
    "Illegal detention ke khilaf habeas corpus petition kaun file kar sakta hai?",
    "Article 32 aur Article 226 ki writ jurisdiction mein kya antar hai?",
    "Hindu male bina will ke mar jaye to property ka distribution kaise hota hai?",
    "Will valid hone ke liye kitne witnesses chahiye?",
    "Registered will aur unregistered will mein kya difference hai?",
    "Legal heir certificate aur succession certificate mein kya difference hai?",
    "Property sale agreement aur sale deed mein kya difference hai?",
    "Ancestral aur self-acquired property mein kya difference hai?",
    "Joint property partition kaise hota hai?",
    "Adverse possession ki conditions kya hain?",
    "Security cheque misuse ho to kya defence/remedy hai?",
    "Valid contract ke essential elements kya hain?",
    "Minor ka contract valid hota hai?",
    "Breach of contract mein compensation kaise milti hai?",
    "Defective product ki consumer complaint kaise file karun?",
    "Online shopping refund deny ho to kya remedy hai?",
    "Electronic evidence court mein admissible kaise hota hai?",
    "Identity theft aur online impersonation par kaunsa law lagta hai?",
    "Employer salary na de to kya remedy hai?",
    "Commercial dispute kis court mein file hota hai?",
    "Tenant rent na de to eviction process kya hai?",
    "Landlord electricity connection kaat sakta hai?",
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    with httpx.Client(timeout=90.0) as client:
        for index, question in enumerate(QUESTIONS, 1):
            started = time.perf_counter()
            row: dict = {"id": index, "question": question}
            try:
                response = client.post(
                    f"{BASE_URL}/chat",
                    json={"question": question, "session_id": f"qa25kbfix-{uuid4().hex}", "explanation_mode": "simple"},
                )
                latency = round(time.perf_counter() - started, 2)
                data = response.json() if response.headers.get("content-type", "").startswith("application/json") else {}
                sources = data.get("sources") or []
                row.update(
                    http_status=response.status_code,
                    total_latency_s=latency,
                    answer=data.get("answer", ""),
                    confidence=data.get("confidence"),
                    confidence_label=data.get("confidence_label"),
                    general_knowledge_used=data.get("general_knowledge_used"),
                    no_verified_context=data.get("no_verified_context"),
                    sources=[
                        {
                            "act": s.get("act") or s.get("act_name"),
                            "section": s.get("section"),
                            "article": s.get("article"),
                            "document": s.get("document") or s.get("source_document"),
                        }
                        for s in sources
                    ],
                    retrieved_sections=data.get("retrieved_sections", []),
                    llm_latency_ms=data.get("latency_ms"),
                    detected_intent=data.get("detected_intent"),
                    conversation_intent=data.get("conversation_intent"),
                )
            except Exception as exc:  # noqa: BLE001 - QA must record and continue
                row.update(
                    http_status=None,
                    total_latency_s=round(time.perf_counter() - started, 2),
                    answer="",
                    error=f"{type(exc).__name__}: {exc}",
                )
            rows.append(row)
            print(
                f"Q{row['id']:02d} http={row.get('http_status')} lat={row['total_latency_s']}s "
                f"gk={row.get('general_knowledge_used')} no_ctx={row.get('no_verified_context')} "
                f"conf={row.get('confidence')} sources={row.get('sources')}",
                flush=True,
            )
            (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    latencies = [r["total_latency_s"] for r in rows]
    extractive_marker = "(verification status: "
    kb_grounded = sum(
        1 for r in rows
        if r.get("http_status") == 200 and not r.get("general_knowledge_used")
        and not r.get("no_verified_context") and extractive_marker not in (r.get("answer") or "")
    )
    partial_extractive = sum(1 for r in rows if extractive_marker in (r.get("answer") or ""))
    coverage_gap = sum(
        1 for r in rows
        if any(
            marker in (r.get("answer") or "")
            for marker in ("Coverage note:", "Case-law note:", "Privacy note:")
        )
    )
    timeout_or_rate_limit = sum(
        1 for r in rows
        if "answer-generation service did not complete" in (r.get("answer") or "")
        or (r.get("error") or "").lower().find("timeout") >= 0
    )
    summary = {
        "total": len(rows),
        "http_200": sum(1 for r in rows if r.get("http_status") == 200),
        "errors": sum(1 for r in rows if r.get("http_status") != 200),
        "kb_grounded_llm_composed": kb_grounded,
        "extractive_fallback_used": partial_extractive,
        "general_knowledge_used": sum(1 for r in rows if r.get("general_knowledge_used")),
        "no_verified_context": sum(1 for r in rows if r.get("no_verified_context")),
        "coverage_gap_disclosed": coverage_gap,
        "generation_incomplete_or_timeout": timeout_or_rate_limit,
        "average_latency_s": round(statistics.mean(latencies), 2),
        "median_latency_s": round(statistics.median(latencies), 2),
        "p95_latency_s": round(statistics.quantiles(latencies, n=20)[18], 2) if len(latencies) >= 20 else round(max(latencies), 2),
        "max_latency_s": max(latencies),
        "output": str(OUT.resolve()),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
