"""Retry the 5 questions that hit non-deterministic LLM refusal on the first
pass of the 2026-09-28 KB-fix live matrix, to confirm the underlying
retrieval fix (top_score 0.68-1.0 on the first pass) is real and the GK
fallback was generation-layer flakiness, not a routing regression."""

from __future__ import annotations

import json
import time
from uuid import uuid4

import httpx

QUESTIONS = [
    "Illegal detention ke khilaf habeas corpus petition kaun file kar sakta hai?",
    "Article 32 aur Article 226 ki writ jurisdiction mein kya antar hai?",
    "Hindu male bina will ke mar jaye to property ka distribution kaise hota hai?",
    "Security cheque misuse ho to kya defence/remedy hai?",
    "Electronic evidence court mein admissible kaise hota hai?",
]

with httpx.Client(timeout=90.0) as client:
    for question in QUESTIONS:
        started = time.perf_counter()
        response = client.post(
            "http://127.0.0.1:8000/chat",
            json={"question": question, "session_id": f"qa-retry-{uuid4().hex}", "explanation_mode": "simple"},
        )
        data = response.json()
        sources = data.get("sources") or []
        print(json.dumps({
            "question": question,
            "latency_s": round(time.perf_counter() - started, 2),
            "gk_used": data.get("general_knowledge_used"),
            "confidence": data.get("confidence"),
            "sources": [f"{s.get('act')}/{s.get('section') or s.get('article')}" for s in sources],
            "answer_preview": (data.get("answer") or "")[:200],
        }, ensure_ascii=False))
