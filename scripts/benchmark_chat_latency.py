"""Measure real SSE chat latency, stage timings and answer quality diagnostics.

Run against a local development server. Creates anonymous benchmark sessions
and uses the configured LLM provider; does not clear or bypass shared caches.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import httpx

QUESTIONS = [
    "What is the difference between a bailable and non-bailable offence in India?",
    "What is an FIR and how can I obtain a copy?",
    "What can I do if the police refuse to register my FIR?",
    "What is anticipatory bail?",
    "What are the rights of an arrested person in India?",
    "What is the difference between theft and robbery under BNS?",
    "What is the legal process after a cheque bounces?",
    "How do I file a consumer complaint for a defective product?",
    "How can I file an RTI application?",
    "What are the basic remedies for domestic violence in India?",
    "What is the difference between a civil case and a criminal case?",
    "What should I do if my employer has not paid my salary?",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--limit", type=int, default=len(QUESTIONS))
    parser.add_argument("--questions-file", type=Path, help="JSON list of custom question strings")
    args = parser.parse_args()
    questions = QUESTIONS
    if args.questions_file:
        questions = json.loads(args.questions_file.read_text(encoding="utf-8-sig"))
        if not isinstance(questions, list) or not all(
            isinstance(question, str) and question.strip() for question in questions
        ):
            parser.error("--questions-file must contain a JSON list of nonempty strings")
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=args.base_url, timeout=180, trust_env=False) as client:
        for round_index in range(args.rounds):
            for question in questions[: args.limit]:
                started = time.perf_counter()
                first_token_ms = None
                result = None
                event = ""
                error = None
                status = None
                try:
                    with client.stream(
                        "POST",
                        "/chat/stream",
                        json={
                            "question": question,
                            "language": "English",
                        },
                    ) as response:
                        status = response.status_code
                        response.raise_for_status()
                        for line in response.iter_lines():
                            if line.startswith("event: "):
                                event = line[7:]
                            elif line.startswith("data: "):
                                data = json.loads(line[6:])
                                if event == "token" and data and first_token_ms is None:
                                    first_token_ms = (time.perf_counter() - started) * 1000
                                elif event == "done":
                                    result = data
                    if result is None:
                        error = "Stream ended without a done event"
                except (httpx.HTTPError, ValueError) as exc:
                    error = type(exc).__name__
                row = {
                    "round": round_index + 1,
                    "question": question,
                    "wall_ms": round((time.perf_counter() - started) * 1000, 2),
                    "first_token_ms": round(first_token_ms, 2)
                    if first_token_ms is not None
                    else None,
                    "http_status": status,
                    "error": error,
                    "response": result,
                }
                rows.append(row)
                args.output.write_text(
                    json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                timings = (result or {}).get("stage_timings_ms", {})
                print(
                    json.dumps(
                        {k: v for k, v in row.items() if k != "response"}
                        | {
                            "cache_hit": (result or {}).get("cache_hit"),
                            "timings": timings,
                        }
                    ),
                    flush=True,
                )
    valid = [r for r in rows if r["error"] is None]
    print(
        json.dumps(
            {
                "requests": len(rows),
                "errors": len(rows) - len(valid),
                "median_wall_ms": statistics.median(r["wall_ms"] for r in valid) if valid else None,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
