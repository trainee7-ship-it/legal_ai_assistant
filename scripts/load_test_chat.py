"""Small, configurable load probe for `POST /chat` (and optionally `/health`).

    python scripts/load_test_chat.py --base-url http://127.0.0.1:8010 \
        --requests 60 --concurrency 10 --question "What is Section 303 of BNS?"

What it measures (and what it does not):
  * status-code distribution, error rate, latency p50/p95/p99/max;
  * that the per-IP rate limiter answers 429 (not 5xx) when exceeded;
  * session isolation under concurrency: with --isolation, every worker uses its
    own session and a distinctive question, and the response must echo THAT
    session id (a leak between sessions is reported as a failure).
It does NOT bypass the API's rate limiter - that limiter is the system behaving
as designed, so a run longer than its window mostly measures 429s. Use it
against a staging deployment with representative limits and a real LLM before
claiming any capacity number; a local single-process run proves nothing about
production scale.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.metrics import percentile


async def worker(
    client: httpx.AsyncClient,
    base_url: str,
    queue: asyncio.Queue,
    results: list[dict],
    *,
    isolation: bool,
    question: str,
    path: str,
) -> None:
    while True:
        try:
            index = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        payload: dict = {"question": question}
        if isolation:
            payload = {
                "question": f"{question} (isolation marker {index})",
                "session_id": f"load-test-session-{index}",
            }
        started = time.perf_counter()
        try:
            if path == "/health":
                response = await client.get(f"{base_url}{path}")
            else:
                response = await client.post(f"{base_url}{path}", json=payload)
            elapsed = time.perf_counter() - started
            leaked = False
            if isolation and response.status_code == 200:
                leaked = response.json().get("session_id") != payload["session_id"]
            results.append({"status": response.status_code, "seconds": elapsed, "leaked": leaked})
        except httpx.HTTPError as exc:
            results.append(
                {"status": f"EXC:{type(exc).__name__}", "seconds": time.perf_counter() - started}
            )


async def run(args: argparse.Namespace) -> dict:
    queue: asyncio.Queue = asyncio.Queue()
    for i in range(args.requests):
        queue.put_nowait(i)
    results: list[dict] = []
    limits = httpx.Limits(max_connections=args.concurrency * 2)
    started = time.perf_counter()
    async with httpx.AsyncClient(timeout=args.timeout, limits=limits) as client:
        await asyncio.gather(
            *(
                worker(
                    client,
                    args.base_url.rstrip("/"),
                    queue,
                    results,
                    isolation=args.isolation,
                    question=args.question,
                    path=args.path,
                )
                for _ in range(args.concurrency)
            )
        )
    wall = time.perf_counter() - started
    statuses = Counter(str(r["status"]) for r in results)
    ok_latencies = [r["seconds"] for r in results if r["status"] == 200]
    server_errors = sum(c for s, c in statuses.items() if s.startswith(("5", "EXC")))
    return {
        "target": f"{args.base_url}{args.path}",
        "requests": len(results),
        "concurrency": args.concurrency,
        "wall_seconds": round(wall, 2),
        "throughput_rps": round(len(results) / wall, 2) if wall else None,
        "status_counts": dict(statuses),
        "server_error_or_transport_count": server_errors,
        "rate_limited_429": statuses.get("429", 0),
        "latency_200_seconds": {
            "n": len(ok_latencies),
            "p50": round(percentile(ok_latencies, 50), 3),
            "p95": round(percentile(ok_latencies, 95), 3),
            "p99": round(percentile(ok_latencies, 99), 3),
            "mean": round(statistics.fmean(ok_latencies), 3) if ok_latencies else None,
        },
        "session_leaks": sum(1 for r in results if r.get("leaked")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--path", default="/chat", choices=["/chat", "/health"])
    parser.add_argument("--requests", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=10)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--question", default="What is Section 303 of the Bharatiya Nyaya Sanhita?")
    parser.add_argument("--isolation", action="store_true", help="per-worker sessions + echo check")
    parser.add_argument("--out", default="")
    args = parser.parse_args()
    report = asyncio.run(run(args))
    text = json.dumps(report, indent=1)
    print(text)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
    return 1 if report["server_error_or_transport_count"] or report["session_leaks"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
