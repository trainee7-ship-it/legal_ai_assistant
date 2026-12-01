"""Latency smoke test: p50/p95/p99 per endpoint at a fixed concurrency.

    python scripts/perf_smoke.py --base-url http://127.0.0.1:18000 --requests 200 --concurrency 10

Targets a server backed by DISPOSABLE data (it registers throwaway accounts).
Numbers are only meaningful relative to the stated hardware, dataset and
concurrency -- print them with that context, never as a general SLO.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid
from typing import Any

import httpx

PASSWORD = "Str0ng!Passw0rd#2026"


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


async def run(name: str, make_request, total: int, concurrency: int) -> dict[str, Any]:
    latencies: list[float] = []
    errors = 0
    statuses: dict[int, int] = {}
    gate = asyncio.Semaphore(concurrency)

    async def one(i: int) -> None:
        nonlocal errors
        async with gate:
            started = time.perf_counter()
            try:
                response = await make_request(i)
                statuses[response.status_code] = statuses.get(response.status_code, 0) + 1
                ok = response.status_code < 500
            except httpx.HTTPError:
                ok = False
            latencies.append((time.perf_counter() - started) * 1000)
            errors += 0 if ok else 1

    wall = time.perf_counter()
    await asyncio.gather(*(one(i) for i in range(total)))
    wall = time.perf_counter() - wall
    return {
        "endpoint": name,
        "n": total,
        "errors_5xx": errors,
        "status_counts": {str(k): v for k, v in sorted(statuses.items())},
        "rps": round(total / wall, 1),
        "p50_ms": round(percentile(latencies, 50), 1),
        "p95_ms": round(percentile(latencies, 95), 1),
        "p99_ms": round(percentile(latencies, 99), 1),
        "mean_ms": round(statistics.fmean(latencies), 1),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=10)
    args = parser.parse_args()
    n, c = args.requests, args.concurrency
    limits = httpx.Limits(max_connections=c * 2)
    async with httpx.AsyncClient(base_url=args.base_url, timeout=120, limits=limits) as client:
        email = f"perf-{uuid.uuid4().hex[:8]}@example.com"
        token = (
            await client.post(
                "/register", json={"email": email, "password": PASSWORD, "full_name": "Perf"}
            )
        ).json()["access_token"]
        auth = {"Authorization": f"Bearer {token}"}
        rows = [
            await run("GET /health/live", lambda i: client.get("/health/live"), n, c),
            await run("GET /health/ready", lambda i: client.get("/health/ready"), n, c),
            await run(
                "POST /login (bcrypt)",
                lambda i: client.post("/login", json={"email": email, "password": PASSWORD}),
                min(n, 40),
                min(c, 4),
            ),
            await run(
                "POST /search",
                lambda i: client.post(
                    "/search", json={"query": "punishment for theft", "top_k": 5}, headers=auth
                ),
                n,
                c,
            ),
            await run(
                "POST /chat (no LLM: no KB hit)",
                lambda i: client.post(
                    "/chat",
                    json={"question": f"What is Section {100 + i} of the BNS?"},
                    headers=auth,
                ),
                min(n, 60),
                min(c, 5),
            ),
        ]
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
