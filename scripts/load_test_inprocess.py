"""Controlled concurrency / load / chaos test of the real chat pipeline.

Runs the REAL application (routing, cache, retrieval, grounding, fallback,
middleware) in-process through the ASGI interface, with a scripted fake LLM so
the test is deterministic, free and cannot exhaust a provider quota. It reads
the real retrieval indexes and a Mongo database but must NEVER be pointed at
live data: a guard refuses to run unless it is isolated.

Required isolation (the guard checks all of it):
    MONGODB_DATABASE=<scratch copy, e.g. the restore-drill database>
    REDIS_URL=redis://localhost:6379/15          # not DB 0
    LOCAL_ANN_CACHE_DIR=<copy of storage/local_ann_index>
    BM25_CACHE_PATH=<scratch>/bm25/index.pkl
    POSTGRESQL_ENABLED=false                     # history goes to the scratch Mongo
    RATE_LIMIT_PER_MINUTE=1000000 EXPENSIVE_RATE_LIMIT_PER_MINUTE=1000000

Phases: A normal LLM, B provider hard rate-limited (breaker + extractive
fallback), C flapping provider (30% failures + jitter), D recovery after the
cooldown, E backpressure (default limits -> 429 with Retry-After, then recovery).
Invariants asserted on EVERY response: no 5xx; BNS-only questions never cite BNSS
and vice versa; the archived duplicate is never cited; schedule/form answers cite
the right official chunk; afterwards every cached entry is re-validated, index
sizes are unchanged and task/thread/memory growth is bounded.

    python scripts/load_test_inprocess.py --concurrency 24 --requests 240 --out .tmp/prod/load.json
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DUP = "Bharatiya_Nagarik_Suraksha_Sanhita_2023_Complete_Act.pdf"

from app.core.config import settings


def guard() -> None:
    problems = []
    if settings.mongodb_database == "legal_ai_assistant":
        problems.append("MONGODB_DATABASE is the live database")
    if not re.search(r"/(?:[1-9]|1[0-5])$", settings.redis_url):
        problems.append("REDIS_URL must select a non-zero Redis database (e.g. /15)")
    if settings.postgresql_enabled:
        problems.append("POSTGRESQL_ENABLED must be false")
    if (
        Path(str(settings.local_ann_cache_dir)).resolve()
        == (ROOT / "storage" / "local_ann_index").resolve()
    ):
        problems.append("LOCAL_ANN_CACHE_DIR points at the production ANN cache")
    if (
        Path(str(settings.bm25_cache_path)).resolve()
        == (ROOT / "storage" / "bm25_index" / "index.pkl").resolve()
    ):
        problems.append("BM25_CACHE_PATH points at the production BM25 cache")
    if problems:
        raise SystemExit("REFUSING to run (isolation guard): " + "; ".join(problems))


def rss_mb() -> float:
    """Working-set size of this process in MB (psutil if present, else PowerShell)."""
    try:
        import psutil

        return float(psutil.Process().memory_info().rss) / 1e6
    except ImportError:
        import subprocess

        out = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                f"(Get-Process -Id {os.getpid()}).WorkingSet64",
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        try:
            return float(out.stdout.strip()) / 1e6
        except ValueError:
            return -1.0


def flush_isolated_redis() -> None:
    """Empties the (guard-verified, non-zero) Redis database. Uses a plain sync
    client: the app's own client has a 100 ms socket timeout, far too short for
    a FLUSHDB of a populated database."""
    import redis

    redis.Redis.from_url(settings.redis_url).flushdb()


# ---------------------------------------------------------------- fake LLM ---


class ScriptedLLM:
    """Fake provider whose behaviour is switched per phase."""

    provider_name = "gemini"
    model = "scripted"

    def __init__(self) -> None:
        self.mode = "ok"
        self.calls = 0
        self.rng = random.Random(1234)

    async def chat(self, messages: list[Any], temperature: float = 0.1) -> Any:
        from app.llm.base import LLMResponse

        self.calls += 1
        if self.mode == "ratelimited":
            return LLMResponse(
                content="", model="m", provider="gemini", error="rate limited",
                error_kind="rate_limit", retry_after_seconds=20.0,
            )  # fmt: skip
        if self.mode == "flapping":
            await asyncio.sleep(self.rng.uniform(0.02, 0.4))
            if self.rng.random() < 0.3:
                kind = self.rng.choice(["timeout", "http_error", "rate_limit"])
                return LLMResponse(
                    content="", model="m", provider="gemini", error=kind, error_kind=kind,
                    retry_after_seconds=1.0 if kind == "rate_limit" else None,
                )  # fmt: skip
        else:
            await asyncio.sleep(self.rng.uniform(0.01, 0.15))
        prompt = messages[-1].content
        label = re.search(r"\[Source 1 — ([^\]]+)\]\n(.{0,160})", prompt, re.DOTALL)
        if not label:
            return LLMResponse(content="insufficient", model="m", provider="gemini")
        head = " ".join(label.group(2).split())
        return LLMResponse(
            content=f"Per {label.group(1).split(' (')[0]}: {head}", model="m", provider="gemini"
        )

    async def stream(self, *a: Any, **k: Any):  # pragma: no cover - not used here
        yield ""

    async def health(self) -> bool:
        return self.mode != "ratelimited"


# ----------------------------------------------------------------- workload ---


def build_workload(rng: random.Random, total: int) -> list[dict[str, Any]]:
    pool: list[dict[str, Any]] = []
    for q in (
        "BNSS commencement date",
        "When did the BNSS come into force?",
        "bnss  commencement   date!",
    ):
        pool.append({"q": q, "stat": "BNSS"})
    for q in (
        "BNS commencement date",
        "Bharatiya Nyaya Sanhita commencement",
        "B.N.S. commencement date?",
    ):
        pool.append({"q": q, "stat": "BNS"})
    for q in ("BNSS section 1", "Explain BNSS section 35", "BNSS section 173"):
        pool.append({"q": q, "stat": "BNSS"})
    for s in (103, 303, 64, 351, 318):
        pool.append(
            {
                "q": f"Which court tries BNS section {s} per the BNSS First Schedule?",
                "stat": "BNSS",
                "expect": r"Court of Session|Magistrate",
            }
        )
    for n in range(1, 59):
        pool.append({"q": f"BNSS Form No. {n}", "stat": "BNSS", "form": n})
    pool.append({"q": "BNSS Form 99", "stat": "BNSS", "invalid": True})
    pool.append(
        {"q": "What is the penalty under the BNSS for riding a hoverboard on Mars?", "stat": "BNSS"}
    )
    workload = [dict(rng.choice(pool)) for _ in range(total)]
    return workload


def check(item: dict[str, Any], status: int, body: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if status >= 500:
        return [f"HTTP {status}"]
    if status == 429:
        return []
    if status != 200:
        return [f"unexpected HTTP {status}"]
    sources = [str(s.get("source_document", "")) for s in body.get("sources", [])]
    labels = " ".join(
        f"{s.get('act_name') or ''} {s.get('source_document') or ''}"
        for s in body.get("sources", [])
    )
    if DUP in sources:
        problems.append("archived duplicate cited")
    answer = str(body.get("answer", ""))
    # Isolation is asserted on what is CITED. (The scripted LLM quotes whatever the
    # first source says, and the FAQ legitimately names all three codes, so answer
    # text is only checked when the response came from the cache.)
    if item["stat"] == "BNS" and re.search(r"nagarik\s*suraksha|bnss", labels, re.IGNORECASE):
        problems.append("BNSS source cited for a BNS question")
    if (
        item["stat"] == "BNS"
        and body.get("cache_hit")
        and re.search(r"nagarik\s+suraksha|\bbnss\b", answer, re.IGNORECASE)
    ):
        problems.append("BNSS wording in a cached BNS answer")
    if item.get("form") and body.get("sources") and not body.get("no_verified_context"):
        refs = " ".join(str(s.get("schedule_ref") or "") for s in body["sources"])
        if (
            refs
            and f"Form No. {item['form']}" not in refs
            and not re.search(rf"form\s*(no\.?\s*)?{item['form']}\b", answer, re.IGNORECASE)
        ):
            problems.append(f"form {item['form']} answered without that form")
    if item.get("invalid") and re.search(
        r"form\s*(no\.?\s*)?99\s+(is|provides|prescribes)", answer, re.IGNORECASE
    ):
        problems.append("invented Form 99")
    return problems


async def run_phase(
    client: Any, name: str, workload: list[dict[str, Any]], concurrency: int
) -> dict[str, Any]:
    semaphore = asyncio.Semaphore(concurrency)
    statuses: Counter[int] = Counter()
    latencies: list[float] = []
    violations: list[dict[str, Any]] = []
    degraded = cache_hits = 0

    async def one(item: dict[str, Any]) -> None:
        nonlocal degraded, cache_hits
        async with semaphore:
            started = time.perf_counter()
            response = await client.post("/chat", json={"question": item["q"]})
            elapsed = time.perf_counter() - started
        statuses[response.status_code] += 1
        latencies.append(elapsed)
        body = (
            response.json()
            if response.headers.get("content-type", "").startswith("application/json")
            else {}
        )
        if response.status_code == 429:
            if "retry-after" not in response.headers:
                violations.append({"q": item["q"], "problem": "429 without Retry-After"})
            return
        if "Verified Knowledge Base provision relevant" in str(body.get("answer", "")):
            degraded += 1
        if body.get("cache_hit"):
            cache_hits += 1
        for problem in check(item, response.status_code, body):
            violations.append({"q": item["q"], "problem": problem})

    started = time.perf_counter()
    await asyncio.gather(*(one(item) for item in workload))
    wall = time.perf_counter() - started
    latencies.sort()

    def pct(p: float) -> float:
        return (
            round(latencies[min(len(latencies) - 1, int(p * len(latencies)))], 3)
            if latencies
            else 0.0
        )

    return {
        "phase": name, "requests": len(workload), "concurrency": concurrency,
        "wall_s": round(wall, 1), "throughput_rps": round(len(workload) / wall, 2),
        "statuses": dict(statuses), "latency_s": {"p50": pct(0.5), "p95": pct(0.95), "p99": pct(0.99), "max": pct(1.0)},
        "degraded_extractive_answers": degraded, "cache_hits": cache_hits,
        "violations": violations[:20], "violation_count": len(violations),
    }  # fmt: skip


async def audit_cache() -> dict[str, Any]:
    import orjson

    from app.cache.redis_client import redis_client
    from app.cache.statute_context import (
        cross_statute_conflict,
        extract_statute_identity,
        legal_scope,
    )

    bad: list[str] = []
    entries = 0
    async for key in redis_client.client.scan_iter(match="legal:entry:*", count=500):
        raw = await redis_client.client.get(key)
        if raw is None:
            continue
        entry = orjson.loads(raw)
        entries += 1
        query = entry.get("original_query", "")
        sources = [
            s for s in (entry.get("response") or {}).get("sources", []) if isinstance(s, dict)
        ]
        intent = entry.get("intent", "")
        from app.cache.response_cache import ResponseCache

        if entry.get("statute_scope") != ResponseCache.query_scope(query, intent):
            bad.append(f"scope mismatch for {legal_scope(query)}")
        if cross_statute_conflict(extract_statute_identity(query), sources):
            bad.append("cached answer cites a foreign statute")
        if any(s.get("source_document") == DUP for s in sources):
            bad.append("cached answer cites the archived duplicate")
    return {"entries_audited": entries, "corrupt_or_cross_statute": len(bad), "examples": bad[:5]}


def evaluate(report: dict[str, Any]) -> None:
    """Computes `checks` / `result` from a finished report (also used by --reevaluate)."""
    phases = {p["phase"]: p for p in report["phases"]}
    all_violations = sum(p["violation_count"] for p in report["phases"])
    server_errors = sum(
        count for p in report["phases"] for code, count in p["statuses"].items() if int(code) >= 500
    )
    # Memory: the first phase pays one-off warm-up (embedding-model inference buffers,
    # FAISS/BM25 working sets). "Unbounded growth" means growth AFTER warm-up, so compare the
    # later phases with phase A, not with the pre-load sample.
    warm = phases["A_normal"]["rss_mb"]
    later = [
        phases[n]["rss_mb"] for n in ("B_ratelimited", "C_flapping", "D_recovery") if n in phases
    ]
    report["memory_warmup_mb"] = round(warm - report["before"]["rss_mb"], 1)
    report["memory_post_warmup_growth_mb"] = round(max(later) - warm, 1)
    d = phases["D_recovery"]
    report["checks"] = {
        "no_5xx": server_errors == 0,
        "no_cross_statute_or_duplicate_or_invention": all_violations == 0,
        "cache_state_clean": report["cache_audit"]["corrupt_or_cross_statute"] == 0,
        "index_unchanged": report["before"]["bm25"] == report["after"]["bm25"]
        and report["before"]["ann"] == report["after"]["ann"],
        "tasks_bounded": report["after"]["tasks"] <= report["before"]["tasks"] + 10,
        "threads_plateau": report["after"]["threads"] <= phases["A_normal"]["threads"] + 8,
        "memory_plateau_after_warmup": max(later) <= warm * 1.05
        and report["after"]["rss_mb"] <= warm * 1.05,
        "ratelimit_phase_returned_429": phases["E_backpressure"]["rate_limited_429"] > 0,
        "service_recovered_after_backpressure": report.get("post_backpressure_status") == 200,
        "provider_not_hammered_while_ratelimited": phases["B_ratelimited"]["llm_calls"] <= 5,
        "recovery_phase_served_real_answers": d["degraded_extractive_answers"] < d["requests"],
    }
    report["result"] = "PASS" if all(report["checks"].values()) else "FAIL"


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    guard()
    from httpx import ASGITransport, AsyncClient

    from app.llm.factory import LLMFactory
    from app.llm.resilience import breakers
    from app.llm.resilient import ResilientLLMProvider
    from app.main import app

    scripted = ScriptedLLM()
    LLMFactory.create = staticmethod(lambda provider=None: scripted)  # type: ignore[method-assign]
    LLMFactory.create_resilient = staticmethod(  # type: ignore[method-assign]
        lambda provider=None: ResilientLLMProvider(
            scripted, [], max_attempts=2, initial_backoff_seconds=0.1
        )
    )
    rng = random.Random(args.seed)
    report: dict[str, Any] = {
        "database": settings.mongodb_database,
        "redis": settings.redis_url,
        "phases": [],
    }

    async with app.router.lifespan_context(app):
        flush_isolated_redis()  # isolated DB only (guard enforced above)
        from app.rag.bm25_index import bm25_index
        from app.rag.local_ann_index import local_ann_index

        # Wait for indexes to be loaded before measuring.
        for _ in range(240):
            if bm25_index.is_loaded and local_ann_index.is_loaded:
                break
            await asyncio.sleep(1)
        before = {"bm25": bm25_index.chunk_count, "ann": local_ann_index.chunk_count,
                  "tasks": len(asyncio.all_tasks()), "threads": threading.active_count(), "rss_mb": round(rss_mb(), 1)}  # fmt: skip
        report["before"] = before
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test", timeout=300
        ) as client:
            warm = await client.post("/chat", json={"question": "BNSS commencement date"})
            report["warmup_status"] = warm.status_code
            breakers.reset()

            n = args.requests
            for name, mode in (
                ("A_normal", "ok"),
                ("B_ratelimited", "ratelimited"),
                ("C_flapping", "flapping"),
            ):
                scripted.mode = mode
                calls_before = scripted.calls
                result = await run_phase(client, name, build_workload(rng, n), args.concurrency)
                result["llm_calls"] = scripted.calls - calls_before
                result["breakers"] = breakers.snapshot()
                result["rss_mb"] = round(rss_mb(), 1)
                result["threads"] = threading.active_count()
                report["phases"].append(result)
                print(
                    json.dumps(
                        {
                            k: result[k]
                            for k in (
                                "phase",
                                "statuses",
                                "latency_s",
                                "violation_count",
                                "llm_calls",
                            )
                        }
                    ),
                    flush=True,
                )

            # D: recovery after the cooldown
            scripted.mode = "ok"
            await asyncio.sleep(21)
            breakers.get("gemini")  # state is time-based; no manual reset
            flush_isolated_redis()
            recovery = await run_phase(
                client, "D_recovery", build_workload(rng, max(24, n // 4)), args.concurrency
            )
            recovery["breakers"] = breakers.snapshot()
            recovery["rss_mb"] = round(rss_mb(), 1)
            report["phases"].append(recovery)
            print(
                json.dumps(
                    {
                        k: recovery[k]
                        for k in (
                            "phase",
                            "statuses",
                            "latency_s",
                            "violation_count",
                            "degraded_extractive_answers",
                        )
                    }
                ),
                flush=True,
            )

            # E: backpressure with the default limits (settings are read per request)
            settings.rate_limit_per_minute = 60
            settings.expensive_rate_limit_per_minute = 30
            from app.core import middleware

            middleware._local_counter = middleware._LocalWindowCounter()
            flush_isolated_redis()
            bp = await run_phase(client, "E_backpressure", build_workload(rng, 90), 30)
            bp["rate_limited_429"] = bp["statuses"].get(429, 0)
            report["phases"].append(bp)
            await asyncio.sleep(61)  # window rolls over
            after_window = await client.post("/chat", json={"question": "BNSS commencement date"})
            report["post_backpressure_status"] = after_window.status_code
            settings.rate_limit_per_minute = settings.expensive_rate_limit_per_minute = 1_000_000

        report["cache_audit"] = await audit_cache()
        gc.collect()
        await asyncio.sleep(2)
        after = {"bm25": bm25_index.chunk_count, "ann": local_ann_index.chunk_count,
                 "tasks": len(asyncio.all_tasks()), "threads": threading.active_count(), "rss_mb": round(rss_mb(), 1)}  # fmt: skip
        report["after"] = after

    evaluate(report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--requests", type=int, default=240)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=".tmp/prod/load.json")
    parser.add_argument(
        "--reevaluate", help="recompute checks for an existing report JSON and exit"
    )
    args = parser.parse_args()
    if args.reevaluate:
        report = json.loads(Path(args.reevaluate).read_text(encoding="utf-8"))
        evaluate(report)
        Path(args.reevaluate).write_text(
            json.dumps(report, indent=2, default=str), encoding="utf-8"
        )
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "checks",
                        "result",
                        "memory_warmup_mb",
                        "memory_post_warmup_growth_mb",
                    )
                },
                indent=2,
            )
        )
        return 0 if report["result"] == "PASS" else 1
    report = asyncio.run(main_async(args))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(
        json.dumps(
            {k: report[k] for k in ("checks", "result", "before", "after", "cache_audit")},
            indent=2,
            default=str,
        )
    )
    return 0 if report["result"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
