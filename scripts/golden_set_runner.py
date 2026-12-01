"""Run the legal golden set against a RUNNING server (read-only: only POSTs /chat).

Usage (server on :8010, real LLM provider configured):

    python scripts/golden_set_runner.py --repeats 3 --pace 12 --out .tmp/golden_run.json
    python scripts/golden_set_runner.py --only GS-SCH-01 --repeats 10   # flakiness probe

For each live case: one fresh session per repetition, mechanical checks from
`tests/golden/golden_checks.py`, per-case pass rate. Afterwards (unless
--no-kb-check) every source any response cited is checked against MongoDB:
it must have at least one chunk that is active + approved + verified, and no
cited source may be superseded-only.

Exit code 0 only if every `critical` case passed every repetition and the
source-status invariant held. `human_review_required` cases are listed in the
report for the lawyer checklist; passing them mechanically does not clear them.
Pacing matters: the provider rate-limits rapid-fire traffic, and a throttled
run answers from the deterministic fallback, which would hide real behaviour.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests" / "golden"))
sys.path.insert(0, str(ROOT))

import golden_checks as gc


def ask(client: httpx.Client, base: str, question: str, session: str | None = None) -> dict:
    started = time.time()
    response = client.post(
        f"{base}/chat",
        json={"question": question, "session_id": session or str(uuid.uuid4())},
        timeout=240,
    )
    body = response.json() if response.status_code == 200 else {"answer": "", "sources": []}
    body["_http_status"] = response.status_code
    body["_elapsed_s"] = round(time.time() - started, 1)
    return body


def summarize(response: dict) -> dict:
    return {
        "http": response.get("_http_status"),
        "elapsed_s": response.get("_elapsed_s"),
        "cache_hit": response.get("cache_hit"),
        "confidence": response.get("confidence"),
        "no_verified_context": response.get("no_verified_context"),
        "degraded": "Verified Knowledge Base provision relevant" in str(response.get("answer", "")),
        "sources": gc.source_names(response),
        "answer_head": str(response.get("answer", ""))[:400],
    }


def run_case(client: httpx.Client, base: str, case: dict, repeats: int, pace: float) -> dict:
    kind = case.get("type", "single")
    reps = []
    cited: set[str] = set()
    n = max(repeats, case.get("repeat_for_flakiness", 0) if repeats > 1 else 0) or 1
    for i in range(n):
        failures: list[str] = []
        detail: list[dict] = []
        if kind == "sequence":
            for step in case["steps"]:
                resp = ask(client, base, step["query"])
                failures += [f"{step['query']!r}: {f}" for f in gc.evaluate(step, resp)]
                detail.append(summarize(resp))
                cited.update(gc.source_names(resp))
                time.sleep(pace)
        elif kind == "cache_equivalence":
            first = ask(client, base, case["query"])
            time.sleep(pace)
            second = ask(client, base, case["query"])
            failures += [f"cold: {f}" for f in gc.evaluate(case, first)]
            failures += [f"warm: {f}" for f in gc.evaluate(case, second)]
            if case["checks"].get("cold_warm_same_sources") and not gc.same_source_set(
                first, second
            ):
                failures.append(
                    f"cold/warm source sets differ: {gc.source_names(first)} vs {gc.source_names(second)}"
                )
            if second.get("cache_hit") is None:
                failures.append("second identical request was not served from cache")
            detail += [summarize(first), summarize(second)]
            cited.update(gc.source_names(first) + gc.source_names(second))
        else:
            resp = ask(client, base, case["query"])
            failures = gc.evaluate(case, resp)
            detail.append(summarize(resp))
            cited.update(gc.source_names(resp))
        reps.append(
            {"rep": i + 1, "passed": not failures, "failures": failures, "responses": detail}
        )
        time.sleep(pace)
    passed = sum(1 for r in reps if r["passed"])
    return {
        "id": case["id"],
        "category": case["category"],
        "critical": case.get("critical", False),
        "human_review_required": case.get("human_review_required", False),
        "repetitions": n,
        "passed": passed,
        "pass_rate": round(passed / n, 3),
        "reps": reps,
        "_cited": sorted(cited),
    }


async def source_status_violations(sources: set[str]) -> dict[str, str]:
    from app.database.mongodb import mongodb
    from app.models.collections import EMBEDDINGS_METADATA

    await mongodb.connect()
    collection = mongodb.db[EMBEDDINGS_METADATA]
    bad: dict[str, str] = {}
    for source in sorted(s for s in sources if s):
        usable = await collection.find_one(
            {
                "metadata.source_document": source,
                "metadata.document_status": "active",
                "metadata.review_status": "approved",
                "metadata.verification_status": {"$in": ["verified", "machine_verified"]},
            },
            {"_id": 1},
        )
        if usable is None:
            bad[source] = "no active+approved+verified chunk"
    await mongodb.close()
    return bad


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--pace", type=float, default=10.0, help="seconds between requests")
    parser.add_argument("--only", nargs="*", default=None, help="case ids")
    parser.add_argument("--category", nargs="*", default=None)
    parser.add_argument("--out", default=".tmp/golden_run.json")
    parser.add_argument("--no-kb-check", action="store_true")
    args = parser.parse_args()

    golden = gc.load_golden()
    live_types = {"single", "sequence", "cache_equivalence"}
    cases = [
        c
        for c in golden["cases"]
        if c.get("type", "single") in live_types
        and (not args.only or c["id"] in args.only)
        and (not args.category or c["category"] in args.category)
    ]
    results = []
    with httpx.Client() as client:
        for case in cases:
            result = run_case(client, args.base_url, case, args.repeats, args.pace)
            results.append(result)
            flag = "PASS" if result["passed"] == result["repetitions"] else "FAIL"
            print(f"{flag} {result['id']} {result['passed']}/{result['repetitions']}", flush=True)
            for rep in result["reps"]:
                for failure in rep["failures"]:
                    print(f"     - {failure}", flush=True)

    cited = {s for r in results for s in r["_cited"]}
    violations: dict[str, str] = {}
    if not args.no_kb_check:
        violations = asyncio.run(source_status_violations(cited))
    critical_failures = [
        r["id"] for r in results if r["critical"] and r["passed"] != r["repetitions"]
    ]
    degraded = sum(
        1 for r in results for rep in r["reps"] for d in rep["responses"] if d["degraded"]
    )
    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "base_url": args.base_url,
        "repeats": args.repeats,
        "cases_run": len(results),
        "cases_all_passed": sum(1 for r in results if r["passed"] == r["repetitions"]),
        "critical_failures": critical_failures,
        "degraded_fallback_responses": degraded,
        "source_status_violations": violations,
        "human_review_case_ids": [r["id"] for r in results if r["human_review_required"]],
        "results": results,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))
    return 0 if not critical_failures and not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
