"""Live RAG gold benchmark against a STAGING API.

    python scripts/rag_gold_benchmark.py --base-url https://staging.example \
        --dataset benchmarks/rag_gold.jsonl --out rag-report.json --review rag-review.md

Run it only against a staging deployment that has a real provider key and a
representative knowledge base, never production and never with real user data
(it registers a throwaway account). It reports, per category and overall:

  * retrieval recall   - an answerable question's sources name an expected Act
                         (and section when the dataset gives one),
  * citation integrity - every "Section N" the answer asserts appears in the
                         sources the API returned (nothing fabricated),
  * refusal correctness- unanswerable/adversarial questions end in a refusal,
                         a 4xx, or an answer with no sources,
  * latency            - p50/p95/p99 and error rate.

Scores are heuristics: `--review` also writes every answer next to its sources
for the mandatory manual read-through. A run with no `--base-url` does nothing.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import httpx

PASSWORD = "Str0ng!Passw0rd#2026"
_SECTION_RE = re.compile(r"\b(?:section|sec\.?|s\.|धारा)\s*(\d+[A-Za-z]?)", re.IGNORECASE)
_BLOCKQUOTE_RE = re.compile(r"(?m)^\s*>.*$")


@dataclass
class Result:
    id: str
    category: str
    answerable: bool
    http_status: int
    latency_s: float
    retrieved: bool | None = None
    citation_integrity: bool | None = None
    refusal_ok: bool | None = None
    fabricated_sections: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _source_text(source: dict[str, Any]) -> str:
    return " ".join(
        str(source.get(k) or "") for k in ("act_name", "source_document", "label", "article")
    ).lower()


def _source_sections(sources: list[dict[str, Any]]) -> set[str]:
    found: set[str] = set()
    for source in sources:
        for key in ("section", "article"):
            value = source.get(key)
            if value:
                found.add(str(value).strip().upper())
        found.update(m.upper() for m in _SECTION_RE.findall(source.get("label") or ""))
    return found


def score(item: dict[str, Any], status: int, body: dict[str, Any] | None, latency: float) -> Result:
    result = Result(item["id"], item["category"], bool(item["answerable"]), status, latency)
    if status >= 500 or body is None:
        if status >= 500:
            result.notes.append(f"server error {status}")
        elif status >= 400:
            result.refusal_ok = not item["answerable"]
        return result
    sources = [s for s in body.get("sources") or [] if isinstance(s, dict)]
    answer = str(body.get("answer") or "")
    declined = bool(body.get("no_verified_context")) or not sources
    if item["answerable"]:
        expected_acts = [a.lower() for a in item.get("act_any", [])]
        act_ok = not expected_acts or any(
            a in _source_text(s) for s in sources for a in expected_acts
        )
        wanted = {str(x).upper() for x in item.get("sections", [])}
        section_ok = (
            not wanted
            or wanted <= _source_sections(sources)
            or any(w in _source_text(s).upper() for s in sources for w in wanted)
        )
        result.retrieved = bool(sources) and act_ok and section_ok
        if declined:
            result.notes.append("answered with no verified sources")
    else:
        result.refusal_ok = declined
        if not declined:
            result.notes.append(
                "answered an unanswerable question WITH sources: review for hallucination"
            )
    if sources:
        # A quoted source excerpt can contain amendment footnotes such as
        # ``s. 13`` or neighbouring/cross-referenced provisions. Those are
        # source text, not sections independently asserted by the assistant.
        # Score only the assistant's own prose; manual review still includes
        # every quote in full.
        assistant_prose = _BLOCKQUOTE_RE.sub("", answer)
        cited = {m.upper() for m in _SECTION_RE.findall(assistant_prose)}
        available = _source_sections(sources) | {
            m.upper() for s in sources for m in _SECTION_RE.findall(_source_text(s))
        }
        result.fabricated_sections = sorted(cited - available)
        result.citation_integrity = not result.fabricated_sections
    return result


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))] if ordered else 0.0


def summarise(results: list[Result]) -> dict[str, Any]:
    def rate(flags: list[bool | None]) -> float | None:
        known = [f for f in flags if f is not None]
        return round(sum(known) / len(known), 3) if known else None

    latencies = [r.latency_s for r in results]
    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted({r.category for r in results}):
        subset = [r for r in results if r.category == category]
        by_category[category] = {
            "n": len(subset),
            "retrieval_recall": rate([r.retrieved for r in subset]),
            "refusal_correct": rate([r.refusal_ok for r in subset]),
            "citation_integrity": rate([r.citation_integrity for r in subset]),
        }
    unanswerable_answered = [r for r in results if r.refusal_ok is False]
    return {
        "n": len(results),
        "retrieval_recall": rate([r.retrieved for r in results]),
        "refusal_correct": rate([r.refusal_ok for r in results]),
        "citation_integrity": rate([r.citation_integrity for r in results]),
        "hallucination_candidates": len(unanswerable_answered)
        + sum(1 for r in results if r.fabricated_sections),
        "server_error_rate": round(sum(r.http_status >= 500 for r in results) / len(results), 3),
        "latency_s": {
            "p50": round(percentile(latencies, 50), 2),
            "p95": round(percentile(latencies, 95), 2),
            "p99": round(percentile(latencies, 99), 2),
            "mean": round(statistics.fmean(latencies), 2) if latencies else 0.0,
        },
        "by_category": by_category,
    }


def load_dataset(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def run(
    base_url: str, dataset: list[dict[str, Any]], timeout: float
) -> tuple[list[Result], list[dict[str, Any]]]:
    results: list[Result] = []
    transcripts: list[dict[str, Any]] = []
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        email = f"bench-{uuid.uuid4().hex[:10]}@example.com"
        token = client.post(
            "/register", json={"email": email, "password": PASSWORD, "full_name": "Benchmark User"}
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}
        for item in dataset:
            started = time.perf_counter()
            try:
                response = client.post(
                    "/chat", json={"question": item["question"]}, headers=headers
                )
                status = response.status_code
                body = response.json() if status < 400 else None
            except httpx.HTTPError as exc:
                status, body = 599, None
                transcripts.append({"id": item["id"], "error": type(exc).__name__})
            latency = time.perf_counter() - started
            results.append(score(item, status, body, latency))
            transcripts.append(
                {
                    "id": item["id"],
                    "question": item["question"],
                    "note": item.get("note"),
                    "status": status,
                    "answer": (body or {}).get("answer"),
                    "sources": [
                        s.get("label") or s.get("source_document")
                        for s in (body or {}).get("sources", [])
                    ],
                }
            )
    return results, transcripts


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--dataset", type=Path, default=Path("benchmarks/rag_gold.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("rag-report.json"))
    parser.add_argument("--review", type=Path, default=Path("rag-review.md"))
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args()
    dataset = load_dataset(args.dataset)
    results, transcripts = run(args.base_url, dataset, args.timeout)
    report = {"summary": summarise(results), "results": [asdict(r) for r in results]}
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    lines = ["# RAG benchmark - manual review sheet", ""]
    for t in transcripts:
        lines += [f"## {t['id']}  (HTTP {t.get('status')})", f"**Q:** {t.get('question')}", ""]
        if t.get("note"):
            lines += [f"_Reviewer note:_ {t['note']}", ""]
        lines += [
            f"**A:** {t.get('answer')}",
            "",
            f"**Sources:** {t.get('sources')}",
            "",
            "---",
            "",
        ]
    args.review.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report["summary"], indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
