"""Routing / typo / multilingual regression harness.

Offline mode scores the real `ConversationIntentClassifier` (plus the real
language detector) against `tests/benchmarks/routing_typo_multilingual_v1.json`.
`--live` additionally POSTs each case to a running backend and scores source
relevance (`expect_act` / `forbid_act`) and latency. The benchmark file holds
inputs and expectations only; every number is computed here.

    python -m app.evaluation.routing_regression            # offline, fast
    python -m app.evaluation.routing_regression --live     # needs backend on :8010
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.intent.classifier import ConversationIntentClassifier
from app.language.detector import LanguageDetector

BENCHMARK = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "benchmarks"
    / "routing_typo_multilingual_v1.json"
)

_CASUAL_INTENTS = {"Out of Domain", "General Conversation"}
_CLARIFY_INTENTS = {"Typo Clarification"}


def route_of(intent: str) -> str:
    if intent in _CLARIFY_INTENTS:
        return "clarify"
    if intent in _CASUAL_INTENTS:
        return "casual"
    return "legal"


@dataclass
class CaseResult:
    case: dict[str, Any]
    intent: str
    route: str
    language: str
    route_ok: bool
    language_ok: bool
    live: dict[str, Any] | None = None

    @property
    def known_gap(self) -> bool:
        return bool(self.case.get("known_gap"))


@dataclass
class Report:
    results: list[CaseResult] = field(default_factory=list)

    def accuracy(self, key: str, *, include_known_gaps: bool = True) -> float:
        rows = [r for r in self.results if include_known_gaps or not r.known_gap]
        return round(sum(1 for r in rows if getattr(r, key)) / max(len(rows), 1), 4)

    def failures(self, *, include_known_gaps: bool = False) -> list[CaseResult]:
        return [
            r for r in self.results if not r.route_ok and (include_known_gaps or not r.known_gap)
        ]

    def by_category(self) -> dict[str, float]:
        buckets: dict[str, list[bool]] = defaultdict(list)
        for r in self.results:
            buckets[r.case["category"]].append(r.route_ok)
        return {k: round(sum(v) / len(v), 4) for k, v in sorted(buckets.items())}

    def live_summary(self) -> dict[str, Any]:
        live = [r.live for r in self.results if r.live and "error" not in r.live]
        scored = [x for x in live if x.get("source_ok") is not None]
        latencies = sorted(x["latency_s"] for x in live)
        return {
            "answered": len(live),
            "source_relevance": round(
                sum(1 for x in scored if x["source_ok"]) / max(len(scored), 1), 4
            ),
            "latency_p50_s": round(statistics.median(latencies), 2) if latencies else None,
            "latency_p95_s": round(latencies[int(0.95 * (len(latencies) - 1))], 2)
            if latencies
            else None,
        }


def load_cases(path: Path = BENCHMARK) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if any(k in data for k in ("results", "accuracy", "score")):
        raise ValueError("benchmark file must hold inputs and expectations only")
    cases = data["cases"]
    if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
        raise ValueError("benchmark cases must be a list of objects")
    return [dict(case) for case in cases]


def evaluate_routing(cases: list[dict[str, Any]] | None = None) -> Report:
    classifier = ConversationIntentClassifier()
    detector = LanguageDetector()
    report = Report()
    for case in cases or load_cases():
        language = detector.detect(case["text"])
        match = classifier.classify(case["text"], {}, language)
        route = route_of(match.intent)
        report.results.append(
            CaseResult(
                case=case,
                intent=match.intent,
                route=route,
                language=language,
                route_ok=route == case["route"],
                # Hinglish vs English is a soft distinction for short text; a
                # romanized-Hindi case detected as either is not a routing fault.
                language_ok=language == case["lang"]
                or {language, case["lang"]} <= {"english", "hinglish"}
                # Half-Latin, half-Devanagari text is legitimately either.
                or (
                    case["category"] == "mixed_script"
                    and {language, case["lang"]} <= {"hindi", "hinglish"}
                ),
            )
        )
    return report


def _source_ok(case: dict[str, Any], sources: list[dict[str, Any]]) -> bool | None:
    names = [str(s.get("act_name") or s.get("title") or "").lower() for s in sources]
    expect = [e.lower() for e in case.get("expect_act", [])]
    forbid = [f.lower() for f in case.get("forbid_act", [])]
    if case["route"] != "legal" or not (expect or forbid):
        return None
    if forbid and names and any(f in names[0] for f in forbid):
        return False
    return not (expect and not any(e in n for e in expect for n in names))


def run_live(report: Report, base_url: str = "http://127.0.0.1:8010", pause_s: float = 1.2) -> None:
    for result in report.results:
        body = json.dumps({"question": result.case["text"]}).encode("utf-8")
        request = urllib.request.Request(
            f"{base_url}/chat", body, {"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                payload = json.load(response)
        except Exception as exc:  # noqa: BLE001 - recorded, never raised
            result.live = {"error": str(exc), "latency_s": round(time.perf_counter() - started, 2)}
            continue
        result.live = {
            "latency_s": round(time.perf_counter() - started, 2),
            "source_ok": _source_ok(result.case, payload.get("sources", [])),
            "acts": [s.get("act_name") for s in payload.get("sources", [])][:3],
        }
        time.sleep(pause_s)  # stay under the 60 req/min per-IP limit


def render(report: Report) -> str:
    lines = [
        (
            f"cases={len(report.results)}  routing_accuracy={report.accuracy('route_ok')}"
            f"  (excl. known gaps: {report.accuracy('route_ok', include_known_gaps=False)})"
            f"  language_accuracy={report.accuracy('language_ok')}"
        ),
        f"by category: {report.by_category()}",
    ]
    for r in report.failures(include_known_gaps=True):
        tag = "KNOWN-GAP" if r.known_gap else "FAIL"
        lines.append(
            f"  {tag} {r.case['id']}: want {r.case['route']}, got {r.route} "
            f"({r.intent}; lang {r.language}) :: {r.case['text']}"
        )
    for r in report.results:
        if not r.language_ok:
            lines.append(
                f"  LANG-MISS {r.case['id']}: want {r.case['lang']}, detected {r.language}"
            )
    live = report.live_summary()
    if live["answered"]:
        lines.append(f"live: {live}")
        for r in report.results:
            if r.live and r.live.get("source_ok") is False:
                lines.append(f"  SOURCE-MISS {r.case['id']}: {r.live.get('acts')}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8010")
    args = parser.parse_args()
    report = evaluate_routing()
    if args.live:
        run_live(report, args.base_url)
    print(render(report))


if __name__ == "__main__":
    main()
