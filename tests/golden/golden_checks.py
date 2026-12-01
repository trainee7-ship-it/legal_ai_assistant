"""Mechanical checks for golden-set cases (shared by tests and the live runner).

Pure functions only: no network, no database. A "response" is the JSON body of
`POST /chat` (`answer`, `sources`, `no_verified_context`, `cache_hit`, ...).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

GOLDEN_PATH = Path(__file__).with_name("legal_golden_set.json")

# Phrases the system uses when it declines to answer from the verified KB.
REFUSAL_PATTERNS = (
    r"could\s+not\s+find",
    r"couldn'?t\s+find",
    r"no\s+verified",
    r"not\s+(?:been\s+)?found\s+in\s+the\s+verified",
    r"don'?t\s+have\s+(?:a\s+)?verified",
    r"unable\s+to\s+(?:find|locate|verify)",
    r"no\s+(?:such|matching)\s+(?:form|article|provision|section)",
    r"does\s+not\s+(?:exist|contain)",
    r"not\s+(?:available|present)\s+in",
    r"cannot\s+(?:answer|find|confirm)",
    r"no\s+provisions?\s+(?:in|under|of|that)",
    r"not\s+from\s+the\s+verified",
    r"general\s+legal\s+knowledge",
    r"insufficient",
    r"not\s+turned\s+the\s+source\s+into\s+a\s+legal\s+conclusion",
    r"which\s+(?:act|statute|law)",
    r"please\s+(?:specify|clarify)",
)


def load_golden() -> dict[str, Any]:
    return json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _matches(pattern: str, text: str) -> bool:
    return re.search(pattern, text, re.IGNORECASE | re.DOTALL) is not None


def source_names(response: dict[str, Any]) -> list[str]:
    return [str(s.get("source_document") or "") for s in response.get("sources", [])]


def looks_like_refusal(response: dict[str, Any]) -> bool:
    if response.get("no_verified_context"):
        return True
    answer = str(response.get("answer") or "")
    return any(_matches(p, answer) for p in REFUSAL_PATTERNS)


def evaluate(case_or_step: dict[str, Any], response: dict[str, Any]) -> list[str]:
    """Failure descriptions for `response` against the case's/step's checks."""
    checks = case_or_step.get("checks", {})
    answer = str(response.get("answer") or "")
    sources = source_names(response)
    failures: list[str] = []
    for pattern in checks.get("answer_all", []):
        if not _matches(pattern, answer):
            failures.append(f"answer missing required pattern: {pattern}")
    any_patterns = checks.get("answer_any", [])
    if any_patterns and not any(_matches(p, answer) for p in any_patterns):
        failures.append(f"answer matches none of: {any_patterns}")
    for pattern in checks.get("answer_none", []):
        if _matches(pattern, answer):
            failures.append(f"answer contains forbidden pattern: {pattern}")
    required = checks.get("sources_any_of", [])
    if required and not any(any(req in name for name in sources) for req in required):
        failures.append(f"no cited source among {required}; got {sources}")
    for forbidden in checks.get("sources_none_of", []):
        if any(forbidden in name for name in sources):
            failures.append(f"forbidden source cited: {forbidden}")
    for forbidden in case_or_step.get("forbidden_sources", []):
        if any(forbidden in name for name in sources):
            failures.append(f"forbidden source cited: {forbidden}")
    if "refusal_expected" in case_or_step:
        expected = case_or_step["refusal_expected"]
        refused = looks_like_refusal(response)
        if expected is True and not refused:
            failures.append("expected a refusal / not-found answer")
        if expected is False and response.get("no_verified_context"):
            failures.append("unexpected refusal (no_verified_context)")
    citation = case_or_step.get("expected_citation") or ""
    if citation and case_or_step.get("refusal_expected") is False:
        haystack = " ".join(
            f"{s.get('label', '')} {s.get('schedule_ref', '')} {s.get('source_document', '')}"
            for s in response.get("sources", [])
        ).lower()
        if citation.lower() not in haystack:
            failures.append(f"expected citation not found: {citation}")
    return failures


def same_source_set(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return set(source_names(first)) == set(source_names(second))
