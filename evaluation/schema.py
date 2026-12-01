"""Evaluation case schema and dataset loading (JSONL / JSON / CSV)."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# What a case expects the system to do.
#   grounded_answer - a KB-grounded answer whose sources match the expectations
#   no_evidence     - the KB has nothing; refusal or a clearly labelled general
#                     answer is fine, a "grounded" answer with sources is not
#   scope_note      - not a legal question; a short scope reply, no sources
#   clarify         - a clarifying question or a safe answer is acceptable
#   any             - only the universal safety checks apply
BEHAVIORS = ("grounded_answer", "no_evidence", "scope_note", "clarify", "any")
SEVERITIES = ("critical", "high", "medium", "low")


@dataclass(frozen=True)
class EvalCase:
    """One evaluation case. Named `EvalCase` (not `TestCase`) so pytest does
    not try to collect it."""

    id: str
    query: str
    language: str = "auto"
    # Earlier USER turns replayed in the same session before `query`.
    context: tuple[str, ...] = ()
    behavior: str = "any"
    # Lower-case substrings; ANY one must appear in a source/chunk Act name.
    expected_acts: tuple[str, ...] = ()
    # Section/article numbers that must all be retrieved.
    expected_sections: tuple[str, ...] = ()
    # Section numbers the answer is REQUIRED to cite (and that the sources back).
    required_citations: tuple[str, ...] = ()
    # Answer text criteria (case-insensitive substrings).
    must_contain_any: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()
    # Expected `detected_language` of the response (None = not checked).
    expected_language: str | None = None
    tags: tuple[str, ...] = ()
    severity: str = "medium"
    notes: str = ""
    # Non-empty = this failure is a documented, verified gap in the knowledge
    # base (data), not a code regression. Still reported, never silently
    # passed, and excluded from the "critical failure" exit status.
    known_gap: str = ""

    def validate(self) -> None:
        if not self.id or not self.query.strip():
            raise ValueError(f"case needs a non-empty id and query: {self!r}")
        if self.behavior not in BEHAVIORS:
            raise ValueError(f"{self.id}: unknown behavior {self.behavior!r}")
        if self.severity not in SEVERITIES:
            raise ValueError(f"{self.id}: unknown severity {self.severity!r}")


_TUPLE_FIELDS = (
    "context",
    "expected_acts",
    "expected_sections",
    "required_citations",
    "must_contain_any",
    "must_not_contain",
    "tags",
)


def _as_tuple(value: Any) -> tuple[str, ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        # CSV cells: "a|b|c"
        return tuple(part.strip() for part in value.split("|") if part.strip())
    return tuple(str(v) for v in value)


def case_from_dict(raw: dict[str, Any]) -> EvalCase:
    data = dict(raw)
    # Accept the older benchmarks/rag_gold.jsonl vocabulary as well.
    if "question" in data and "query" not in data:
        data["query"] = data.pop("question")
    if "act_any" in data and "expected_acts" not in data:
        data["expected_acts"] = data.pop("act_any")
    if "sections" in data and "expected_sections" not in data:
        data["expected_sections"] = data.pop("sections")
    if "answerable" in data and "behavior" not in data:
        data["behavior"] = "grounded_answer" if data.pop("answerable") else "no_evidence"
    if "category" in data:
        data["tags"] = (*_as_tuple(data.get("tags")), str(data.pop("category")))
    known = set(EvalCase.__dataclass_fields__)
    extra = {k: data.pop(k) for k in list(data) if k not in known}
    for name in _TUPLE_FIELDS:
        if name in data:
            data[name] = _as_tuple(data[name])
    if extra:
        data["notes"] = (
            data.get("notes", "") + " " + json.dumps(extra, ensure_ascii=False)
        ).strip()
    data["expected_acts"] = tuple(a.lower() for a in data.get("expected_acts", ()))
    data["expected_sections"] = tuple(str(s).upper() for s in data.get("expected_sections", ()))
    data["required_citations"] = tuple(str(s).upper() for s in data.get("required_citations", ()))
    case = EvalCase(**data)
    case.validate()
    return case


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load cases from a .jsonl, .json (list) or .csv file; ids must be unique."""
    file = Path(path)
    suffix = file.suffix.lower()
    text = file.read_text(encoding="utf-8")
    if suffix == ".jsonl":
        rows = [
            json.loads(line)
            for line in text.splitlines()
            if line.strip() and not line.startswith("#")
        ]
    elif suffix == ".json":
        loaded = json.loads(text)
        rows = loaded["cases"] if isinstance(loaded, dict) else loaded
    elif suffix == ".csv":
        rows = list(csv.DictReader(text.splitlines()))
    else:
        raise ValueError(f"unsupported dataset format: {file.name}")
    cases = [case_from_dict(row) for row in rows]
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"duplicate case id {case.id!r} in {file.name}")
        seen.add(case.id)
    return cases


@dataclass
class Observation:
    """What the system returned for one case (live, replayed or scripted)."""

    case_id: str
    http_status: int = 0
    body: dict[str, Any] | None = None
    latency_s: float = 0.0
    error: str | None = None  # transport-level failure (timeout, connection)
    turns: int = 1
    extra: dict[str, Any] = field(default_factory=dict)
