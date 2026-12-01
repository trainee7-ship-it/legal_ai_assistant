"""Closed, source-backed registry for statutory hints printed by templates."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, cast

from app.drafting.templates.base import DraftTemplateDefinition

REGISTRY_PATH = Path(__file__).resolve().parents[2] / "config" / "draft_citation_registry.json"


@lru_cache(maxsize=1)
def load_registry() -> dict[str, Any]:
    payload = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Draft citation registry must contain a JSON object.")
    return cast(dict[str, Any], payload)


def entry_for(template_id: str) -> dict[str, Any] | None:
    entry = load_registry().get("templates", {}).get(template_id)
    return cast(dict[str, Any], entry) if isinstance(entry, dict) else None


def verified_hints(template: DraftTemplateDefinition) -> tuple[list[str], list[str]]:
    """Return only hints whose complete template mapping is registry-backed."""
    if not template.applicable_sections_hint:
        return list(template.applicable_acts_hint), []
    entry = entry_for(template.draft_id)
    if not entry:
        return [], []
    registered_sections = {
        item["hint"] for item in entry.get("citations", []) if item.get("status") == "verified"
    }
    sections = [hint for hint in template.applicable_sections_hint if hint in registered_sections]
    registered_acts = set(entry.get("acts", []))
    acts = [act for act in template.applicable_acts_hint if act in registered_acts]
    return acts, sections


def audit_template_citations(template: DraftTemplateDefinition) -> list[dict[str, str]]:
    if not template.applicable_sections_hint:
        return []
    entry = entry_for(template.draft_id)
    if not entry:
        return [
            {
                "code": "citation_registry_missing",
                "detail": "Section hints have no verified registry entry.",
            }
        ]
    findings: list[dict[str, str]] = []
    registered_acts = set(entry.get("acts", []))
    actual_acts = set(template.applicable_acts_hint)
    if registered_acts != actual_acts:
        findings.append(
            {
                "code": "citation_act_mismatch",
                "detail": f"Template acts {sorted(actual_acts)} do not match registry acts {sorted(registered_acts)}.",
            }
        )
    citations = entry.get("citations", [])
    registered_hints = {item.get("hint") for item in citations}
    actual_hints = set(template.applicable_sections_hint)
    if registered_hints != actual_hints:
        findings.append(
            {
                "code": "citation_hint_mismatch",
                "detail": f"Template hints {sorted(actual_hints)} do not match registry hints {sorted(registered_hints)}.",
            }
        )
    for item in citations:
        if item.get("act") not in registered_acts:
            findings.append(
                {
                    "code": "citation_act_binding_invalid",
                    "detail": f"{item.get('hint')} is bound to undeclared Act {item.get('act')}.",
                }
            )
        if item.get("status") != "verified":
            findings.append(
                {"code": "citation_not_verified", "detail": f"{item.get('hint')} is not verified."}
            )
        source = str(item.get("source_url", ""))
        if not source.startswith("https://") or not any(
            host in source for host in ("indiacode.nic.in", "rbi.org.in")
        ):
            findings.append(
                {
                    "code": "citation_source_invalid",
                    "detail": f"{item.get('hint')} lacks an approved primary-source URL.",
                }
            )
    return findings
