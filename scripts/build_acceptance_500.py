"""Build 500 repeatable answer checks from existing core expectations.

119 original scenarios + 381 phrasing variants. Variants are robustness
coverage, not additional independently reviewed legal facts.
"""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.schema import load_cases


def build_cases():
    core = load_cases(ROOT / "evaluation/datasets/core_v1.jsonl")
    seeds = [
        case
        for case in core
        if case.behavior == "grounded_answer" and case.query.isascii() and not case.known_gap
    ]
    variants = [
        lambda query: "Please answer this legal question: " + query,
        lambda query: query + "\nExplain in plain language.",
        lambda query: query + "\nPlease keep the answer concise.",
        lambda query: "For a non-lawyer: " + query,
        lambda query: query + "\nPlease identify the relevant provision.",
        lambda query: "I need an explanation of the law: " + query,
    ]
    cases = list(core)
    for index, transform in enumerate(variants, 1):
        for case in seeds:
            if len(cases) == 500:
                return cases
            cases.append(
                replace(
                    case,
                    id=f"robust-{index}-{case.id}",
                    query=transform(case.query),
                    tags=(*case.tags, "phrasing_variant"),
                    notes=f"Phrasing variant of {case.id}; inherits core expectations. {case.notes}",
                )
            )
    raise ValueError("Not enough eligible seed cases for 500 checks")


if __name__ == "__main__":
    target = ROOT / "evaluation/datasets/acceptance_500.jsonl"
    cases = build_cases()
    target.write_text(
        "\n".join(json.dumps(asdict(case), ensure_ascii=False) for case in cases) + "\n",
        encoding="utf-8",
    )
    verified = load_cases(target)
    print(f"{len(verified)} cases written to {target}; 119 originals and 381 phrasing variants")
