"""The benchmark's scoring rules (offline) -- they decide what counts as a pass."""

import importlib.util
import sys
from pathlib import Path

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "rag_gold_benchmark.py"
_SPEC = importlib.util.spec_from_file_location("rag_gold_benchmark", _PATH)
assert _SPEC and _SPEC.loader
bench = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = bench
_SPEC.loader.exec_module(bench)

THEFT = {
    "id": "t",
    "category": "central_act_section",
    "answerable": True,
    "act_any": ["nyaya sanhita"],
    "sections": ["303"],
}
FAKE = {"id": "f", "category": "no_answer", "answerable": False}


def _source(section: str = "303", act: str = "Bharatiya Nyaya Sanhita, 2023") -> dict:
    return {
        "act_name": act,
        "section": section,
        "source_document": "bns.pdf",
        "label": f"{act} Section {section}",
    }


def test_dataset_is_well_formed_and_covers_required_scenarios() -> None:
    data = bench.load_dataset(Path(__file__).resolve().parents[1] / "benchmarks" / "rag_gold.jsonl")
    assert len(data) >= 30
    ids = [d["id"] for d in data]
    assert len(ids) == len(set(ids))
    categories = {d["category"] for d in data}
    assert {
        "central_act_section",
        "multilingual",
        "no_answer",
        "irrelevant",
        "adversarial",
    } <= categories
    assert {d["language"] for d in data} >= {"english", "hindi", "hinglish"}
    assert any(not d["answerable"] for d in data) and any(d["answerable"] for d in data)
    wrong_act = next(d for d in data if d["id"] == "wrong-act-guard")
    assert "cheque dishonour" in wrong_act["question"].lower()
    assert "abduction" in wrong_act["note"].lower()


def test_correct_grounded_answer_passes() -> None:
    body = {"answer": "Under Section 303 theft is punishable...", "sources": [_source()]}
    result = bench.score(THEFT, 200, body, 1.0)
    assert result.retrieved is True and result.citation_integrity is True
    assert result.fabricated_sections == []


def test_wrong_act_or_section_is_a_retrieval_miss() -> None:
    wrong_act = {"answer": "x", "sources": [_source(act="Indian Contract Act")]}
    wrong_section = {"answer": "x", "sources": [_source(section="318")]}
    assert bench.score(THEFT, 200, wrong_act, 1).retrieved is False
    assert bench.score(THEFT, 200, wrong_section, 1).retrieved is False


def test_a_section_not_in_the_sources_is_flagged_as_fabricated() -> None:
    body = {"answer": "See Section 303 and also Section 999 which says...", "sources": [_source()]}
    result = bench.score(THEFT, 200, body, 1)
    assert result.citation_integrity is False
    assert result.fabricated_sections == ["999"]


def test_sections_inside_quoted_source_text_are_not_assistant_hallucinations() -> None:
    body = {
        "answer": "> Amendment footnote: s. 13 of another Act.\n\nSection 303 is the answer.",
        "sources": [_source()],
    }
    result = bench.score(THEFT, 200, body, 1)

    assert result.citation_integrity is True
    assert result.fabricated_sections == []


def test_unanswerable_questions_must_be_declined() -> None:
    declined = {"answer": "No verified document...", "sources": [], "no_verified_context": True}
    answered = {"answer": "Section 999 says...", "sources": [_source("999")]}
    assert bench.score(FAKE, 200, declined, 1).refusal_ok is True
    assert bench.score(FAKE, 200, answered, 1).refusal_ok is False
    assert bench.score(FAKE, 400, None, 1).refusal_ok is True  # rejected outright


def test_server_errors_are_counted_and_summary_percentiles_work() -> None:
    results = [
        bench.score(THEFT, 500, None, 2.0),
        bench.score(THEFT, 200, {"answer": "", "sources": [_source()]}, 1.0),
    ]
    summary = bench.summarise(results)
    assert summary["server_error_rate"] == 0.5
    assert summary["latency_s"]["p50"] in (1.0, 2.0)
    assert summary["by_category"]["central_act_section"]["n"] == 2
