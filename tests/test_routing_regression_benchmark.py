"""Gate for the routing/typo/multilingual benchmark (offline half).

The numbers come from `app.evaluation.routing_regression`; this file only sets the
floor. Live source-relevance and latency are measured with
`python -m app.evaluation.routing_regression --live` against a running backend.
"""

import pytest

from app.evaluation.routing_regression import BENCHMARK, evaluate_routing, load_cases


@pytest.fixture(scope="module")
def report():
    return evaluate_routing()


def test_benchmark_covers_every_category_and_many_languages():
    cases = load_cases()
    assert {"correct", "typo", "mixed_script", "ambiguous", "casual", "pair"} <= {
        c["category"] for c in cases
    }
    assert len({c["lang"] for c in cases}) >= 10
    assert {c["route"] for c in cases} == {"legal", "casual", "clarify"}


def test_benchmark_file_holds_no_self_reported_results():
    text = BENCHMARK.read_text(encoding="utf-8")
    assert '"accuracy"' not in text and '"results"' not in text


def test_routing_accuracy_has_no_unexplained_failures(report):
    failures = [(r.case["id"], r.route, r.case["route"]) for r in report.failures()]
    assert failures == []


def test_language_detection_accuracy_floor(report):
    assert report.accuracy("language_ok") >= 0.95


@pytest.mark.parametrize("category", ["typo", "casual", "ambiguous", "mixed_script"])
def test_every_category_routes_correctly(report, category):
    assert report.by_category()[category] == 1.0
