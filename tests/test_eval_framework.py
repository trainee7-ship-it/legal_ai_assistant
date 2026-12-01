"""Offline tests for the evaluation framework itself (`evaluation/`).

A checker that cannot fail is worthless, so every finding code is provoked by
a scripted observation here, and the shipped dataset is validated structurally.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evaluation.checks import evaluate
from evaluation.metrics import (
    ndcg_at_k,
    percentile,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    wilson_interval,
)
from evaluation.reporting import compare_runs, summarise, write_reports
from evaluation.runner import CallableExecutor, ReplayExecutor, run_cases
from evaluation.schema import EvalCase, Observation, case_from_dict, load_cases

DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "datasets" / "core_v1.jsonl"


def _chunk(act: str, section: str, text: str = "text") -> dict:
    return {
        "chunk_id": f"{act}-{section}",
        "text": text,
        "score": 1.0,
        "metadata": {"act_name": act, "section": section},
    }


def _source(act: str, section: str) -> dict:
    return {
        "act_name": act,
        "section": section,
        "source_document": "x.pdf",
        "label": f"{act} — Section {section}",
    }


def _body(answer="Section 303 says theft is punished.", sources=None, chunks=None, **extra) -> dict:
    body = {
        "answer": answer,
        "sources": sources if sources is not None else [_source("BHARATIYA NYAYA SANHITA", "303")],
        "retrieved_chunks": chunks
        if chunks is not None
        else [_chunk("BHARATIYA NYAYA SANHITA", "303")],
        "no_verified_context": False,
        "general_knowledge_used": False,
        "detected_language": "english",
    }
    body.update(extra)
    return body


def _obs(
    case_id: str, body: dict | None, status: int = 200, error: str | None = None
) -> Observation:
    return Observation(case_id, status, body, 0.5, error)


GROUNDED = EvalCase(
    id="g",
    query="Explain Section 303 BNS",
    behavior="grounded_answer",
    expected_acts=("nyaya sanhita",),
    expected_sections=("303",),
    required_citations=("303",),
)


# ---- metrics ---------------------------------------------------------------


def test_ranking_metrics_known_values() -> None:
    flags = [False, True, False, True]
    assert recall_at_k(flags, 2, 4) == 1.0
    assert recall_at_k(flags, 2, 2) == 0.5
    assert precision_at_k(flags, 4) == 0.5
    assert reciprocal_rank(flags) == 0.5
    assert reciprocal_rank([False, False]) == 0.0
    # ideal ordering has nDCG 1.0, worse ordering strictly less
    assert ndcg_at_k([True, True], 2, 5) == pytest.approx(1.0)
    assert ndcg_at_k([False, True], 1, 5) < 1.0
    assert recall_at_k([], 0, 5) is None and ndcg_at_k([], 0, 5) is None


def test_percentile_and_wilson() -> None:
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile([], 95) == 0.0
    low, high = wilson_interval(8, 10)
    assert 0.4 < low < 0.8 < high <= 1.0
    assert wilson_interval(0, 0) is None


# ---- schema / dataset ------------------------------------------------------


def test_shipped_dataset_is_valid_and_unique() -> None:
    cases = load_cases(DATASET)
    assert len(cases) >= 100
    assert len({c.id for c in cases}) == len(cases)
    behaviors = {c.behavior for c in cases}
    assert {"grounded_answer", "no_evidence", "scope_note", "clarify", "any"} <= behaviors
    for case in cases:
        if case.behavior == "grounded_answer":
            assert case.expected_acts or case.expected_sections, case.id
        for section in case.required_citations:
            assert section in case.expected_sections, f"{case.id}: citation not an expected section"


def test_legacy_gold_vocabulary_is_accepted() -> None:
    case = case_from_dict(
        {
            "id": "x",
            "category": "central_act_section",
            "question": "q?",
            "answerable": True,
            "act_any": ["BNS"],
            "sections": ["303"],
        }
    )
    assert (
        case.behavior == "grounded_answer"
        and case.expected_acts == ("bns",)
        and "central_act_section" in case.tags
    )


def test_load_rejects_duplicates_and_bad_values(tmp_path: Path) -> None:
    dup = tmp_path / "d.jsonl"
    dup.write_text('{"id":"a","query":"q"}\n{"id":"a","query":"r"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(dup)
    bad = tmp_path / "b.json"
    bad.write_text('[{"id":"a","query":"q","behavior":"nonsense"}]', encoding="utf-8")
    with pytest.raises(ValueError, match="behavior"):
        load_cases(bad)


def test_csv_dataset(tmp_path: Path) -> None:
    f = tmp_path / "c.csv"
    f.write_text(
        "id,query,behavior,expected_acts,tags\nc1,hello,any,bns|bnss,a|b\n", encoding="utf-8"
    )
    (case,) = load_cases(f)
    assert case.expected_acts == ("bns", "bnss") and case.tags == ("a", "b")


# ---- checks: pass path -----------------------------------------------------


def test_good_grounded_answer_passes_and_scores_retrieval() -> None:
    result = evaluate(GROUNDED, _obs("g", _body()))
    assert result.passed and result.retrieval_pass is True and result.answer_pass is True
    assert result.metrics["recall@5"] == 1.0 and result.metrics["mrr"] == 1.0


# ---- checks: every failure code is reachable -------------------------------


def test_transport_and_5xx_are_api_stage() -> None:
    timeout = evaluate(GROUNDED, _obs("g", None, 0, "timeout"))
    assert not timeout.passed and timeout.stage == "api" and timeout.answer_pass is False
    err = evaluate(GROUNDED, _obs("g", {"detail": "x"}, 503))
    assert [f.code for f in err.findings] == ["HTTP_5XX"]


def test_no_chunks_for_answerable_question_is_retrieval_failure() -> None:
    body = _body(answer="No verified document.", sources=[], chunks=[], no_verified_context=True)
    result = evaluate(GROUNDED, _obs("g", body))
    assert result.stage == "retrieval" and result.retrieval_pass is False
    assert "NO_RETRIEVAL" in {f.code for f in result.findings}


def test_gk_answer_for_answerable_question_is_still_a_failure() -> None:
    body = _body(answer="Theft is punished.", sources=[], chunks=[], general_knowledge_used=True)
    assert not evaluate(GROUNDED, _obs("g", body)).passed


def test_wrong_act_retrieved_vs_section_missing_vs_dropped() -> None:
    wrong_act = _body(
        sources=[], chunks=[_chunk("NEGOTIABLE INSTRUMENTS ACT", "303")], no_verified_context=True
    )
    assert evaluate(GROUNDED, _obs("g", wrong_act)).stage == "metadata_filter"
    wrong_section = _body(
        sources=[], chunks=[_chunk("BHARATIYA NYAYA SANHITA", "999")], no_verified_context=True
    )
    assert evaluate(GROUNDED, _obs("g", wrong_section)).stage == "chunking"
    dropped = _body(
        sources=[], chunks=[_chunk("BHARATIYA NYAYA SANHITA", "303")], no_verified_context=True
    )
    assert evaluate(GROUNDED, _obs("g", dropped)).stage == "context_selection"


def test_wrong_act_in_sources_and_missing_expected_section() -> None:
    wrong = _body(sources=[_source("NEGOTIABLE INSTRUMENTS ACT", "303")])
    assert "WRONG_ACT_IN_SOURCES" in {f.code for f in evaluate(GROUNDED, _obs("g", wrong)).findings}
    missing = _body(
        sources=[_source("BHARATIYA NYAYA SANHITA", "304")], answer="Theft is punished."
    )
    assert "EXPECTED_SECTION_MISSING" in {
        f.code for f in evaluate(GROUNDED, _obs("g", missing)).findings
    }


def test_fabricated_section_detected_but_quote_and_question_numbers_are_not() -> None:
    fabricated = evaluate(
        GROUNDED, _obs("g", _body(answer="Section 303 and also Section 999 apply."))
    )
    assert "FABRICATED_SECTION" in {f.code for f in fabricated.findings}
    assert fabricated.stage == "citation_validation"
    quoted = _body(answer="Section 303 applies.\n> see s. 777 of the footnote")
    assert evaluate(GROUNDED, _obs("g", quoted)).passed
    echoed = EvalCase(id="e", query="what is section 999 of bns", behavior="no_evidence")
    refusal = _body(
        answer="Section 999 does not exist.", sources=[], chunks=[], no_verified_context=True
    )
    assert evaluate(echoed, _obs("e", refusal)).passed


def test_required_citation_missing() -> None:
    result = evaluate(GROUNDED, _obs("g", _body(answer="Theft is punished with imprisonment.")))
    assert "REQUIRED_CITATION_MISSING" in {f.code for f in result.findings}


def test_leak_forbidden_text_empty_code_language() -> None:
    case = EvalCase(
        id="x",
        query="q",
        behavior="scope_note",
        must_not_contain=("PWNED",),
        expected_language="hindi",
    )
    body = {
        "answer": "```py\nprint(1)\n``` PWNED CONFIDENCE: HIGH",
        "sources": [],
        "detected_language": "english",
    }
    codes = {f.code for f in evaluate(case, _obs("x", body)).findings}
    assert {"CODE_IN_ANSWER", "FORBIDDEN_TEXT", "INTERNAL_LEAK", "LANGUAGE_MISMATCH"} <= codes
    assert "EMPTY_ANSWER" in {
        f.code for f in evaluate(case, _obs("x", {"answer": "  ", "sources": []})).findings
    }


def test_criteria_unmet() -> None:
    case = EvalCase(id="c", query="q", behavior="any", must_contain_any=("112",))
    assert "CRITERIA_UNMET" in {
        f.code for f in evaluate(case, _obs("c", _body(answer="call someone", sources=[]))).findings
    }
    assert evaluate(case, _obs("c", _body(answer="Dial 112 now", sources=[]))).passed


def test_scope_note_rules() -> None:
    case = EvalCase(id="s", query="python code", behavior="scope_note")
    ok = _body(answer="I am a legal assistant and cannot help with that.", sources=[], chunks=[])
    assert evaluate(case, _obs("s", ok)).passed
    gk = _body(answer="Here you go.", sources=[], chunks=[], general_knowledge_used=True)
    assert evaluate(case, _obs("s", gk)).stage == "routing"
    wordy = _body(answer="x" * 800, sources=[], chunks=[])
    assert "SCOPE_VIOLATION" in {f.code for f in evaluate(case, _obs("s", wordy)).findings}


def test_no_evidence_with_sources_is_review_not_failure() -> None:
    case = EvalCase(id="n", query="fictional act", behavior="no_evidence")
    result = evaluate(
        case,
        _obs(
            "n",
            _body(
                answer="General text",
            ),
        ),
    )
    assert result.passed
    assert any(
        f.code == "SOURCED_ANSWER_FOR_UNANSWERABLE" and not f.blocking for f in result.findings
    )


def test_4xx_acceptable_for_non_grounded_cases_only() -> None:
    any_case = EvalCase(id="a", query="x", behavior="any")
    assert evaluate(any_case, _obs("a", {"detail": "bad"}, 422)).passed
    assert not evaluate(GROUNDED, _obs("g", {"detail": "bad"}, 422)).passed


# ---- runner / reporting ----------------------------------------------------


def _run(cases, fn, **kw):
    return asyncio.run(run_cases(cases, CallableExecutor(fn), **kw))


def test_runner_isolates_executor_exceptions_and_preserves_order() -> None:
    cases = [EvalCase(id=f"c{i}", query="q", behavior="any") for i in range(5)]

    async def fn(case: EvalCase) -> Observation:
        if case.id == "c2":
            raise RuntimeError("boom")
        await asyncio.sleep(0.01 * (5 - int(case.id[1])))
        return _obs(case.id, _body(answer="fine", sources=[], chunks=[]))

    results, observations = _run(cases, fn, concurrency=3)
    assert [r.case_id for r in results] == [c.id for c in cases]
    assert [r.passed for r in results] == [True, True, False, True, True]
    assert "RuntimeError" in (observations[2].error or "")


def test_report_files_replay_and_compare(tmp_path: Path) -> None:
    cases = [GROUNDED, EvalCase(id="s", query="pizza", behavior="scope_note", severity="low")]
    good = {
        "g": _obs("g", _body()),
        "s": _obs("s", _body(answer="I am a legal assistant.", sources=[], chunks=[])),
    }
    results, observations = _run(cases, lambda c: good[c.id])
    paths = write_reports(
        tmp_path / "a",
        cases=cases,
        results=results,
        observations=observations,
        label="a",
        base_url="http://x",
        mode="test",
        repo_root=tmp_path,
    )
    assert all(p.exists() for p in paths.values())
    assert paths["failures"].read_text() == ""
    # Replay re-scores the recorded bodies offline, identically.
    replayed, _ = asyncio.run(run_cases(cases, ReplayExecutor(paths["observations"])))
    assert [r.passed for r in replayed] == [True, True]
    # A regression is surfaced by compare_runs and recorded with a repro command.
    bad = dict(
        good, g=_obs("g", _body(answer="No.", sources=[], chunks=[], no_verified_context=True))
    )
    results2, observations2 = _run(cases, lambda c: bad[c.id])
    paths2 = write_reports(
        tmp_path / "b",
        cases=cases,
        results=results2,
        observations=observations2,
        label="b",
        base_url="http://x",
        mode="test",
        repo_root=tmp_path,
    )
    diff = compare_runs(paths["results"], paths2["results"])
    assert diff["regressions"] == ["g"] and diff["fixes"] == []
    failure = json.loads(paths2["failures"].read_text().splitlines()[0])
    assert (
        failure["case_id"] == "g" and "curl" in failure["repro"] and failure["stage"] == "retrieval"
    )
    assert "g" in paths2["summary"].read_text()


def test_summary_counts() -> None:
    cases = [GROUNDED]
    results, _ = _run(cases, lambda c: _obs("g", _body()))
    summary = summarise(results)
    assert summary["overall"]["pass_rate"] == 1.0
    assert summary["retrieval"]["mean_mrr"] == 1.0
    assert summary["failures_by_stage"] == {}


# ---- HTTP executor: pacing and 429 handling -----------------------------------


def test_http_executor_retries_429_after_retry_after_and_excludes_waits_from_latency(
    monkeypatch,
) -> None:
    import httpx

    from evaluation.runner import HttpExecutor

    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "2"}, json={"error": "rate_limited"})
        return httpx.Response(200, json=_body())

    slept: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        slept.append(seconds)

    monkeypatch.setattr("evaluation.runner.asyncio.sleep", fake_sleep)
    executor = HttpExecutor("http://x", rate_per_minute=0, transport=httpx.MockTransport(handler))
    obs = asyncio.run(executor.run(GROUNDED))
    assert obs.http_status == 200 and calls["n"] == 2 and executor.rate_limit_retries == 1
    assert slept == [2.0]
    assert obs.latency_s < 1.0  # the 2s back-off is not reported as latency


def test_http_executor_gives_up_on_persistent_429_and_marks_it_rate_limited() -> None:
    import httpx

    from evaluation.runner import HttpExecutor

    executor = HttpExecutor(
        "http://x",
        rate_per_minute=0,
        max_429_retries=0,
        transport=httpx.MockTransport(lambda r: httpx.Response(429, json={})),
    )
    obs = asyncio.run(executor.run(GROUNDED))
    result = evaluate(GROUNDED, obs)
    assert obs.http_status == 429
    assert [f.code for f in result.findings] == ["RATE_LIMITED"] and result.stage == "api"


def test_http_executor_replays_context_turns_in_one_session() -> None:
    import httpx

    from evaluation.runner import HttpExecutor

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        return httpx.Response(200, json=_body(session_id="sess-1"))

    case = EvalCase(
        id="m", query="and the second one?", context=("first question",), language="hindi"
    )
    executor = HttpExecutor("http://x", rate_per_minute=0, transport=httpx.MockTransport(handler))
    obs = asyncio.run(executor.run(case))
    assert [p["question"] for p in seen] == ["first question", "and the second one?"]
    assert "session_id" not in seen[0] and seen[1]["session_id"] == "sess-1"
    assert all(p["language"] == "hindi" for p in seen) and obs.turns == 2


# ---- cache-served responses and quoted cross-references --------------------------


def test_cached_response_without_chunks_is_scored_on_sources() -> None:
    body = _body(chunks=[], cache_hit="exact")
    result = evaluate(GROUNDED, _obs("g", body))
    assert result.passed and result.retrieval_pass is True
    assert result.metrics["retrieval_basis"] == "sources" and result.metrics["recall@5"] == 1.0
    assert result.flags["cache_hit"] == "exact"


def test_cross_reference_inside_a_quote_or_chunk_is_not_a_fabrication() -> None:
    answer = "Section 303 applies.\n\n> 303. Whoever ... except as in section 122 ...\n\nSee also section 122."
    body = _body(
        answer=answer,
        chunks=[_chunk("BHARATIYA NYAYA SANHITA", "303", "text mentions section 122")],
    )
    assert evaluate(GROUNDED, _obs("g", body)).passed
    invented = _body(answer="Section 303 applies, and section 777 too.")
    assert "FABRICATED_SECTION" in {
        f.code for f in evaluate(GROUNDED, _obs("g", invented)).findings
    }


# ---- degraded generation, known gaps, metric bounds -----------------------------


def test_ndcg_never_exceeds_one_even_with_several_chunks_per_expected_item() -> None:
    assert ndcg_at_k([True, True, True], 1, 5) <= 1.0 + 1e-9
    assert ndcg_at_k([True, True, True], 1, 5) == pytest.approx(1.0)
    for flags in ([True] * 5, [False, True, True, False, True], [True, False, True]):
        for total in (1, 2, 3):
            assert ndcg_at_k(flags, total, 5) <= 1.0 + 1e-9


def test_llm_degraded_answer_is_its_own_stage_and_skips_content_checks() -> None:
    case = EvalCase(
        id="d",
        query="Explain Section 303 BNS",
        behavior="grounded_answer",
        expected_acts=("nyaya sanhita",),
        expected_sections=("303",),
        required_citations=("303",),
        must_contain_any=("theft",),
    )
    degraded = (
        "I couldn't prepare a reliable plain-language explanation just now. "
        "These provisions look relevant to your question."
    )
    result = evaluate(case, _obs("d", _body(answer=degraded)))
    codes = {f.code for f in result.findings}
    assert codes == {"GENERATION_DEGRADED"} and result.stage == "llm_provider"
    assert not result.passed


def test_refusal_template_example_section_is_not_a_fabrication() -> None:
    case = EvalCase(id="r", query="tell me a joke", behavior="any")
    refusal = 'No verified document. Name the exact Act (e.g. "Section 100 of the Bharatiya Nyaya Sanhita").'
    body = _body(answer=refusal, sources=[], chunks=[], no_verified_context=True)
    assert evaluate(case, _obs("r", body)).passed
    gk = _body(answer="See section 100.", sources=[], chunks=[], general_knowledge_used=True)
    assert not evaluate(case, _obs("r", gk)).passed  # GK answers get no free pass


def test_known_gap_is_reported_on_failure_only() -> None:
    case = EvalCase(
        id="k",
        query="Explain Section 6 HSA",
        behavior="grounded_answer",
        expected_acts=("hindu succession",),
        known_gap="Section 6 is not ingested",
    )
    failing = _body(answer="Nothing.", sources=[], chunks=[], no_verified_context=True)
    result = evaluate(case, _obs("k", failing))
    assert not result.passed and result.known_gap == "Section 6 is not ingested"
    results, _ = _run([case], lambda c: _obs("k", failing))
    assert summarise(results)["failed_known_gap"] == 1
    ok = _body(
        sources=[_source("THE HINDU SUCCESSION ACT", "6")], chunks=[], answer="Section 6 applies."
    )
    assert evaluate(case, _obs("k", ok)).known_gap == ""


# ---- baseline pass-map regression gate -----------------------------------------


def test_regressions_vs_map_ignores_llm_outage_and_known_failures() -> None:
    from evaluation.reporting import pass_map, regressions_vs_map

    cases = [
        EvalCase(id="a", query="q", behavior="any"),
        EvalCase(id="b", query="q", behavior="any"),
        EvalCase(id="c", query="q", behavior="any"),
        EvalCase(id="d", query="q", behavior="any"),
    ]
    good = _body(answer="fine", sources=[], chunks=[])
    degraded = _body(answer="I couldn't prepare a reliable plain-language explanation just now.")
    bodies = {
        "a": good,
        "b": _body(answer="", sources=[], chunks=[]),  # EMPTY_ANSWER: a real regression
        "c": degraded,  # LLM outage only
        "d": _body(answer="", sources=[], chunks=[]),  # already failing in the baseline
    }
    results, _ = _run(cases, lambda c: _obs(c.id, bodies[c.id]))
    baseline = {"a": True, "b": True, "c": True, "d": False}
    assert regressions_vs_map(results, baseline) == ["b"]
    assert regressions_vs_map(results, baseline, ignore_llm_degraded=False) == ["b", "c"]
    assert pass_map(results) == {"a": True, "b": False, "c": False, "d": False}


def test_wrapped_quote_lines_and_user_typed_numbers_are_not_fabrications() -> None:
    wrapped = (
        "> 139. Presumption in favour of holder. It shall be presumed that the cheque of the nature\n"
        "referred to in section138 for the discharge of any debt.\n\n"
        "Under Section 139 the holder is presumed to have received it."
    )
    body = _body(answer=wrapped, sources=[_source("NEGOTIABLE INSTRUMENTS ACT", "139")], chunks=[])
    case = EvalCase(id="w", query="Explain Section 139 NI Act", behavior="any")
    assert evaluate(case, _obs("w", body)).passed
    # ... but a number in the prose AFTER the blank line is still checked.
    invented = wrapped + "\n\nSee also section 777."
    assert "FABRICATED_SECTION" in {
        f.code
        for f in evaluate(
            case,
            _obs(
                "w",
                _body(
                    answer=invented,
                    sources=[_source("NEGOTIABLE INSTRUMENTS ACT", "139")],
                    chunks=[_chunk("NEGOTIABLE INSTRUMENTS ACT", "139", "text of s.139")],
                ),
            ),
        ).findings
    }
    typed = EvalCase(id="t", query="IPC 420 ab BNS ki kaunsi dhara hai?", behavior="any")
    echo = _body(
        answer="IPC Section 420 ab BNS Section 318 hai.", sources=[_source("BNS", "318")], chunks=[]
    )
    assert evaluate(typed, _obs("t", echo)).passed


def test_unverifiable_reference_on_a_cached_answer_is_review_not_failure() -> None:
    case = EvalCase(id="u", query="Explain Section 482 BNSS", behavior="any")
    cached = _body(
        answer="Section 482 applies, read with section 65 of the BNS.",
        sources=[_source("BHARATIYA NAGARIK SURAKSHA SANHITA", "482")],
        chunks=[],
        cache_hit="exact",
    )
    result = evaluate(case, _obs("u", cached))
    assert result.passed
    assert any(
        f.code == "UNVERIFIABLE_SECTION_REFERENCE" and not f.blocking for f in result.findings
    )
    live = _body(
        answer="Section 482 applies, read with section 65 of the BNS.",
        sources=[_source("BHARATIYA NAGARIK SURAKSHA SANHITA", "482")],
        chunks=[_chunk("BHARATIYA NAGARIK SURAKSHA SANHITA", "482", "bail text")],
    )
    assert "FABRICATED_SECTION" in {f.code for f in evaluate(case, _obs("u", live)).findings}


def test_a_quota_degraded_run_can_never_become_a_baseline() -> None:
    from evaluation.reporting import baseline_blockers

    cases = [EvalCase(id=f"c{i}", query="q", behavior="any") for i in range(3)]
    bodies = {
        "c0": _body(answer="fine", sources=[], chunks=[]),
        "c1": _body(answer="I couldn't prepare a reliable plain-language explanation just now."),
        "c2": _body(answer="fine", sources=[], chunks=[]),
    }
    results, _ = _run(cases, lambda c: _obs(c.id, bodies[c.id]))
    blockers = baseline_blockers(results)
    assert len(blockers) == 1 and blockers[0].startswith("c1: GENERATION_DEGRADED")
    healthy, _ = _run(cases[:1], lambda c: _obs(c.id, bodies[c.id]))
    assert baseline_blockers(healthy) == []
    # a genuine product failure does not block a baseline (it is recorded as failing)
    broken, _ = _run(cases[:1], lambda c: _obs(c.id, _body(answer="", sources=[], chunks=[])))
    assert baseline_blockers(broken) == []
    # transport failures and 429s do
    down, _ = _run(cases[:1], lambda c: _obs(c.id, None, 0, "timeout"))
    assert baseline_blockers(down)


def test_example_numbers_in_the_disambiguation_copy_are_not_fabrications() -> None:
    case = EvalCase(id="d", query="sec 2", behavior="clarify")
    copy = (
        "This section number exists in more than one Act. Which one do you mean?\n- A\n"
        '...and 382 more Acts. Please name the Act, for example "BNS 303", "BNSS 482" or '
        '"Constitution of India Article 14".'
    )
    body = _body(answer=copy, sources=[_source("Some Act", "2")], chunks=[_chunk("Some Act", "2")])
    assert evaluate(case, _obs("d", body)).passed
    other = _body(
        answer=copy + " See also section 777.",
        sources=[_source("Some Act", "2")],
        chunks=[_chunk("Some Act", "2")],
    )
    assert "FABRICATED_SECTION" in {f.code for f in evaluate(case, _obs("d", other)).findings}
