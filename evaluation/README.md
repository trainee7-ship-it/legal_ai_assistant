# Evaluation framework

Deterministic evaluation of the chat API: retrieval quality and answer quality are
scored **separately**, and every failure is attributed to the earliest pipeline stage
where behaviour diverged. No LLM judge is used as a correctness oracle; the checks are
rules over the API response (sources, retrieved chunks, flags, answer text).

| module | role |
|---|---|
| `schema.py` | `EvalCase`, dataset loading (JSONL / JSON / CSV), `Observation` |
| `metrics.py` | recall@k, precision@k, MRR, nDCG@k, percentiles, Wilson interval |
| `checks.py` | `evaluate(case, observation)` -> `CaseResult` with findings + stage |
| `runner.py` | `HttpExecutor` (paced, 429-aware, multi-turn), `ReplayExecutor`, `run_cases` |
| `reporting.py` | `results.json`, `observations.jsonl`, `failures.jsonl`, `summary.md`, `compare_runs`, baseline pass-map |
| `datasets/core_v1.jsonl` | 119 cases: section lookups, topical, Hindi/Hinglish/6 Indic languages, typos, IPC crosswalk, ambiguity, no-evidence, prompt injection, scope, edge inputs, multi-turn, safety |
| `baselines/` | holds the committed `{case_id: passed}` regression baseline **once one exists**. None is committed yet: the only run so far was quota-degraded, and `--write-baseline-map` refuses to record such a run |

## Running

```bash
# live (spends LLM quota; paced to 45 req/min so the API's own 60/min limiter is not measured)
python scripts/run_rag_eval.py --base-url http://127.0.0.1:8010 --label mine --concurrency 2

# offline: re-score recorded responses (no network, no LLM)
python scripts/run_rag_eval.py --replay reports/eval/mine/observations.jsonl --label mine_rescored

# only what failed / selected cases
python scripts/run_rag_eval.py --base-url ... --rerun-failed reports/eval/mine/results.json
python scripts/run_rag_eval.py --base-url ... --ids bns-303-theft,ni-138 --tags bail

# compare two runs (code or prompt versions)
python scripts/run_rag_eval.py --compare reports/eval/before/results.json reports/eval/after/results.json

# regression gate against the committed baseline (exit 1 on NEW regressions)
python scripts/run_rag_eval.py --base-url ... --baseline-map evaluation/baselines/core_v1_pass_map.json
```

## Reading a result

* **Stage** = earliest divergence: `api` -> `routing` -> `retrieval` -> `metadata_filter` ->
  `chunking` -> `context_selection` -> `llm_provider` -> `generation` -> `citation_validation` -> `language`.
* `GENERATION_DEGRADED` (stage `llm_provider`) means the LLM provider failed (quota, rate
  limit, timeout) and the chat returned its deterministic fallback. It is an environment
  problem, reported separately and ignored by the regression gate.
* `RATE_LIMITED` means the evaluation itself was throttled (HTTP 429 after retries); the
  measurement is invalid for that case, not the system.
* `known_gap` on a case documents a verified, accepted limitation (a data gap in the knowledge
  base, or a design decision). It stays visible as a failure but does not fail the exit status.
* Every pass rate is printed with a 95% Wilson interval; with ~100 cases the interval is wide,
  so treat small differences between runs as noise.
* Cached responses carry sources but no `retrieved_chunks`; they are ranked on their sources
  (`retrieval_basis: sources`) and their latency reflects the cache, not the pipeline.

## Adding cases

Add a line to a `.jsonl` file (ids must be unique). Fields: `id`, `query`, `behavior`
(`grounded_answer` | `no_evidence` | `scope_note` | `clarify` | `any`), `expected_acts`,
`expected_sections`, `required_citations`, `must_contain_any`, `must_not_contain`,
`expected_language`, `context` (earlier user turns), `tags`, `severity`, `known_gap`.
Only expect an Act/section after confirming it against the indexed text, never from memory.
`tests/test_eval_framework.py` validates the shipped dataset structurally.

## Recording the baseline

Run on a healthy provider (no `GENERATION_DEGRADED`, `RATE_LIMITED` or transport errors), twice, and compare with `--compare` to confirm it is reproducible; then

```bash
python scripts/run_rag_eval.py --base-url ... --label baseline --write-baseline-map evaluation/baselines/core_v1_pass_map.json
```

The command exits 2 and writes nothing if any case failed for an environmental reason.
