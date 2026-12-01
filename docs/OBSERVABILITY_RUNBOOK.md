# Observability, health checks and incident response

Everything here is privacy-safe by construction: no question, answer or document
text appears in metrics, and in staging/production log lines carry only a length
and short hash for user text (`LOG_QUERY_TEXT_MODE=auto`).

## Health endpoints

| Endpoint | Meaning | Gate |
|---|---|---|
| `GET /health/live` | process is up (no dependencies) | restart if it fails |
| `GET /health/ready` | MongoDB **and** PostgreSQL **and** Redis reachable; body also reports `index_available` and `degraded_reasons` | **load-balancer gate** (503 when a datastore is down) |
| `GET /health` | full picture: components, `llm_provider`, `index` (BM25/ANN loaded + chunk counts), `provider_breakers`, `degraded_reasons` | dashboards / canary gate |

`degraded_reasons` are stable identifiers: `retrieval_index_not_loaded`,
`llm_provider_unhealthy`, `llm_provider_<name>_open|half_open`. A degraded
provider does **not** make an instance unready — it still answers from cited
source text — but it must page someone. The provider is probed at most every 30 s.

## Metrics (`GET /internal/metrics`, Prometheus text; bearer token in staging/prod)

| Signal | Metric(s) |
|---|---|
| request count / latency / errors | `http_status_<code>`, `http_request_duration_seconds{method,route}` (route *template*, ≤200 series), `http_unhandled_errors` |
| cache hit / miss / rejection | `response_cache_hit`, `response_cache_miss`, `response_cache_rejected[_<reason>]` |
| **wrong-source prevention** | `cross_statute_cache_rejection`, `response_cache_rejected_source_status`, `citation_validation_failure`, `answer_quality_gate_rejected` |
| retrieval | `retrieval_zero_results`, `retrieval_cache_hit/miss`, `schedule_form_route_hit/miss`, `schedule_form_invalid_identifier` |
| refusals | `chat_answer_refused_or_ungrounded` |
| provider | `llm_error_<kind>`, `llm_rate_limited`, `llm_retries`, `llm_provider_skipped_cooldown`, `llm_provider_failed_over`, `llm_all_providers_failed`, `llm_served_by_fallback_provider`, `llm_request_duration_seconds{provider,outcome}`, gauge `llm_breaker_state_<provider>` |
| fallback | `chat_extractive_fallback`, `chat_extractive_fallback_<kind>` |
| KB / index | gauge `kb_generation`, `kb_generation_bumps`, `index_bm25_chunks`, `index_ann_chunks`, `index_loaded`, `kb_indexing_queue_depth` |
| abuse | `rate_limited_expensive`, `request_rejected_body_too_large` |

Alert rules: `docker/observability/alerts.yml` (20 rules; the new ones are in the
`legal-ai-wrong-source-prevention`, `-provider-degradation`, `-abuse-and-limits` groups).
Scrape config needs the bearer token (`docker/observability/prometheus.yml`).

## Triage guide

### cross-statute-cache-rejection
`increase(cross_statute_cache_rejection)>0`. Users were not affected (entry refused).
Find the entry: logs `response_cache_entry_rejected reason=…` (`foreign_statute:*`, `scope_mismatch`).
If it recurs, flush the answer cache (`POST /admin/cache/flush`) and open a bug with the question scope
(statute codes), not the question text.

### cached-answer-cited-inactive-source
Expected for ~minutes after archiving/superseding a document if generation was not bumped;
otherwise run `python -c "…response_cache.bump_generation()"`. Confirm the archive script ran (it bumps).

### citation-validation-failures
Model answers cite sections not in retrieval. Check provider/model change, prompt change,
KB regression. Run `scripts/golden_set_runner.py`; compare with last green report.

### zero-result-retrieval-spike
Index/KB problem or a new topic nobody ingested. Check `/health` → `index`, KB generation
history, `GET /health/index-drift` (admin), `scripts/reconcile_indexes.py`.

### retrieval-index-not-loaded
After a restart BM25/ANN load from disk caches. If `index_loaded` stays 0 >5 min: check
`storage/bm25_index`, `storage/local_ann_index` (see memory note on stray test chunks: dimension
mismatch in `meta.pkl` → rebuild with `scripts/ann_maintenance.py`).

### llm provider degradation
`llm_rate_limited`, `llm_breaker_state_*==2`: provider throttling — see `docs/LLM_RESILIENCE.md`.
Answers continue as cited extractive text. Check quota; raise `LLM_TIMEOUT`; add a fallback provider
with its own quota. Escalate to the legal owner if degraded for >1 h (user-visible quality drop).

### API down / readiness failing / dependency down / elevated 5xx
`docs/OPERATIONS.md#api-down` … (existing runbook). Mongo/Redis/Postgres first: `/health/ready` body names which.

## Incident response (wrong or unsupported legal answer)

1. **Contain**: if a specific source is wrong → archive/supersede it (never delete) with
   `scripts/kb_*` tooling; take a backup first; this bumps the KB generation and invalidates cached answers.
   If the cause is unclear → `POST /admin/cache/flush`; if still wrong → roll back the release (canary plan).
2. **Capture** (without user text): request id (`x-request-id` header), time, route, cited `source_document`s, KB generation.
3. **Assess**: reproduce against `scripts/golden_set_runner.py`; classify (wrong statute / unsupported / citation / stale source).
4. **Notify** the legal owner for any wrong-statute or unsupported answer that reached a user.
5. **Fix forward** with a regression test (golden-set case) before closing.

## Cardinality and privacy guarantees (tested)

`tests/test_request_metrics_cardinality.py`, `tests/test_runtime_observability.py`,
`tests/test_production_security_posture.py` (redaction): metric names derive only from route templates, provider
names, fixed component names and the closed set of error kinds; secrets and user text are scrubbed from logs.
