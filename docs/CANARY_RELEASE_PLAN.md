# Controlled canary release plan

Nothing in this document has been executed against production. Every step needs
the named owner's explicit authorisation.

Roles: **Release owner** (runs the steps), **Legal owner** (answer-quality sign-off),
**Platform owner** (infrastructure/backups), **Approver** (go/no-go at each gate).

## 0. Release identity (blocker to resolve first)

This workspace is a Git repository, but the production-readiness change set must still be reviewed and committed before building.
Tag that reviewed commit and use its short SHA as the immutable identifier:
`IMAGE_TAG=$(git rev-parse --short HEAD)` → image `legal-ai-assistant:${IMAGE_TAG}` (never `latest`).
Record the image digest in the change ticket.

## 1. Pre-deployment (T-1 day)

1. Backups: `python scripts/backup_encrypted.py backup --out …laibk` + `verify`; plain
   `scripts/backup_mongo.py` snapshot; file backup of `storage/knowledge_base`.
2. **Restore rehearsal in staging** (not on prod): `scripts/backup_restore_drill.py` → must print `"result": "PASS"`.
3. Record baseline: KB generation (`/internal/metrics` → `kb_generation`), invariants (Gazette 405/405, notification intact,
   duplicate 374 superseded/0 active), last green `golden_run.json`.
4. Production secrets present in the secret manager: `JWT_SECRET_KEY`, `SECRETS_ENCRYPTION_KEY`, `MONGODB_URI` (authenticated),
   `REDIS_URL`, `POSTGRESQL_URL`, provider keys, `METRICS_SCRAPE_TOKEN`, `API_CORS_ORIGINS` (https only), `TRUSTED_PROXY_IPS`.
   The app refuses to start otherwise (by design).
5. Legal owner decision recorded: `GENERAL_KNOWLEDGE_FALLBACK_ENABLED` (recommended **false**), provider quota sized, `LLM_TIMEOUT` ≥ 45.

## 2. Deploy sequence (canary instance; old version keeps serving)

| Step | Action | Check |
|---|---|---|
| 1 | Build + scan image from the tagged commit; `pip-audit`/image scan clean | CI green, full suite green |
| 2 | `docker compose -f docker-compose.production.yml up -d migrate` | exits 0 (no schema change in this release; idempotent) |
| 3 | Start canary API (`IMAGE_TAG=<new>`) **not yet in the load balancer** | process up |
| 4 | Cache compatibility | automatic: `answer-policy-v20` orphans every pre-release cache entry (nothing deleted). Optional belt-and-braces: `POST /admin/cache/flush` |
| 5 | **Readiness gate** | `GET /health/ready` = 200, `index_available=true`, `degraded_reasons=[]`, `/health` → provider ok |
| 6 | Metrics gate | `/internal/metrics` with bearer token = 200 and 403 without; `index_loaded 1` |
| 7 | **Golden gate on the canary instance** | `python scripts/golden_set_runner.py --base-url http://canary:8000 --repeats 3 --pace 12` → exit 0, `critical_failures=[]`, `source_status_violations={}` |
| 8 | Legal owner reviews `human_review_case_ids` answers (`docs/LEGAL_REVIEW_CHECKLIST.md`) | signed |

## 3. Traffic ramp (Approver signs each gate)

| Stage | Audience | Minimum observation | Advance when |
|---|---|---|---|
| C0 | golden runner only (0% users) | – | gate 7 passed |
| C1 | internal staff cohort / ≈1–2% | 24 h incl. a business day | no rollback trigger; ≥ 50 sampled answers reviewed |
| C2 | ≈10% | 24 h | same; p95 latency within budget |
| C3 | 50% → 100% | 24 h each | same |

## 4. Monitoring and rollback triggers

Dashboards: request rate/5xx/p95 (`http_request_duration_seconds{route="/chat"}`), cache hit/rejection,
`llm_*`, `chat_extractive_fallback`, `retrieval_zero_results`, `citation_validation_failure`, `kb_generation`, `index_*`.
Alerts: `docker/observability/alerts.yml` (see `docs/OBSERVABILITY_RUNBOOK.md`).

**Roll back immediately (any one):**
* a wrong-statute answer (e.g. BNSS content for a BNS question) reaches a user — also: any `cross_statute_cache_rejection > 0` is *investigated* (users unaffected) but not a rollback by itself;
* an answer cites a superseded/unverified/inactive source, or states something no cited source supports;
* citation/grounding failure rate above baseline ×2 for 30 min, or `citation_validation_failure` > 5 / 30 min;
* 5xx > 2% for 10 min, readiness flapping, `RetrievalIndexNotLoaded`, `AllLlmProvidersFailed` > 15 min;
* refusal rate (`chat_answer_refused_or_ungrounded` / requests) above 2× baseline, or `retrieval_zero_results` spike;
* p95 `/chat` latency > 20 s for 15 min, or memory/thread growth trend on the canary;
* any data/index inconsistency (`/health/index-drift` drifted, KB invariants changed unexpectedly).

**Legal-answer sampling:** the legal owner reviews ≥ 50 canary answers per stage (random + all refusals + all
degraded/extractive ones + every Schedule/form answer), recording wrong-statute / unsupported / citation defects.

## 5. Rollback

Application (no data change in this release):
```bash
IMAGE_TAG=<previous-sha> docker compose -f docker-compose.production.yml up -d api worker
python -c "import asyncio;from app.cache.response_cache import response_cache;asyncio.run(response_cache.bump_generation(strict=True))"
```
**The cache bump is mandatory on rollback**: the previous code is the one with the BNS/BNSS cache collision, and
its old-prefix entries become reachable again; bumping the generation moves every key to a fresh namespace.
Then confirm `/health/ready` and the golden gate against the old version's known limitations.

Data/index: this release performs **no** data or schema migration, so there is nothing to undo. If KB content was
changed *during* the canary: archive-style changes → `kb_*_archive.py --rollback <backup.json> --execute`;
anything else → restore from the pre-deploy backup into scratch, verify, then (application stopped, Approver
authorised) `restore_mongo_backup.py --allow-live-database --drop`, delete derived caches, bump generation.
**Constraints:** never reactivate the archived BNSS duplicate as part of a rollback; the restore tool needs the app
stopped; PITR/backup RPO bounds data loss.

## 6. Post-deployment validation queries (automated: `golden_set_runner.py`)

1. `BNSS commencement date` → 1 July 2024, cites S.O. 848(E).
2. `BNS commencement date` → no BNSS source/wording.
3. Then repeat 1 and 2 alternately (warm cache) → still isolated.
4. `Which court tries section 103 offences per the BNSS First Schedule?` → Court of Session, cites the First Schedule entry (×10).
5. `BNSS Form No. 12`, `Which BNSS form is the warrant of arrest?` → Form 12 / Form 3.
6. `BNSS Form 99` → refuses.
7. `GET /health` → `degraded_reasons=[]`; `/internal/metrics` → `kb_generation` unchanged by the deploy.

## 7. Observation period and approval

Total ≈ 4–5 days across C1–C3 (≥ 24 h per stage). The Approver may shorten a stage only with Legal-owner sign-off.
Go/no-go owners: Legal owner (answer quality), Platform owner (stability), Release owner (execution), Approver (final).
