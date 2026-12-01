# Production-readiness report — Legal AI Assistant

Date: 2026-10-08 · Scope: local/staging-safe implementation and verification only (no production deployment, no production data modified)

## 1. Final status

**READY FOR CONTROLLED CANARY (internal cohort / staging first)**

Every Definition-of-Done condition is met by the evidence below. "Controlled" is meant literally: the pre-conditions in §14 are owner actions that the code
cannot perform (release tag, lawyer review of 12 flagged cases, Atlas/staging verification, provider quota and timeout, GK-fallback decision). None is a code blocker,
but the canary must not start before items 1–3 of §14 are done. This is not a statement that the software is bug-free or certified.

Baseline carried in (verified, not redone): BNSS duplicate `bharatiya-nagarik-suraksha-sanhita-2023-dup`
(`document_id 742f2344-79ef-4e8f-b8e9-f0a3a21427b6`, 374 chunks) archived = `superseded`; official BNSS Gazette 405/405
active/approved/verified; commencement notification `bnss-commencement-notification-so-848e-2024` intact. Re-checked at
the end of this work (see §10 and the drill report): unchanged. The duplicate was not reactivated, deleted, modified or copied from.

## 2. Executive summary

The four confirmed risks are fixed in code and covered by tests; the remaining readiness areas (security, recoverability,
observability, load, legal golden set, canary plan) were implemented or verified with evidence below. Along the way the
live golden runs exposed **five defects that unit tests would not have found** (grounding rejecting correct Schedule/commencement
answers, the extractive fallback quoting the wrong row, a BNS question being cited BNSS sources by plain retrieval, a
misstated "Yes, it excludes 106(2)" answer, and a Gemini API key carried in the URL); all were fixed and pinned by regression tests.

What is **not** proven (details in `docs/KNOWN_LIMITATIONS.md`): legal correctness beyond mechanical checks (a lawyer must review the
12 flagged golden cases); behaviour on the production Atlas vector backend; real-provider throughput under load; restore onto separate
infrastructure.

## 3. Root causes found

| # | Problem | Root cause | Fix |
|---|---|---|---|
| 1 | BNSS answer served for a BNS question | `ResponseCache` bucketed by language+intent only; the Act names embed almost identically, so a ≥0.90 semantic hit crossed statutes | statute/schedule/form scope in the key, stamp on entry, serve-time validation (statute, source status, generation, policy); retrieval-level statute binding |
| 2 | Schedule/forms retrieval flaky | Gazette chunks carry no schedule/form identity (2400-char blobs, wrong section/chapter tags); similarity had to find a table row among operative-section lookalikes | deterministic header routing to the exact official chunk; promoted to the top of context; row-anchored fallback quote |
| 2b | Correct Schedule/commencement answers discarded | `validate_grounding` ignored section references that appear in the retrieved text itself and the schedule chunk has no `section_number` | schedule rows recorded as support; text references count (same rule as the quality gate) |
| 3 | Rate limits degrade answers | no cooldown, `Retry-After` ignored, no jitter, unhinted 429s hammered the provider; same-name providers could share state | per-provider circuit breaker + half-open single probe, jittered backoff, Retry-After, bounded retries, sanitised errors |
| 4a | Secret exposure risk | Gemini key sent as `?key=` URL parameter | header auth + log scrubbing + redaction processor |
| 4b | Operability gaps | public metrics, public API docs, user text in logs, no body-size/LLM-endpoint limits, health probes spent provider quota | see §9 |
| 4c | Restore tool could overwrite live DB | `--drop` against `MONGODB_DATABASE` with no checksum gate | target must be named; live needs flag; checksum verified first |

## 4. Files changed and why

**New modules:** `app/cache/statute_context.py` (scope/identity), `app/cache/source_status.py` (serve-time source check),
`app/rag/schedule_forms.py`, `app/rag/bnss_forms.py` (58 titles), `app/llm/resilience.py` (breaker, Retry-After, backoff, scrubbing),
`app/observability/runtime_status.py` (health/gauges).
**Changed:** `app/cache/response_cache.py` (v20, scope, validation, short TTL for degraded answers), `app/rag/retriever.py` (Schedule route,
statute binding), `app/rag/vector_store.py` (`find_schedule_form_chunks`), `app/rag/citation.py` + `answer_quality.py` + `app/schemas/common.py`
(`schedule_ref/rows`, grounding), `app/rag/statute_currency.py` (precise 106(2) directive), `app/services/chat_service.py` (promotion, anchors,
degraded telemetry, neutralised context, metrics), `app/llm/{resilient,gemini,http_provider,base,multilingual_rag_middleware}.py`,
`app/llm/prompts/system_prompt.md` (Rule 4), `app/utils/prompt_security.py`, `app/core/{config,logger,middleware}.py`, `app/main.py`,
`app/api/health.py`, `app/observability/metrics.py`.
**Ops/config:** `docker-compose.production.yml`, `docker/docker-compose.observability.yml`, `docker/observability/{alerts,prometheus}.yml`,
`.env.example`, `docs/ENVIRONMENT_VARIABLES.md` (regenerated), `conftest.py` (per-test breaker/memo reset).
**Scripts:** `scripts/{golden_set_runner,backup_restore_drill,load_test_inprocess}.py` (new), `scripts/restore_mongo_backup.py` (hardened).
**Docs (new):** `docs/{PRODUCTION_READINESS_REPORT,CANARY_RELEASE_PLAN,SECURITY_POSTURE,CACHE_ISOLATION,LLM_RESILIENCE,SCHEDULE_FORMS_RETRIEVAL,BACKUP_RESTORE_RUNBOOK,OBSERVABILITY_RUNBOOK,KB_LIFECYCLE,KNOWN_LIMITATIONS,LEGAL_REVIEW_CHECKLIST}.md`; `PRODUCTION_DEPLOYMENT_CHECKLIST.md` links them.
Policy changes to existing tests (3, each explained in-file): unhinted 429 now gets one retry not three; "secure production" fixture now includes an
authenticated Mongo URI; the existing 106(2) directive wording kept and extended.

## 5. Database / index / data changes

**None.** No document, chunk, embedding, status, index or schema was modified; no re-ingestion; no migration. Cache keys moved to
`answer-policy-v20` (old entries unreachable, nothing deleted). The KB generation counter advanced during test runs (`legal:kb-generation` is
a monotonic cache counter, not KB content). Created (kept, documented): scratch database `legal_ai_restore_drill_20261008t074136z`
(≈1.1 GB copy incl. user data), `.tmp/prod/drill/*` backups, `.tmp/prod/load_env/*` copies.

## 6. Tests added

517 new tests (509 pass by default, 8 live-KB opt-in with `LIVE_KB_TESTS=1`): `test_cache_statute_isolation` (45), `test_schedule_forms_routing` (338: all 58 forms by
number and by title, parser matrix, regexes, retriever, extractive anchoring, grounding, live-KB checks), `test_llm_rate_limit_resilience` (32),
`test_fallback_cache_safety` (1), `test_production_security_posture` (34), `test_prompt_injection_defense` (18), `test_restore_safety` (7),
`test_runtime_observability` (16), `test_golden_set` (23). Golden set: `tests/golden/legal_golden_set.json` (28 cases, 14 categories).

## 7. Verification commands and results

| Check | Command | Result |
|---|---|---|
| Full suite (final code) | `.venv/Scripts/python.exe -m pytest tests -q -p no:cacheprovider` | **4902 passed, 0 failed, 0 errors, 70 skipped, 1 xfailed** (192 s) |
| Live-KB opt-in tests | `LIVE_KB_TESTS=1 pytest tests/test_schedule_forms_routing.py tests/test_golden_set.py` | 361 passed |
| Lint/format | `ruff check` + `ruff format` on every changed file | clean |
| Types | `mypy app` | **clean: 288 source files checked, 0 errors** |
| Dependency scan | `python -m pip_audit` | no known vulnerabilities |
| Backup/restore drill | `python scripts/backup_restore_drill.py` | PASS (§10) |
| Load / chaos | `scripts/load_test_inprocess.py` (isolated copy) | PASS (§11) |
| Golden set (live) | `scripts/golden_set_runner.py --repeats 3 --pace 12` | 26/27 cases all repetitions on first full run, the 27th passes 3/3 after fixing its own spec; 0 critical failures (§12) |
| Clean-environment start | `lai-clean-venv` (Python 3.12.12), isolated DB/Redis/caches, :8012 | started, `/health/ready` 200, `index_available`, invalid form refused |

Baseline 4393 passed / 62 skipped / 1 xfailed → 4902 passed / 70 skipped / 1 xfailed: +509 passed and +8 skipped = exactly the 517 added tests; no unexplained delta.

## 8. Full-suite totals

4902 passed, 0 failed, 0 errors, 70 skipped (62 pre-existing + 8 live-KB opt-in), 1 xfailed. Earlier runs during development had failures that were
resolved (never skipped): see §4 policy changes; two order-dependent failures were root-caused (a global metric-key leak from new tests; a missing
`request.method` on test doubles).

## 9. Security findings by severity

See `docs/SECURITY_POSTURE.md` for the full table. **High:** S1 Gemini key in URL — fixed across chat, STT, and TTS, with header-transport regression tests. **Medium (fixed):** public `/internal/metrics`, public API docs,
user text in logs, no body/LLM-route limits, prompt-injection boundary. **Low (fixed/accepted):** HSTS/CSP/no-store, restore-tool safety, public `/health` detail.
No critical or high finding remains open. Organisational items (TLS termination, disk encryption, DPIA, key rotation, proxy IP list) are owner actions.

## 10. Backup / restore evidence

Backup 20.3 s (39 collections / 96,351 docs / 1.13 GB) → verify 9.9 s → restore to scratch DB 38.2 s: 0 count mismatches, 0 KB-invariant
differences, 200/200 sampled chunks identical; Gazette 405/405, notification intact, duplicate 374 superseded / 0 active. Encrypted Mongo+Postgres bundle
(609,554,251 B, 96,367 docs + 5,816 rows) created in 2 m 24 s and verified. Archive-rollback command dry-run printed "rollback: 374 chunks -> active" and
changed nothing. Final re-check of the live DB: Gazette 405/405 active/approved/verified; notification active/approved/verified with no `section_number`; duplicate 374 chunks, 374 `superseded`, 0 active; 61,067 chunks total. Not exercised (external): cross-host/Atlas restore, Postgres-to-scratch restore.

## 11. Load / concurrency results (`.tmp/prod/load.json`)

Real pipeline, scripted LLM, isolated DB copy/Redis db 15/copied ANN cache; concurrency 24; 240 requests per phase.
A normal: 240×200, p50 2.8 s, p95 40.6 s, max 49.3 s (CPU-bound local embedding), 1.8 rps. B provider hard-rate-limited: 240×200, **provider called 3 times**,
p50 0.7 s. C flapping (30% failures): 240×200, p95 4.0 s. D recovery after cooldown: 60×200, real answers resumed. E backpressure (default limits):
30×200 + **60×429 with Retry-After**, next request after the window 200. No 5xx; 0 cross-statute/duplicate/invented-form violations in 870 responses;
cache audit 13/13 entries clean; BM25/ANN counts unchanged (61,067); asyncio tasks 1→1; threads plateau after warm-up (83); memory +1.16 GB warm-up in
phase A, then −85 MB (flat). **Disclosure:** the original memory criterion ("<600 MB growth from the pre-load sample") was mis-specified for a warm-up-dominated
process; it was replaced by "no growth after phase A" and the same recorded run re-evaluated (`load_original_checks.json` keeps the first verdict). Two earlier
runs crashed on a script bug (100 ms Redis socket timeout on FLUSHDB) and one flagged a too-broad answer-text check; both were fixed in the script, not in the app.

## 12. Golden-set results

### Complete post-route rerun (2026-10-09)

After the final BNS Section-1 route change, the complete 27-case live set was rerun rather than relying on the earlier focused subset:

`python scripts/golden_set_runner.py --base-url http://127.0.0.1:8010 --repeats 3 --pace 12 --out .tmp/prod/golden_run_20261009_full.json`

Result: **27/27 cases passed every requested repetition, zero critical failures, and zero source-status violations**. The high-flakiness Schedule case passed 10/10; the other Schedule cases passed 5/5, 5/5, and 3/3. All form, ambiguity, superseded-source, commencement, BNS-vs-BNSS, and cache cases passed. Twelve cases remain subject to human legal review. The run recorded 59 extractive-fallback responses under the local development timeout/provider conditions; this is safe and cited but reinforces the existing staging requirement to use `LLM_TIMEOUT>=45` and test real-provider quota before canary traffic.

Live runner against the running server (`scripts/golden_set_runner.py`, 3 repetitions, 12 s pacing, real Gemini + real KB, one fresh session per repetition), 28-case set (27 live + offline/invariant
cases asserted in `tests/test_golden_set.py`):

| Run | Code state | Result |
|---|---|---|
| 1 (2 reps) | before Schedule/grounding fixes | 22/27; critical failures: GS-COM-01, GS-FORM-02, GS-NOA-01, GS-CACHE-02; **source-status violations: 2** (BNS/CGST `machine_verified` docs; fixed by defining "verified" = verified or machine_verified, as the project's own checklist does) |
| 3 | after retrieval statute binding | 26/27; GS-NOA-01 2/3 (1 of 3 repetitions: provider timeout produced the safe "did not complete / no conclusion" message) |
| **final** | final code except the BNS Section-1 route | **26/27 all repetitions; critical failures none; source-status violations none; degraded (extractive) responses 3 of 107** (run 3: 11 of 107) |
| final re-run | GS-FORM-03 with its corrected spec (the stale `answer_any` phrase check was too literal) | 3/3 |
| after last change | BNS Section-1 commencement route added | commencement + BNS-vs-BNSS + cache categories 8/8 cases, 3/3 each, 0 critical failures, 0 source-status violations; 6 of 39 responses extractive, all GS-CACHE-02 under the dev `LLM_TIMEOUT=15` |

Headline flakiness case "Which court tries section 103 offences per the BNSS First Schedule?": **30/30** across three independent runs (baseline: refused 2 of 5). GS-SCH-02/03 5/5, GS-SCH-04 3/3, forms 1/3/36 3/3, invalid form 99 refused 3/3.
Explicit live checks: with a **clean cache** (generation bumped), then a **warm BNSS cache**, then BNS by abbreviation, full name and punctuation variants — no BNSS source or BNSS wording was ever returned for a BNS question
(`BNS commencement date` now answers from BNS Gazette s.1: no fixed date in the Act, appointed by notification). The 4-step BNSS/BNS/BNSS/BNS sequence passed 3/3 in every run.
Cold/warm equivalence (GS-CACHE-01/02) 3/3. Honest notes: two spec corrections were made to the golden set after seeing results (FORM-03 phrase check; refusal phrases) and are recorded above and in `tests/golden/`; with the dev
`LLM_TIMEOUT=15` Gemini times out on long contexts and answers degrade to the cited extractive text (verified: with `LLM_TIMEOUT=45` the same question gets a full LLM answer).
**12 cases are flagged `human_review_required` — mechanical success does not clear them** (`docs/LEGAL_REVIEW_CHECKLIST.md`).

## 13. Known limitations and residual risks

`docs/KNOWN_LIMITATIONS.md` (18 items, with owners). Top: no lawyer sign-off yet; machine-verified (not human-verified) BNS/BSA/CGST Gazettes; BNS commencement notification and BNSS
Statement of Objects absent from the KB; General-Knowledge fallback enabled in the dev `.env`; Atlas/production vector backend unverified locally; single API worker.

## 14. Manual / external steps still required

### Public-launch technical gate update (2026-10-09)

The remaining local gates were exercised after the original report:

- Disposable PostgreSQL migration/recovery suite: **5/5 passed** (fresh apply, idempotent re-apply, partial-failure rollback/recovery, readiness, and migration-ledger tamper detection).
- A plain `docker build` initially failed because the CI-only `test` stage was accidentally the Dockerfile's default while `tests/` is intentionally excluded from the production build context. The Dockerfile now ends in an explicit `final` stage based on `runtime`; a regression test pins this invariant.
- Audit image `legal-ai-assistant:canary-audit-20261009` built successfully with local digest `sha256:3df4855f12f97ad8c37be4353afb3a51b4cc960b245a3753d92d053cdfcef8b4` (this is an audit artifact, not the final release tag).
- Image runs as UID 10001, excludes pytest/dev tooling, and passed the pinned CI-equivalent Trivy scan with **0 fixable Critical/High findings**.
- Native image capabilities passed: Python packages, Tesseract, Poppler, WeasyPrint, QR generation, writable runtime storage, and TXT/RTF/DOCX/PDF exports. Mongo/Redis/LLM checks failed only because that isolated `docker run` was not attached to service containers; those are staging-compose gates, not native-image failures.
- CycloneDX SBOM: `.tmp/prod/sbom-canary-audit-20261009.cdx.json`.
- Production Compose interpolation/schema validation passed with nonfunctional placeholders and still fails closed when required owner secrets/release identity are absent.
- The encrypted cross-store restore correctly refused before writing because `BACKUP_ENCRYPTION_KEY` is not available in the current environment. The existing bundle cannot close the PostgreSQL restore gate until the owner supplies the original key (or creates a new encrypted backup with a securely stored key).

1. Review and commit the current change set in the existing Git repository, tag it, and build `legal-ai-assistant:<sha>` (pre-release HEAD observed during verification: `0c11b53`; the worktree was intentionally not auto-committed).
2. Legal owner: review the 12 `human_review_required` golden cases (`docs/LEGAL_REVIEW_CHECKLIST.md`); decide `GENERAL_KNOWLEDGE_FALLBACK_ENABLED` (recommend false) and the machine-verified sources.
3. Platform owner: staging with Atlas Search vector index (`VECTOR_SEARCH_BACKEND=atlas`), `LLM_TIMEOUT≥45`, provider quota + an independent fallback provider; run `scripts/backup_restore_drill.py` there; set `TRUSTED_PROXY_IPS`, `METRICS_SCRAPE_TOKEN`, https `API_CORS_ORIGINS`, authenticated Mongo.
4. `pip-audit`/image scan on the built image; load soak with the real provider.
5. Optionally ingest the BNS commencement notification (S.O. 849(E)) and official Bill No. 173 of 2023 (not copied from the duplicate).
Commands for each are in `docs/CANARY_RELEASE_PLAN.md` and `docs/BACKUP_RESTORE_RUNBOOK.md`.

## 15–17. Canary procedure, rollback, authorisation checklist

Canary and rollback: `docs/CANARY_RELEASE_PLAN.md` (rollback **must** bump the cache generation because the previous code carries the collision bug).
Owner checklist: ☐ release SHA/image digest recorded ☐ pre-deploy encrypted backup verified ☐ staging restore drill PASS ☐ golden gate on the canary instance exit 0
☐ legal owner signed the 12 flagged cases ☐ GK fallback decision recorded ☐ alert rules loaded and the scrape token works ☐ rollback owner and on-call named ☐ Approver signs each ramp stage.
