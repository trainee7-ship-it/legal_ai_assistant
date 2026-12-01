# Operations runbook

Scope: deploying, verifying, rolling back and operating the API + worker. The
Streamlit app in this repository is a **developer testing console**, not a
supported production frontend; production clients talk to the API directly
(`docs/API_INTEGRATION_GUIDE.md`).

## Topology and trust boundaries

```
Internet --TLS--> reverse proxy / load balancer --HTTP--> api (127.0.0.1:8000)
                                                          worker
                          MongoDB (Atlas, authenticated) / PostgreSQL (TLS) / Redis (authenticated)
                          clamav (clamd sidecar, internal network only)
```

* TLS terminates at the proxy in front of the host. The API speaks plain HTTP
  and `docker-compose.production.yml` binds it to loopback only.
* The proxy must **not** forward `/internal/metrics` (unauthenticated Prometheus
  scrape target) or `/admin/*` to the public internet; scrape metrics over the
  private network.
* The proxy must set/strip `X-Forwarded-For` consistently (client IP drives rate
  limiting; see `app/utils/request_ip.py`).

## Configuration

All variables: [ENVIRONMENT_VARIABLES.md](ENVIRONMENT_VARIABLES.md) (generated).
`ENVIRONMENT=production|staging` fails closed on a weak/missing
`JWT_SECRET_KEY`, missing `SECRETS_ENCRYPTION_KEY`, or wildcard CORS. Secrets
come from the deployment secret manager, never from the repository.

| Profile | How | Notes |
|---|---|---|
| local dev | `.env` from `.env.example`, `uvicorn app.main:app --reload` | `ENVIRONMENT=development` |
| test / CI | `docker-compose.phase2-test.yml` (tmpfs Mongo/Postgres/Redis) | throwaway credentials |
| staging / production | `docker-compose.production.yml` + secret-manager env | `IMAGE_TAG=<commit sha>` required |

## Release

```bash
export IMAGE_TAG=<commit-sha>                       # immutable; never "latest"
docker build --target runtime -t legal-ai-assistant:$IMAGE_TAG .
# validate the image before it takes traffic
docker run --rm -e ENVIRONMENT=test legal-ai-assistant:$IMAGE_TAG python scripts/validate_environment.py
docker compose -f docker-compose.production.yml config -q      # all required secrets present?
docker compose -f docker-compose.production.yml up -d          # runs `migrate` first, then api/worker
curl -fsS http://127.0.0.1:8000/health/ready
```

`migrate` runs `scripts/apply_postgres_migrations.py`: numbered
`database/postgresql/NNN_*.sql`, one transaction each, recorded with a checksum
in `schema_migrations`, advisory-locked, safe to re-run. **Never edit an
applied migration** — add a new numbered file. MongoDB indexes are created
idempotently at API start (`ensure_core_indexes`, retention and notarization
indexes); the unique `users.email` index logs `core_index_creation_failed` if
legacy duplicate accounts exist — de-duplicate, then restart.

Smoke after every deploy: `GET /health/ready` = 200, then
`LEGAL_AI_SMOKE_BASE_URL=https://<host> pytest tests/test_live_api_smoke.py`
against **staging** (it registers throwaway accounts).

First start downloads the embedding model (~2 GB for `BAAI/bge-m3`) into the
`models` volume, so the first `/health/ready` can take several minutes
(healthcheck `start_period` is 600 s). Pre-warm the volume before cut-over, or
expect the first container to report `starting`. Subsequent starts reuse the cache.

## Rollback

```bash
IMAGE_TAG=<previous-sha> docker compose -f docker-compose.production.yml up -d api worker
```

Migrations are additive (`CREATE ... IF NOT EXISTS`); the previous image runs on
the newer schema. A migration that is *not* backward compatible must ship as
expand → deploy → contract across two releases; if one ever must be reverted,
restore from backup (below) — there are no down-migrations. Trigger a rollback
when `/health/ready` fails for >5 min after deploy, 5xx > 5% for 10 min, or any
data-integrity regression.

## Backup and restore

```bash
export BACKUP_ENCRYPTION_KEY=<from secret manager>        # `backup_encrypted.py keygen` makes one
python scripts/backup_encrypted.py backup  --out /backups/app-$(date +%Y%m%dT%H%M%S).laibk
python scripts/backup_encrypted.py verify  --bundle /backups/app-....laibk
# restore into a fresh environment: set its MONGODB_URI/POSTGRESQL_URL, then
python scripts/apply_postgres_migrations.py
python scripts/backup_encrypted.py restore --bundle /backups/app-....laibk
```

Bundles are authenticated-encrypted (Fernet, 1 MiB chunks; tamper, truncation
and reordering are detected) with a `.sha256` sidecar. `restore` refuses a
non-empty target without `--drop` and checks both stores before writing to
either. **Keep the key separate from the backups**; losing it loses them.

Measured drill (2026-10-06, disposable stack, ~300 documents / ~260 rows):
backup 2s, wipe both stores, migrate + restore 5s, login and chat history
verified through the API. Production RTO/RPO must be re-measured at real volume:
**RPO = backup interval** (no point-in-time recovery is configured; add Atlas
continuous backup / PostgreSQL WAL archiving if a smaller RPO is required).
Uploaded files (`/app/storage`) and the Hugging Face model cache are **not** in
the bundle — snapshot those volumes separately. The ClamAV signature volume is
re-downloadable.

## Provider fallback and outage {#llm-provider-outage}

`LLM_PROVIDER` is primary; `LLM_FALLBACK_PROVIDERS` is an ordered list. The
primary is retried in place (bounded by the request deadline), then each
fallback once. Signals: `llm_provider_errors`, `llm_provider_failed_over`,
`llm_all_providers_failed` counters; alert `LlmProviderFailures`.

1. Confirm via `/internal/metrics` and logs (`llm_provider_failed_over`).
2. If the primary is down: promote a fallback by changing `LLM_PROVIDER`
   (redeploy; no schema impact).
3. If all providers fail the API still answers with the grounded extractive
   fallback or an honest "could not answer" message — it never invents text.
4. Verify afterwards: `/chat` returns a cited answer for a known question.

## Incident response

| Role | Contact |
|---|---|
| On-call engineer | `<PAGER / PHONE — fill in>` |
| Engineering lead | `<NAME / CONTACT — fill in>` |
| Security / privacy officer | `<NAME / CONTACT — fill in>` |
| Legal counsel (data-breach duty) | `<NAME / CONTACT — fill in>` |

Severity 1 (data exposure, auth bypass, fabricated-citation reports): page
immediately, rotate JWT/encryption keys and provider keys, snapshot logs, then
follow the template in `docs/ADMIN_RUNBOOK.md`.

### API down / readiness failing / dependency down / elevated 5xx
Check `/health/ready` JSON (it names which of database/postgresql/redis is
false), then the dependency's own status, then `docker compose logs api`. 503
responses carry `Retry-After` and the standard error schema; readiness fails
fast (≤3 s) rather than hanging.

## Privacy and retention

* `DELETE /me/data` erases the authenticated account's chats, sessions,
  drafts, uploads, feedback and preferences; `DELETE /session` and
  `DELETE /chat` do so per session.
* `ANALYTICS_RETENTION_DAYS` (default 0 = keep) applies a TTL index to
  `query_logs` and `intent_events`, which hold user message text.
* Backups hold user data until they are deleted — apply your retention policy
  to the backup store; erased users reappear if an old bundle is restored
  (re-run erasure after any restore).
* Logs must not contain tokens/passwords; request ids are sanitised.

## Supported scope and known limitations

* Indian law; jurisdiction and effective-date handling is best-effort and
  answers must be read with the displayed jurisdiction. The assistant is not a
  substitute for a qualified advocate; answers/drafts carry that disclaimer.
* Language coverage is reported by `GET /languages`; low-resource languages
  have weaker retrieval and drafting quality than Hindi/English.
* Metrics are in-process (reset on restart, single process). Counters plus
  Prometheus **histograms** (`http_request_duration_seconds{method,route}`,
  `llm_request_duration_seconds{provider,outcome}`, `upload_scan_duration_seconds`,
  `pdf_render_duration_seconds`, retrieval/embedding latency) give percentiles via
  `histogram_quantile`. Labels are route templates / provider names with a hard cap
  of 200 series per metric. Not yet exported: DB/worker-backlog gauges.
* Sentry (`SENTRY_DSN`) and OpenTelemetry (`OTEL_EXPORTER_OTLP_ENDPOINT`) are
  wired and **off unless configured**. Sentry drops request bodies, cookies, query
  strings, frame locals and Bearer/Basic strings (`app/observability/errors.py`);
  `scripts/observability_smoke.py` verifies delivery to local receivers and that
  neither the request body nor the token leaves the process. Only the receiver
  smoke was run -- not against a real Sentry/OTLP backend.
* Failure policy: Postgres/Mongo unreachable where the data is required -> 503 +
  `Retry-After`. Session ownership cannot be decided without reading the persisted
  record, so ownership gates return 503 rather than treating the session as
  unclaimed. Redis down: token revocation and login lockout fail **closed** (503) in
  production/staging (`TOKEN_REVOCATION_FAIL_CLOSED` overrides; development/test
  fail open); the per-IP rate limiter falls back to an in-process counter.
  ClamAV unreachable/timeout -> the upload is rejected.
* `/health/index-drift` is admin-only. `python scripts/ann_maintenance.py check`
  (read-only) reports orphan/missing/duplicate ANN entries; `rebuild --yes` backs up
  the cache and rebuilds through the application's own path.
* Login: bcrypt runs on a worker thread; an account locks for
  `LOGIN_LOCKOUT_SECONDS` after `LOGIN_MAX_FAILURES` consecutive failures (unknown
  emails are counted identically, so lockout is not an account oracle).
