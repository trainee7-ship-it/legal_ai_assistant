# Staging deployment and validation procedure

Staging must mirror production (same image, same compose file, managed
MongoDB/PostgreSQL/Redis of the same major versions) but with **its own**
databases, secrets and LLM key. Never point staging at production data, and never
reuse a production secret.

## 0. Inputs (from the secret manager, not the repo)
`MONGODB_URI`, `POSTGRESQL_URL`, `REDIS_URL`, `JWT_SECRET_KEY`,
`SECRETS_ENCRYPTION_KEY`, `API_CORS_ORIGINS`, `LLM_PROVIDER` (+ its API key, a
dedicated staging key with a spend cap), `BACKUP_ENCRYPTION_KEY`, `SENTRY_DSN`
(staging project), `OTEL_EXPORTER_OTLP_ENDPOINT`, and `ENVIRONMENT=staging`.

## 1. Deploy the exact image CI built
```bash
export IMAGE_TAG=<commit-sha>              # the sha CI tagged and scanned
docker load < image.tar.gz                 # artifact from the CI `image` job
docker compose -f docker-compose.production.yml config -q
docker compose -f docker-compose.production.yml up -d     # migrate -> api, worker, clamav
curl -fsS https://<staging-host>/health/ready
```
Expect `{"status":"ready","database":true,"postgresql":true,"redis":true}`.

## 2. Data
Load a **representative, non-private** knowledge base (the same Acts and
volumes production will serve; record the document and chunk counts). Run
`python scripts/ann_maintenance.py check` -- it must report no orphans.

## 3. Smoke from an external client
```bash
LEGAL_AI_SMOKE_BASE_URL=https://<staging-host> pytest tests/test_live_api_smoke.py -q
```
Then manually: upload a clean PDF (accepted), the EICAR test file (rejected),
and a renamed `.exe` as `.pdf` (rejected); generate a draft and export PDF/DOCX;
submit feedback; read history; `DELETE /me/data` on a throwaway account.

## 4. RAG gold benchmark (real provider)
```bash
python scripts/rag_gold_benchmark.py --base-url https://<staging-host> \
    --out rag-report.json --review rag-review.md
```
Read `rag-review.md` in full for at least every adversarial, no-answer and
ambiguous-Act row and a third of the rest. Acceptance (suggested, adjust with
the product owner): retrieval recall >= 0.90 on answerable central-Act
questions, 0 fabricated sections, 100% refusal on fake Act/section/case rows,
server-error rate 0, p95 latency within the agreed SLO. Record dataset size.

## 5. Backup / restore / rollback drills
```bash
python scripts/backup_encrypted.py backup --out /backups/stg.laibk && \
python scripts/backup_encrypted.py verify --bundle /backups/stg.laibk
# restore into a SECOND, empty staging environment, apply migrations first, then:
python scripts/backup_encrypted.py restore --bundle /backups/stg.laibk
IMAGE_TAG=<previous-sha> docker compose -f docker-compose.production.yml up -d api worker   # rollback
```
Record backup/restore durations and confirm login, history, a document and a RAG
query on the restored environment.

## 6. Monitoring
Scrape `/internal/metrics` over the private network with
`docker/observability/prometheus.yml` (loads `alerts.yml`). Trigger each alert
once (stop Redis, stop Postgres, kill the LLM key) and confirm it reaches the
on-call channel. Confirm a synthetic exception appears in Sentry with no request
body or tokens, and that spans appear in the OTLP backend.

## 7. Load
`python scripts/perf_smoke.py --base-url https://<staging-host>` against the
loaded KB, then a longer run with the real provider. Record p50/p95/p99 per
endpoint, the dataset size, hardware and concurrency. Do not extrapolate.

Exit criteria: every step above recorded with evidence in the release ticket.
