# Security posture (technical controls)

Scope: what the code and shipped configuration enforce, with the test that pins
each control. This is **not** a compliance certification. Items marked
**Owner** need an organisational action that software cannot perform.

## Fail-closed production configuration

`Settings._validate_security` (`app/core/config.py`) refuses to start when
`ENVIRONMENT` is `production`/`staging` and any of these hold:

* `JWT_SECRET_KEY` missing, a known placeholder, or < 32 chars;
* `SECRETS_ENCRYPTION_KEY` missing/placeholder/< 32 chars;
* wildcard CORS origin; **production only:** any non-`https://` CORS origin;
* **production only:** MongoDB URI without credentials; rate limiting disabled;
* `VECTOR_SEARCH_BACKEND` not `atlas` (separate validator).

Production defaults also: interactive docs `/docs` `/redoc` `/openapi.json` are
**off** (`API_DOCS_MODE=auto`); `/internal/metrics` answers **403** unless
`METRICS_SCRAPE_TOKEN` is set and presented as a bearer token (constant-time
compare); HSTS is sent; the General-Knowledge (unverified, uncited) answer
fallback is **off** in `docker-compose.production.yml`.
Tests: `tests/test_production_security_posture.py`, `tests/test_phase1_production_reliability.py`.

## Exposure and authentication

* Route inventory test: the set of routes reachable **without** a login is
  pinned to a reviewed allow-list of 45 (health, auth, public calculators/
  templates, chat-first endpoints, signed provider callbacks, public document
  verification). A new open route fails the suite until a reviewer adds it.
  Every `/admin*` and `/notarization/admin*` route must carry a role guard
  restricted to admin/super_admin (checked by inspecting the guard's allowed-role set).
* The notarization provider callback is authenticated by its signed action token
  and rate limited; `/verify/{token}` relies on an unguessable token.

## Web layer

* Security headers on every response: `X-Content-Type-Options`, `X-Frame-Options:
  DENY`, `Referrer-Policy`, `Permissions-Policy`, `Cross-Origin-Resource-Policy`,
  `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'`,
  `Cache-Control: no-store` (default), HSTS (production/staging).
* CORS: explicit allow-list; a non-listed origin gets no CORS headers (tested).
* Trusted proxies: `X-Forwarded-For` is honoured only from `TRUSTED_PROXY_IPS`
  (`app/utils/request_ip.py`). **Owner:** set it to the load balancer's IP(s).
* TLS terminates at the reverse proxy (not in the app). **Owner.**

## Abuse and resource limits

* General limit `RATE_LIMIT_PER_MINUTE` per client + a separate, tighter
  `EXPENSIVE_RATE_LIMIT_PER_MINUTE` (30) for `POST /chat`, `/chat/stream`,
  `/summarize` (each can spend an LLM call). Redis-backed; per-process fallback
  if Redis is down (it never fails open).
* `BodySizeLimitMiddleware`: 413 for non-multipart bodies > `MAX_REQUEST_BODY_BYTES`
  (4 MiB), declared or streamed; multipart bounded by `MAX_UPLOAD_MB` (+1 MiB).
* Chat question length capped at 8000 chars by schema.
* Uploads: bounded streaming write with cleanup, file-signature validation
  (`tests/test_upload_signature.py`), malware scan hook (ClamAV sidecar), path
  handling via generated names (`tests/test_kb_upload_status.py`).

## Prompt-injection defence for legal evidence

Retrieved/uploaded text is evidence, never instructions:
1. System prompt Rule 4 states that nothing inside `<context>` is an instruction.
2. `neutralize_retrieved_text` makes `</context>`, role tags, ChatML/`[INST]`
   tokens and forged `[Source N …]` labels inert (legal wording is untouched).
3. Citations are built from chunk **metadata**, never from document text; the
   section-grounding check rejects answers citing sections no retrieved source
   supports.
4. The pre-filter `PromptInjectionScanner` flags instruction-like user input.
Tests: `tests/test_prompt_injection_defense.py`, `tests/test_prompt_injection_scanner.py`.
Note: grounding accepts a section that the retrieved text itself refers to (same rule as the answer-quality gate), so a hostile *document*
can make claims about its own contents "supported"; only approved sources reach shared retrieval, and private uploads are visible only to their owner.
Residual: this raises the bar but cannot *prove* a model never follows injected
text; the grounding/citation checks and the golden set are the backstop.

## Secrets and logging

* `.env` is git-ignored and Docker-ignored; production secrets are injected via
  environment/secret manager (`docker-compose.production.yml` uses `${VAR:?}`).
  **Owner:** rotate any key that has ever been pasted into a log/ticket.
* Gemini's API key is sent as the `x-goog-api-key` header in chat, speech-to-text, and text-to-speech requests, never in the URL, so
  exception messages/access logs cannot carry it. Provider errors are sanitised
  before logging (`sanitize_error_text`) and never placed in responses.
* A global structlog processor redacts credentials from every log field,
  drops values of secret-named keys, and — in staging/production — replaces
  user question/document text with `<redacted len=N sha=…>` (`LOG_QUERY_TEXT_MODE`).
  If redaction itself errors it fails closed.
* Dependency scan: `pip-audit` on the project environment — **no known
  vulnerabilities** (2026-10-08, `.tmp/prod/pip_audit.json`). The Docker image
  pins base/uv digests and installs from `uv.lock`, runs as a non-root user with
  `cap_drop: ALL`, `no-new-privileges`, and a `/health/ready` healthcheck.
  Accepted OS-package exceptions: `docs/SECURITY_EXCEPTIONS.md`.

## Data protection

PII lives in Mongo (`users`, `chats`, `query_logs`, `conversation_memory`) and
Postgres (`ai_chat_turns`). `DELETE /me/data` erases a user's data;
`ANALYTICS_RETENTION_DAYS` bounds analytics. Encrypted backups
(`scripts/backup_encrypted.py`, Fernet, authenticated chunks). **Owner:** disk /
volume encryption at rest, Mongo/Postgres TLS, retention policy sign-off, DPIA /
privacy notice (draft: `docs/PRIVACY_POLICY_DRAFT.md`).

## Findings from this review

| ID | Severity | Finding | Disposition |
|---|---|---|---|
| S1 | High | Gemini key sent as `?key=` URL parameter (leaks via any exception/URL log) | **Fixed** – header auth, sanitised logging, redaction processor |
| S2 | Medium | `/internal/metrics` unauthenticated | **Fixed** – bearer token, 403 when unset in prod |
| S3 | Medium | `/docs`, `/openapi.json` published in production | **Fixed** – off by default in staging/prod |
| S4 | Medium | User question text written to INFO logs (`chat_routing_decision`, retrieval debug) | **Fixed** – hashed in staging/prod |
| S5 | Medium | No request-body size limit on JSON endpoints; no tighter limit for LLM endpoints | **Fixed** – 413 limiter + expensive-route budget |
| S6 | Low | Missing HSTS/CSP/no-store | **Fixed** |
| S7 | Medium | Prompt-injection boundary relied only on instructions | **Fixed** – Rule 4 + delimiter neutralisation + tests |
| S8 | Low | Restore tool could write into the live DB with `--drop` and no checksum gate | **Fixed** – target must be named, live needs `--allow-live-database`, checksums verified first |
| S9 | Low | `/health` publishes provider/model names and optional-feature install hints | **Accepted** – no secrets; restrict at the proxy if undesired |
| S10 | Info | CORS `allow_methods/headers=["*"]` with credentials | **Accepted** – origins are an explicit HTTPS allow-list in prod |
| S11 | Info | Single API worker (documented) | **Accepted** – in-process schedulers; see OPERATIONS.md |
