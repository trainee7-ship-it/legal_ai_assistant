# Production readiness audit — 2026-10-07 (third verification pass)

**Verdict: NO-GO (not production ready).** Engineering quality, reproducibility,
data safety and the deployment path are now solid; two release conditions are
still open (below).

> **Scope note.** The original 50-question audit list was not available in this
> session, so this re-scores the same *kinds* of concerns against a rubric
> defined here (0 = fail/absent, 1 = partial, 2 = pass; NV = not verified, scored
> 0). Percentages are therefore **not directly comparable** to the earlier
> 68%/69% baseline.

## Score

| Area | Score | Max |
|---|---|---|
| A. Build and reproducibility | 11 | 12 |
| B. Runtime, database, API reliability | 13 | 14 |
| C. Security | 14 | 18 |
| D. Privacy | 6 | 8 |
| E. AI/RAG legal safety | 9 | 12 |
| F. Production artifact | 11 | 12 |
| G. UI / E2E (developer console only) | 2 | 4 |
| H. Performance and operations | 9 | 14 |
| I. Release process | 3 | 6 |
| **Total** | **78** | **100** |

Raw readiness **78%** (69% before the second pass); weighted (security/privacy/AI-safety/ops ×1.5) **≈76%**.
Confidence: medium — most items were exercised against real MongoDB, PostgreSQL,
Redis, a live Gemini provider and the exact container image, but no staging
environment, CI runner or production traffic was available.

## Hard blockers / release conditions

1. **Unresolved Critical/High image CVEs** (EX-1, [SECURITY_EXCEPTIONS.md](SECURITY_EXCEPTIONS.md)):
   88 Debian findings (1 Critical libxml2 DoS), **none with an upstream fix**
   (118 before ClamAV was moved out of the image). They cannot be removed without
   removing OCR/PDF export. Documented, bounded to 2026-11-06, weekly re-scan
   workflow added -- but the owner field is still unassigned.
2. **CI never executed on a runner and no staging deployment** (`docs/STAGING.md`
   is the procedure). `main` is ahead of `origin`; nothing was pushed or committed.

## Findings fixed in the second pass

* **Ownership gates failed open on outage**: when the persisted session record could
  not be read, the owner was treated as "unclaimed", so any caller could pass the
  check or claim someone else's session. Now 503.
* Redis down no longer disables security controls: revocation and lockout fail closed
  in production/staging; the rate limiter falls back to an in-process counter.
* Per-account login lockout; bcrypt off the event loop; unknown-email timing equalised.
* **Sentry leaked Bearer tokens** through frame locals -- found only after decoding the
  brotli payload in a receiver smoke; scrubbed and regression-tested.
* **OpenTelemetry HTTP spans were never produced** with FastAPI 0.141; replaced the
  instrumentor with the ASGI middleware (verified).
* Upload content sniffing (a renamed `.exe` as `.pdf` is rejected); clamd client with
  timeouts; ClamAV removed from the API image; `apt-get upgrade`; weekly rescan.
* ANN maintenance command (`scripts/ann_maintenance.py check|rebuild`) detects orphans;
  histogram metrics; alert rules use `histogram_quantile`.
* Healthcheck `start_period` 600 s (first start downloads the embedding model).

## Known, not fixed

* Validated at ~300 documents / a 60k-vector local cache only; no scale test.

## 2026-10-07 verification addendum

* Fixed a malformed CI `promtool` command containing a literal `\\n`, and changed
  the clean-environment dependency check from `python -m pip check` to `uv pip check`.
* Pinned every GitHub Action and CI tool container (Prometheus, Gitleaks, Trivy)
  to an immutable commit SHA or image digest.
* Fixed the production compose file so `ENVIRONMENT=staging` is propagated to API,
  worker and migration services instead of being overwritten with `production`.
* Fixed the Sentry recursive scrubber emitting control character `0x01` in place of
  the preserved `Bearer`/`Basic` scheme.
* Clean locked environment: `uv lock --check`, `uv pip check`, Ruff, format, mypy
  (278 files), compileall and package build all pass.
* Repository `.venv` repair: the earlier failure was an ACL restriction, not a live
  PID lock. Elevated `uv sync --locked --all-extras` completed; stale broken
  `msgpack-1.2.2.dist-info` metadata was removed, `uv pip check` now reports all 186
  installed packages compatible, and the observability/CI smoke subset passes.
* Full suite: **4115 passed, 62 skipped, 1 xfailed; 81.01% coverage** (80% gate).
* Rebuilt runtime image `legal-ai-assistant:audit-20261007`: UID 10001, no pytest,
  native OCR/PDF/export checks pass. Fresh Trivy DB: 0 fixable Critical/High;
  full report remains 88 unfixed (1 Critical, 87 High), matching EX-1.
* Fresh `pip-audit`: no known vulnerabilities. Digest-pinned Gitleaks history/tree
  scan is clean. Local Sentry/OTLP receiver smoke delivered both payloads with no
  credential leakage.
* Real ANN cache: read-only check found one orphan at position 61066; rebuild created
  `storage/local_ann_index.bak-20261007T052553Z`, rebuilt 61,066 chunks, and the
  post-rebuild check reported **0 orphan, 0 missing, 0 duplicate**.
* Index reconciliation found the persisted BM25 cache contained only one stale
  private chunk while Mongo held 61,066 active chunks. The stale record was pruned,
  BM25 was rebuilt to 61,066, and the final dry-run reported zero drift.
* Live Gemini benchmark ran against the real 61,066-chunk KB: **30/30 HTTP success,
  95.2% retrieval recall and 90.9% strict citation integrity**. Adversarial,
  irrelevant and no-answer refusal accuracy was 100%. Focused regressions for IT
  Act 66D, Constitution Article 21 and Hinglish RTI then passed 3/3 with 100%
  retrieval and citation integrity after deterministic-routing fixes.
* Startup now recognises an equivalent Mongo index created under a legacy explicit
  name (`uniq_email`), eliminating the false `IndexKeySpecsConflict` error.

## Items by area (evidence)

| # | Item | Status | Score | Evidence / action |
|---|---|---|---|---|
| A1 | Locked install | PASS | 2 | `uv lock --check`, `uv sync --locked --all-extras` in clean env, `pip check` |
| A2 | Ruff | PASS | 2 | 34 → 0 errors |
| A3 | Format | PASS | 2 | 393 files formatted, AST-verified vs HEAD, 0 behaviour change |
| A4 | Mypy strict | PASS | 2 | 14 → 0, no `Any`/ignore added |
| A5 | Package build | PASS | 2 | wheel + sdist, isolated import smoke |
| A6 | CI | PARTIAL | 1 | `.github/workflows/ci.yml` (7 blocking jobs); not run on a runner |
| B1 | Boot against real services | PASS | 2 | uvicorn + container vs Mongo/Postgres/Redis |
| B2 | Migrations | PASS | 2 | versioned runner, idempotent, partial-failure rollback tested |
| B3 | Indexes | PARTIAL | 1 | core indexes and legacy-name idempotency verified; Atlas `$vectorSearch` index NV |
| B4 | Readiness | PASS | 2 | requires reachable + migrated; fails ≤3 s |
| B5 | Outage behaviour | PASS | 2 | Postgres/Mongo/Redis outages verified live: readiness 503 within 3 s; ownership gates 503 on cache miss; Redis down -> revocation/lockout fail closed, rate limit falls back in-process |
| B6 | Restart persistence | PASS | 2 | login + history survive restart and restore |
| B7 | Concurrency | PASS | 2 | duplicate-registration race fixed (12 parallel → 1 account) |
| C1 | AuthN / JWT | PASS | 2 | PyJWT, alg pinned; tamper/none/expired/type tests |
| C2 | AuthZ / IDOR | PASS | 2 | `/feedback` cross-user hole fixed; route inventory test guards 150+ routes |
| C3 | Input attacks | PARTIAL | 1 | CORS, traversal, oversize, malformed JSON, injection filter tested; no SSRF/XSS/command-injection pen test |
| C4 | Secrets | PASS | 2 | gitleaks history 72 hits triaged → 0 real; `.env` ignored; tree clean |
| C5 | Dependency CVEs | PASS | 2 | `pip-audit`: none (after pymongo, PyJWT) |
| C6 | Image CVEs | FAIL | 0 | EX-1 |
| C7 | Brute force / rate limit | PASS | 2 | per-account lockout (5 failures/15 min; unknown emails identical) verified live + per-IP limiter with Redis-down fallback |
| C8 | Headers / TLS | PARTIAL | 1 | nosniff/DENY/no-referrer; HSTS/CSP must come from the proxy |
| D1 | Erasure | PASS | 2 | `DELETE /me/data` verified live |
| D2 | Retention | PARTIAL | 1 | TTL for analytics only if configured; default keep |
| D3 | Encrypted backups | PASS | 2 | Fernet bundle; tamper/wrong-key/truncation rejected |
| D4 | Log redaction | PARTIAL | 1 | request ids sanitised; full log audit not done |
| E1 | Citation grounding | PASS | 2 | live benchmark 90.9%; focused regressions 3/3 |
| E2 | Wrong-Act block | PASS | 2 | `test_wrong_act_hard_block.py` |
| E3 | Prompt injection | PARTIAL | 1 | scanner hardened (29 tests); heuristic, English/Hindi/Hinglish only |
| E4 | Disclaimer / jurisdiction | PARTIAL | 1 | present in tests; not audited live |
| E5 | Escalation / uncertainty | PARTIAL | 1 | behaviour tested offline |
| E6 | Live provider benchmark | PASS | 2 | Gemini, real 61,066-chunk KB, 0 server errors |
| F1 | Image builds, digest-pinned | PASS | 2 | multi-stage, locked, 874 MB |
| F2 | Non-root, no dev deps | PASS | 2 | uid 10001; pytest/ruff absent |
| F3 | Healthcheck | PASS | 2 | container reaches `healthy` |
| F4 | Native stack | PASS | 2 | Tesseract, Poppler, WeasyPrint, Indic fonts, TXT/RTF/DOCX/PDF |
| F5 | Production compose | PARTIAL | 1 | `config` valid; not run end-to-end with managed databases |
| F6 | Malware scanning | PASS | 2 | clamd sidecar, 0.05 s/file, EICAR rejected via API in the final image; spoofed-extension uploads rejected; fails closed |
| G1 | Production UI | N/A | — | none exists; Streamlit is a testing console |
| G2 | Console E2E | PARTIAL | 1 | 12/12 Playwright (3 viewports): render, login/out, chat |
| G3 | Accessibility | PARTIAL | 1 | axe: 0 critical in app code (1 Streamlit-framework node allow-listed) |
| H1 | Performance | PARTIAL | 1 | smoke: see below; empty KB, one Windows worker, no LLM |
| H2 | Metrics | PASS | 2 | histograms (HTTP, LLM, scan, PDF, retrieval, embedding), 200-series cap, route-template labels |
| H3 | Tracing | PARTIAL | 1 | HTTP spans were silently not produced (FastAPI instrumentor incompatible); fixed with ASGI middleware, delivery verified to a local OTLP receiver; no real backend |
| H4 | Error tracking | PARTIAL | 1 | sentry-sdk added, off by default, scrubbed (a Bearer-token leak via frame locals was found and fixed); delivery verified to a local receiver only |
| H5 | Alerts | PARTIAL | 1 | 9 rules `promtool`-valid; routing NV |
| H6 | Backup/restore | PASS | 2 | drill: backup 2 s, migrate+restore 5 s, API verified |
| H7 | Rollback | PARTIAL | 1 | documented (`IMAGE_TAG`); not drilled on a deployed stack |
| I1 | Documentation | PASS | 2 | OPERATIONS, ENVIRONMENT_VARIABLES, SECURITY_EXCEPTIONS, README |
| I2 | CI/CD | PARTIAL | 1 | see A6 |
| I3 | Staging release | NV | 0 | not performed |

## Performance smoke (not an SLO)

Single uvicorn worker on a Windows dev machine, empty knowledge base, no LLM,
concurrency 10 (login 4, chat 5), `scripts/perf_smoke.py`:

| Endpoint | n | p50 | p95 | p99 |
|---|---|---|---|---|
| GET /health/live | 200 | 31 ms | 485 ms | 507 ms |
| GET /health/ready | 200 | 52 ms | 72 ms | 76 ms |
| POST /search | 200 | 87 ms | 142 ms | 154 ms |
| POST /chat (no-hit path) | 60 | 395 ms | 513 ms | 516 ms |
| POST /login (bcrypt, before thread offload) | 40 | 929 ms | 1000 ms | 1179 ms |

Login was event-loop-blocking bcrypt (fixed afterwards by offloading to a
thread; not re-measured). LLM-inclusive chat, draft generation and export
latency and per-answer cost are **not measured**.

## Defects found and fixed in this pass

* `/feedback` accepted writes to any session (cross-user) — ownership gate added.
* Concurrent sign-ups created duplicate accounts — unique index + duplicate handling.
* ANN/BM25 cache paths were hard-coded: a second instance overwrote the
  production cache — now settings-driven and isolated in tests.
* Readiness ignored schema state and hung ~30 s when Mongo was down.
* Container could not accept uploads (no ClamAV signatures) and clamscan cost ~33 s/file.
* `/health/index-drift` (full index scan) and `/voice/speak` (paid TTS) were anonymous.
* python-jose/ecdsa advisories (no fix) → PyJWT; pymongo CVEs → 4.18.2.
* Unbounded metric label cardinality from raw URL paths; unsanitised `X-Request-ID`.
* Dockerfile shipped dev dependencies and tests, was unlocked and unpinned.

## Next five actions

1. Name an owner and accept or remediate EX-1; rebuild the image weekly.
2. Run the live gold benchmark (`scripts/qa_*`) against a staging stack with a
   real provider and the production-shaped KB; review citations manually.
3. Push to a branch and get CI green on a runner; fix whatever differs.
4. Deploy the exact image to staging, run `docs/OPERATIONS.md` release, smoke,
   rollback and restore drills there, wire Alertmanager and Sentry/OTel.
5. Run the production-shaped scale test and add DB/worker-backlog gauges.
