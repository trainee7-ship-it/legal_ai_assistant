# Website integration validation — 2026-10-15

Implemented:
- Server-signed, one-use website identity exchange with issuer/audience/expiry checks.
- Stable external user namespace; no admin grant or account merge from client claims.
- Five-minute browser access tokens, no refresh token exposed by the Vercel helper.
- Atomic refresh-token consumption, current role/active-account validation.
- Bcrypt-sha256 for new passwords, including long/Unicode passwords; legacy short bcrypt verification.
- Upload submission/retry versus erasure serialization in the supported single API worker.
- Owned upload draining/staged-file cleanup; batched draft-version deletion without the 10,000 cap.
- Upload lease heartbeat and recovery limited to expired/legacy leases.
- Runtime YAML/prompt packaging, optional testing frontend, production auth configuration.
- Worker DB/cache initialization, corrected worker health configuration, CORS download headers.
- Production Compose/env/nginx examples and Vercel server/browser adapters.

Checks performed:

| Check | Observed result |
|---|---|
| Full Python suite | 5,772 passed, 71 skipped; two route inventory failures identified |
| Route inventory fixes + security/config rerun | 45 passed, zero failures |
| Focused backend/index/PDF regressions | 128 passed |
| Final auth/upload regression group | 61 passed |
| Live PostgreSQL migration integration | 5 passed against disposable PostgreSQL |
| Strict mypy | Passed, 317 source files |
| Ruff lint / formatting | Passed |
| Lockfile consistency | Passed |
| Node Vercel adapter tests | 3 passed |
| Existing frontend session/24-language editor regression | Passed |
| Production Docker image build | Passed; local tag `legal-ai-assistant:integration-review` |
| Wheel resource contents | Templates, prompts and frontend assets verified |
| Container native dependencies | OCR, Poppler, PDF, DOCX, RTF, TXT, QR and storage checks passed |
| Final runtime image smoke | Auth required, local registration disabled, testing frontend absent, templates/prompts loaded |
| Production Compose validation | Passed with dummy settings; no production service started |

The full Python suite was not rerun after correcting the two route-inventory
expectations. The affected security/config suite was rerun successfully. The test
counts above overlap and must not be added together.

A real MongoDB + PostgreSQL + Redis check also verified readiness, website user creation,
assertion replay rejection, exactly one concurrent refresh success, logout revocation,
and inactive-account rejection. These services were disposable and have been removed.
No existing production/development data was migrated or deleted.

The standalone native environment validator returned failure overall because the
isolated image had no running DB/Redis/LLM services. Native/storage/export subchecks
passed; this is not a claim that every operational health dependency passed there.

Not performed: deployment to a live host, actual website login adapter wiring,
production Atlas/KB acceptance, live LLM quality/load tests, certificate provisioning,
vulnerability rescanning or a production backup/restore drill. The website repository,
host/domain and production credentials were not supplied. Single API worker/replica
remains the supported topology; broad architectural refactoring is deferred.

Follow [the deployment guide](VERCEL_NODE_DEPLOYMENT_HI.md) and
[the website integration adapter instructions](../integration/vercel/README.md).
