# Existing Vercel + Node.js website ke saath deployment

Website Vercel par hi rahegi. Is repository ka Python API, OCR, embedding model
aur background worker ek separate Docker host par deploy hoga. Example domain:
`https://legal-api.yourwebsite.com`. Ye guide single API process / single replica
ke liye hai; KB schedulers aur upload-erasure lock ki wajah se abhi API horizontally
scale mat karo. Upload jobs mein lease heartbeat hai, lekin poora backend abhi
distributed worker architecture nahi hai.

## 1. Kaunsi file kahan jayegi

| Files/folder | Deployment location |
|---|---|
| `app/` | Docker image: API, services, templates, prompts, repositories |
| `assets/`, `config/`, `database/`, `scripts/` | Same Docker image |
| `Dockerfile`, `pyproject.toml`, `uv.lock`, `.dockerignore` | Docker build root |
| `docker-compose.production.yml` | Docker host, project directory |
| `deploy/production.env.example` | Copy to host-only `.env.production`, fill secrets |
| `deploy/nginx-legal-api.conf` | Host nginx configuration |
| `integration/vercel/legal-session.mjs` | Main website repository: server-only `lib/` |
| `integration/vercel/legal-client.mjs` | Main website repository: frontend source `lib/` |
| `storage/` | Persistent Docker volume, never Vercel/static public directory |
| `frontend/`, `streamlit_app/` | Testing only; no integration into the main website needed |
| `tests/`, `e2e/`, `.venv/`, caches, local test outputs | Development/CI only |

Root folder is **`legal_ai_assistant`**, not the parent `Law Chatbot` folder.
Do not manually deploy each Python file. Build one versioned image from this root.
This working tree contains many untracked runtime files. Ensure the release includes
the complete reviewed `app/`, `frontend/`, `scripts/`, deployment files and lockfile;
an old remote commit will not contain uncommitted/untracked fixes. Review the source
release before pushing; do not blindly include `.env`, storage, caches or test output.

## 2. Required infrastructure

- Linux host with Docker Engine + Docker Compose, persistent disk, and nginx.
- Authenticated MongoDB Atlas with Vector Search; current production validation
  requires `VECTOR_SEARCH_BACKEND=atlas`. Plain community Mongo is for local dev.
- PostgreSQL with TLS and a dedicated application database/user.
- Redis with persistence and authentication/TLS. It stores replay protection and
  revoked tokens, so use a persistent/no-eviction security-capable instance; a
  cache flush/restart losing revocations can make an unexpired old token valid again.
- Domain/subdomain DNS pointing to the Docker host, and valid HTTPS certificate.
- Tested LLM provider credentials. Set its model explicitly; do not assume a model
  is available just because an example/default names it.

Keep DBs private: allow the Docker host's actual network/IP, not public DB ports.
CPU, RAM and disk must fit the configured embedding model, OCR workload and clamd.
Measure on staging before selecting production capacity; there is no load-tested
capacity guarantee from the local regression suite.

## 3. Prepare source and secrets

Copy/checkout the repository onto the Docker host, e.g. `/opt/legal-ai`, then:

```bash
cd /opt/legal-ai
cp deploy/production.env.example .env.production
chmod 600 .env.production
```

Generate DIFFERENT random values for `JWT_SECRET_KEY`, `SECRETS_ENCRYPTION_KEY`,
`WEBSITE_AUTH_SECRET`, and optionally `METRICS_SCRAPE_TOKEN`. With Node installed:

```bash
node -e "console.log(require('node:crypto').randomBytes(48).toString('base64url'))"
```

Run that separately for each secret. Fill `.env.production` with DB URLs, exact
website origin, provider credentials and release tag (commit SHA). Credentials in
URLs must be URL-encoded. Never commit this file or paste its contents into logs.

`WEBSITE_AUTH_SECRET` is the ONLY shared signing secret between the website server
and chatbot. The website must not receive `JWT_SECRET_KEY` or database credentials.
Production Compose turns off the test frontend and defaults local registration/login
to disabled. It requires authentication on user-scoped routes and summarization.
Website exchange only creates ordinary users; shared KB search remains public.

The Compose environment explicitly forwards supported variables. If adding a new
provider/model setting, also forward it in `docker-compose.production.yml`; writing
an arbitrary variable into `.env.production` alone does not inject it into a container.

## 4. Validate and build

```bash
docker compose --env-file .env.production -f docker-compose.production.yml config --quiet
docker compose --env-file .env.production -f docker-compose.production.yml build
```

`config --quiet` validates without printing resolved secrets. The image packages
draft YAML templates and LLM prompts. It runs as non-root. Initial dependency/model
downloads can take time; build the release before scheduling the deployment window.

## 5. Database migration and vector indexes

For a NEW empty deployment:

```bash
docker compose --env-file .env.production -f docker-compose.production.yml run --rm migrate
docker compose --env-file .env.production -f docker-compose.production.yml run --rm api python scripts/create_indexes.py
```

The index script requests Atlas Search/vector indexes; verify index status is READY
in Atlas before serving traffic. `EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS` and the
vector index must agree. Do not change embedding model while reusing old vectors.

For EXISTING local data, first freeze writes, back up Mongo + PostgreSQL and the
canonical storage tree, then restore into isolated target databases. Apply pending
migrations after the restore, and create/verify Atlas indexes. Never blindly restore
over a live DB. The existing `scripts/backup_encrypted.py` supports database backup,
verification and restore; **it does not include the uploaded/draft files**. Back up
the storage volume separately and retain its encryption key securely.

This workspace contains storage folders both outside and inside the repository.
Use the actual source instance's configured paths; do not copy all test/temp folders.
DB records and their referenced file names must match after transfer.

## 6. Start API and worker

```bash
docker compose --env-file .env.production -f docker-compose.production.yml up -d
docker compose --env-file .env.production -f docker-compose.production.yml ps
docker compose --env-file .env.production -f docker-compose.production.yml logs --tail=100 api worker migrate
curl --fail http://127.0.0.1:8000/health/ready
```

API waits for successful PostgreSQL migrations and a healthy malware-scanning sidecar.
The separate Phase 3 worker processes export/large-document jobs. Async upload
indexing currently runs inside the API process. Keep one API worker/replica.
The first embedding model download can make startup slow. A successful readiness
check proves DB/Redis readiness, not legal KB coverage or LLM answer quality.

Persistence:

- `storage`: uploads, KB files, drafts, indexes and operation artifacts.
- `models`: Hugging Face embedding/model cache.
- `clamav_db`: virus signatures.

Do not run `docker compose down -v` on production; it deletes these named volumes.
Keep the Compose project name/directory stable, or explicitly use the same project
name every time, so a new deployment does not accidentally create empty volumes.

## 7. Domain, nginx and HTTPS

Replace `legal-api.yourwebsite.com` in `deploy/nginx-legal-api.conf`, then install it
as an nginx site on the SAME host as Docker. Example Ubuntu nginx layout:

```bash
sudo cp deploy/nginx-legal-api.conf /etc/nginx/sites-available/legal-api
sudo ln -s /etc/nginx/sites-available/legal-api /etc/nginx/sites-enabled/legal-api
sudo nginx -t
sudo systemctl reload nginx
```

Provision a valid certificate using the host's certificate manager/Certbot nginx
integration and enable HTTP-to-HTTPS redirect BEFORE website integration. The checked-in
file is the initial HTTP configuration, not a certificate or complete TLS setup.
Allow only SSH and HTTP/HTTPS as needed; port 8000 stays bound to loopback.

Set `TRUSTED_PROXY_IPS` to the actual peer nginx uses as seen by the container,
then restart API. Do not use `0.0.0.0/0`. Without correct proxy trust, clients may
share the proxy IP's rate-limit bucket. Forwarded headers must be overwritten at
the public ingress. If another CDN/proxy is added, configure its real-IP chain too.

Nginx disables response buffering so SSE reaches users incrementally. Public admin
routes/metrics/docs are blocked. Perform privileged maintenance via a separate
restricted admin ingress/SSH tunnel; do not remove this block to expose admin APIs.

Test from outside the host:

```bash
curl --fail https://legal-api.yourwebsite.com/health/ready
```

## 8. Connect Vercel's existing website

Follow [the Node integration instructions](../integration/vercel/README.md).
Copy the two helpers into the WEBSITE repo, not into Vercel's public/static directory.
Add a `/api/legal-session` route that invokes the website's real existing session
verifier. This is the one integration point requiring code from your website repo.

In Vercel Settings > Environment Variables, set:

```dotenv
LEGAL_AI_API_URL=https://legal-api.yourwebsite.com
WEBSITE_ORIGIN=https://www.yourwebsite.com
WEBSITE_AUTH_SECRET=<same value as on Docker host>
WEBSITE_AUTH_ISSUER=main-website
WEBSITE_AUTH_AUDIENCE=legal-ai
```

Redeploy Vercel after changing environment variables. No secret gets a public/client
prefix. Python's `API_CORS_ORIGINS` must contain the exact website origin. Configure
the website's Content-Security-Policy `connect-src` to allow the legal API origin.

Only the small login assertion travels through Vercel. Chat streams, document
uploads and downloads go directly between browser and Python API using a 5-minute
bearer token kept in memory. This avoids Vercel function upload-size limits and
long-running OCR requests inside website functions. On website logout call the
client's `logout()` and clear private UI state.

External users get stable `website-...` chatbot IDs. Existing local chatbot accounts
are deliberately NOT automatically merged by email; migrate ownership explicitly
with a reviewed mapping if old accounts need to retain history.
New local passwords use bcrypt-sha256 and preserve long/Unicode suffixes. Existing
raw bcrypt hashes still verify for passwords up to 72 UTF-8 bytes. Existing users
with longer raw-bcrypt passwords need a password reset; the old hash cannot recover
or verify the discarded suffix. Website-authenticated users do not use these local passwords.

## 9. Populate the knowledge base

An empty deployment does not contain your existing legal knowledge. Restore the
reviewed DB/files or use the existing controlled KB ingestion/review workflow.
Validate source currency, jurisdiction, approval status and actual retrieval.
Keep `KB_AUTOMATION_ENABLED=false` until source configuration and review workflow
are confirmed on staging. Private user uploads must never become shared KB content.

## 10. Acceptance checks before real users

- Anonymous website user cannot obtain `/api/legal-session` tokens.
- Two real website accounts cannot read/delete each other's history, uploads or drafts.
- A fresh signed assertion works once; replay and wrong issuer/audience fail.
- Chat, SSE, sources/citations, drafting and every enabled export format work.
- A document above 4.5 MB uploads directly to the API, progresses and completes.
- Cancel/retry/restart behavior is visible; recently interrupted jobs may wait until
  their 90-second lease expires and recovery next runs.
- DELETE `/me/data` drains pending uploads, removes staged files and owned records;
  on a stopping job it returns a retryable error instead of claiming success.
- Website logout revokes the current chatbot access token; account switch clears UI.
- Backup/restore into DISPOSABLE DBs verifies both databases and persistent files.
- Provider outage, rate limiting and malware rejection produce usable UI messages.

## 11. Updates and rollback

Keep the previous image and a verified pre-migration backup. For an update, review
new migrations, set the new `IMAGE_TAG`, build, then repeat migration/index checks
and `up -d`. Health-check the new instance before re-opening traffic. Do not reuse a
release tag for different source code.

To roll back app code, set `IMAGE_TAG` to the previous locally available image and
use `docker compose ... up -d --no-build api worker`. Check DB schema compatibility
first: rolling back a Docker image does not undo migrations or restore deleted data.

## 12. What is still site-specific

The actual website repository, session verifier, production domain, database URLs,
Docker host and credentials were not provided. The helpers/configuration are prepared;
this repository alone cannot wire an unknown login implementation or publish a live
deployment. The final login adapter and production acceptance checks must run against
your actual website and infrastructure.

Official references:
- [Vercel Node.js handlers](https://vercel.com/docs/functions/runtimes/node-js)
- [Vercel function limits](https://vercel.com/docs/functions/limitations)
- [Docker Compose production](https://docs.docker.com/compose/how-tos/production/)
- [Docker env interpolation](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/)
- [Nginx proxy/stream buffering](https://nginx.org/en/docs/http/ngx_http_proxy_module.html)
