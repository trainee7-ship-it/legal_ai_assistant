# Source-code handover — 12 October 2026

This delivery contains application source, tests, locked dependencies and setup instructions. It does not contain API keys, user accounts, chats, uploads, database backups, model weights or the existing legal knowledge base. An empty database is expected on a new installation; do not treat an empty-KB refusal as a successful legal-answer demo.

## Clean installation (Docker recommended)

Install Docker with Compose. Run these commands from the extracted project root in PowerShell:

```powershell
Copy-Item .env.example .env
```

Edit `.env` before starting:

- Set a new `POSTGRES_PASSWORD` and use the same password in `POSTGRESQL_URL`.
- Generate separate random values for `JWT_SECRET_KEY` and `SECRETS_ENCRYPTION_KEY` (at least 32 characters); never use the example placeholders.
- Set the chosen `LLM_PROVIDER` and its own API key (the example uses `groq` and `GROQ_API_KEY`). Provider keys are supplied separately by the recipient.
- Keep `ENVIRONMENT=development`, `VECTOR_SEARCH_BACKEND=local`, `LLM_TIMEOUT=45`, and `GENERAL_KNOWLEDGE_FALLBACK_ENABLED=false` for the local demo.
- Keep the example Docker hostnames: `mongo`, `redis`, and `postgres`. These resolve inside the Compose network.

```powershell
docker compose build api worker
docker compose up -d mongo postgres redis
docker compose run --rm api python scripts/apply_postgres_migrations.py
docker compose up -d api worker
Invoke-RestMethod http://localhost:8000/health/ready
```

If the database is still starting, wait for its health check and retry migrations. Open `http://localhost:8000/`; create a new account through the UI. Readiness must return HTTP 200 before the demo. Restart with `docker compose restart api worker`; verify login and history remain available.

For native Windows installation, use [WINDOWS_SETUP.md](../WINDOWS_SETUP.md). Install Python 3.12 and `uv`; run `uv sync --locked --all-extras`. Override the database hosts in `.env` with `127.0.0.1` (or the recipient's actual hosts), apply `scripts/apply_postgres_migrations.py`, then use `scripts/run_api.ps1 -Validate`. OCR/PDF exports also need the native dependencies documented there. The first embedding-model download needs internet access and disk space; model weights are not bundled.

## Populate the shared legal knowledge base

Copying PDFs into a folder alone does not index them. Private chat uploads via `/upload` do not populate the shared KB either.

1. Obtain the required PDFs from official government sources. Record the exact source URL, Act/version, jurisdiction and applicable dates. Start with a small reviewed set relevant to the recipient's demo; do not restore personal user databases as sample data.
2. Create a fresh admin account locally using the supported provisioning script:

   ```powershell
   docker compose exec api python scripts/create_privileged_user.py --email admin@example.com --password "REPLACE_WITH_A_NEW_STRONG_PASSWORD" --full-name "KB Reviewer" --role admin
   ```

3. Log in with `POST /login` and use the returned access token as `Authorization: Bearer <token>`. In development the API request schemas are available at `/docs`.
4. Upload each official PDF using `POST /admin/knowledge-base/upload`, multipart `file` plus `jurisdiction_metadata`. Use the schema and examples in [ADMIN_RUNBOOK.md](ADMIN_RUNBOOK.md). Missing jurisdiction/provenance goes to review; do not claim human verification until a named reviewer checks the source.
5. Check `GET /admin/knowledge-base/status` and `GET /admin/knowledge-base/staging`. Resolve review issues; approve a reviewed staging record using `POST /admin/knowledge-base/staging/{staging_id}/approve`. The indexing worker must finish before testing retrieval. Malware scanning must have working signatures; resolve scanner errors instead of bypassing the gate.
6. Search for a provision actually present in the PDF with `POST /search`. Confirm the correct Act, page and source status, then ask the same question in chat. Also ask about an unavailable provision and confirm the app clearly states that verified context is missing.

Do not promise that the developer's current corpus ships with the source package. If an existing corpus is separately agreed for transfer, supply an approved KB-only export with a source manifest and restoration instructions; keep user/chats/uploads databases out of it.

## Supported scope and known limitations

- Draft registry: 100 templates; `/draft-templates` is the current authority.
- Fully localized drafting: English, Hinglish, Hindi, Marathi, Gujarati, Bengali, Punjabi, Tamil, Telugu, Kannada, Malayalam, Odia and Urdu (13 languages).
- Partial/body-only drafting: Assamese, Nepali, Konkani, Maithili, Sanskrit, Dogri, Bodo, Sindhi, Kashmiri, Santali and Manipuri (11 languages). Body generation may use the requested language; fixed wording may remain English. These are not fully localized languages.
- Automated tests do not certify legal accuracy. Qualified legal review remains pending; use [LEGAL_REVIEW_CHECKLIST.md](LEGAL_REVIEW_CHECKLIST.md) before describing answers as legally reviewed.
- General-knowledge fallback is disabled. Missing verified sources should be disclosed rather than filled with uncited legal answers. Provider outages can produce a disclosed extractive response.
- Existing corpus gaps and production-only requirements are recorded in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md). Source handover is not public-deployment approval.

## Acceptance and checks

```powershell
uv sync --locked --all-extras
uv run python -m ruff check app tests
uv run python -m ruff format --check app tests
uv run python -m mypy app
powershell -ExecutionPolicy Bypass -File scripts/run_tests.ps1
node tests/frontend_session_regression.cjs
```

Live acceptance on the recipient's configured instance: login → ask a question supported by the sample KB → ask “Which court should I approach?” → ask “Hindi mein short batao” → change topic → create a draft → change one supplied fact → download PDF/DOCX → restart → confirm history. Check that edits survive export and unsupported questions do not invent citations. A second account must not access the first account's session or uploads. Record the actual answers and export results; offline tests are not a substitute for this live check.

## Exact source package

Run `python scripts/package_source_handover.py` to create an allowlisted source ZIP under `output/handover/`. It includes a SHA-256 manifest for every file and the Git base revision/worktree status. The ZIP is a snapshot of the current source, including new source files; it does not claim to be a committed release. Send its adjacent `.sha256` checksum with it. The recipient should check the checksum before extracting.

Existing uncommitted work must be reviewed before a release commit/tag is made. Preserve that work; do not discard it or claim that the package corresponds to an unchanged Git HEAD.

For this handover's current automated evidence, see [HANDOVER_VALIDATION.md](HANDOVER_VALIDATION.md). Earlier production/readiness reports describe their dated snapshots, not the current worktree or a newly tested deployment.
