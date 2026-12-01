# Handover validation — 12 October 2026

Scope: current source-code snapshot and local automated checks. No deployment, recipient clean-machine boot, real-provider chat or lawyer review is claimed.

| Check | Result |
| --- | --- |
| Ruff lint (`app`, `tests`, source packaging script) | PASS |
| Ruff format (same scope) | PASS |
| Strict mypy (`app`) | PASS — 308 source files |
| Locked dependency metadata (`uv lock --check --offline`) | PASS — 190 resolved packages |
| Installed dependency compatibility (`uv pip check`) | PASS — 186 installed packages |
| Frontend session regression | PASS — reload, auth/history, explicit resume, upload reset, jurisdiction handling and 24-language preview controls |
| Full pytest suite | PASS ? 5,557 passed, 71 skipped, 1 xfailed (346.14 seconds) |
| Source archive integrity/exclusions | PASS ? archive CRC, every file SHA-256, archive checksum and required-file/data-exclusion checks |

Local demo config now uses a 45-second per-provider timeout, a 150-second chat request budget and a 180-second client timeout. General-knowledge fallback is disabled. The distributable `.env.example` selects local retrieval; production Compose still requires Atlas.

Full pytest uses a fresh workspace-local `--basetemp` because the host's default pytest temp folder has an access-permission problem. Network-backed integration/live-KB tests are opt-in; skipped tests must not be represented as passed live acceptance.

Remaining recipient acceptance: follow [SOURCE_HANDOVER.md](SOURCE_HANDOVER.md) to boot against fresh services, populate a reviewed sample KB, run the live follow-up/draft/edit/export flow and verify restart persistence. Qualified legal review and the eleven body-only drafting languages remain explicitly pending/partial.
