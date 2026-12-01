# Backup, restore and rollback runbook

## State inventory

| State | Where | In Mongo backup? | Recovery |
|---|---|---|---|
| Documents, chunks, embeddings, statuses/approvals, versions, users, chats, queue/state | MongoDB `embeddings_metadata`, `document_versions`, `uploaded_documents`, … (39 collections, ≈1.1 GB, 96k docs) | **Yes** | restore |
| Chat turns, JSON payloads | PostgreSQL (`ai_chat_turns`, 5.8k rows) | No (use encrypted bundle) | `backup_encrypted.py restore` |
| Source PDFs | `storage/knowledge_base/` (+ `uploads/`, `archive/`) | **No** | file-level backup / re-download from official URL |
| Retrieval caches: BM25 `storage/bm25_index/index.pkl`, FAISS `storage/local_ann_index/` | disk | No – **derived** | rebuilt from Mongo (`scripts/reindex.py`, `scripts/ann_maintenance.py`); keyed by KB generation, rebuilt automatically when stale |
| Answer / retrieval cache, KB generation counter, rate limits, sessions | Redis | No – ephemeral | none needed; after Redis loss the cache re-warms. Losing the generation counter is safe (entries carry their own stamp + source-status check) |
| Configuration / secrets | environment / secret manager | – | **Owner**: keep them in the secret manager, not in the backup |

## Backup

```bash
# 1. consistent, encrypted, verifiable bundle of Mongo + Postgres (recommended; ≈2.5 min, 610 MB at current size)
export BACKUP_ENCRYPTION_KEY=...            # from the secret manager; keep OUT of the backup store
python scripts/backup_encrypted.py backup --out storage/backups/app-$(date +%Y%m%d).laibk
python scripts/backup_encrypted.py verify --bundle storage/backups/app-<date>.laibk

# 2. plain checksummed Mongo-only backup (≈20 s) – good before risky KB operations
PYTHONPATH=. python scripts/backup_mongo.py --output storage/backups/mongo-<stamp>
python scripts/verify_mongo_backup.py storage/backups/mongo-<stamp>
```
Also snapshot `storage/knowledge_base/` and `storage/uploads/` (file backup).
Take a backup **immediately before** any KB archive, ingest, re-index or release.

**Recommended schedule / objectives** (assumptions — the owner must confirm):
daily encrypted bundle + hourly Mongo-only incremental where the platform supports
oplog/point-in-time; retain 7 daily / 4 weekly / 12 monthly, copy off-host.
RPO ≈ backup interval (24 h with daily only; ≤ 1 h with PITR). Measured RTO for
the Mongo layer at today's size: restore ≈ 40 s + verify 10 s; add index rebuild
(ANN/BM25 ≈ minutes) and re-warm ⇒ **RTO ≈ 15–30 min** for a data-only incident
on existing hardware, longer for full environment rebuild.

## Restore (always rehearse into a scratch database first)

```bash
# Rehearsal – never touches live data; fails if the backup is corrupt
PYTHONPATH=. python scripts/restore_mongo_backup.py --backup storage/backups/mongo-<stamp> \
    --target-database legal_ai_restore_drill --dry-run
PYTHONPATH=. python scripts/restore_mongo_backup.py --backup storage/backups/mongo-<stamp> \
    --target-database legal_ai_restore_drill
MONGODB_DATABASE=legal_ai_restore_drill PYTHONPATH=. python scripts/create_indexes.py

# Full automated drill (backup -> verify -> restore to scratch -> compare -> report)
PYTHONPATH=. python scripts/backup_restore_drill.py --out-dir .tmp/prod/drill
```
Real recovery into the live database (application **stopped**; owner approval):
```bash
PYTHONPATH=. python scripts/restore_mongo_backup.py --backup <root> \
    --target-database legal_ai_assistant --allow-live-database --drop
python scripts/create_indexes.py
# then: delete derived caches so they rebuild from the restored data
rm -rf storage/bm25_index storage/local_ann_index        # (move aside, don't delete, if unsure)
python -c "import asyncio;from app.cache.response_cache import response_cache;asyncio.run(response_cache.bump_generation())"
```
Safety rails in the tool: target database is mandatory; the live database needs
`--allow-live-database`; the backup is checksum-verified before any write; a
non-empty collection is skipped unless `--drop`; counts are compared with the
manifest after each collection (exit 2 on mismatch). Encrypted bundle restore
(`backup_encrypted.py restore`) refuses a non-empty target without `--drop` and
verifies counts.

## Validation after any restore

```bash
PYTHONPATH=. python scripts/backup_restore_drill.py   # prints the invariants, or compare by hand:
```
* BNSS Gazette `BNSS_2023_Official_Gazette.pdf`: 405 chunks, all active+approved+verified.
* Commencement notification `bnss-commencement-notification-so-848e-2024`: active, approved, verified, no `section_number`.
* Archived duplicate `document_id 742f2344-79ef-4e8f-b8e9-f0a3a21427b6`: 374 chunks, **all `superseded`, 0 active**.
* `GET /health/ready` → 200, `index_available: true`; `python scripts/golden_set_runner.py --category commencement first_schedule_court_classification forms`.

## Drill evidence (2026-10-08, this machine, no live data modified)

Backup 20.3 s → 39 collections / 96,351 documents / 1.13 GB; verify 9.9 s (SHA-256 + BSON decode);
restore into scratch DB `legal_ai_restore_drill_20261008t074136z` 38.2 s; **0 count mismatches,
0 KB-invariant differences, 200/200 sampled chunks identical (text + metadata + embedding length)**;
Gazette 405/405, notification intact, duplicate 374 superseded / 0 active.
Encrypted bundle (Mongo + Postgres): created 2 m 24 s, 609,554,251 bytes, 96,367 Mongo docs + 5,816
PG rows, `verify` OK. Report: `.tmp/prod/drill/drill-report-20261008T074136Z.json`.
The scratch database was **kept** (inspectable); remove deliberately with the
`scratch_cleanup_command` in that report. **Not exercised here (needs external infra):**
restore onto a different host/Atlas cluster, Postgres restore into a scratch Postgres,
Atlas Search vector-index rebuild.

## Migrations

Schema/index changes are ordered scripts: `scripts/migrate_phase2.py`,
`migrate_phase2_governance.py`, `migrate_phase3.py`, `scripts/apply_postgres_migrations.py`,
`scripts/create_indexes.py` (idempotent; `docker-compose.production.yml` runs a
`migrate` service that must complete before the API starts). This release adds **no
schema change and no data migration**: the cache policy-version bump orphans old cache
entries (nothing deleted) and Schedule/form routing reads existing chunks.

## KB archive rollback (BNSS duplicate) – reference only

Archived 2026-10-08: document_key `bharatiya-nagarik-suraksha-sanhita-2023-dup`,
374 chunks `superseded`, nothing deleted. **Do not run unless an archive regression
is proven.** Dry run (verified harmless): 
`python scripts/kb_bnss_duplicate_archive.py --rollback .tmp/bnss_duplicate_archive_backup_20261008T055356Z.json`
→ "rollback: 374 chunks -> document_status 'active'". Execute only with `--execute`, server stopped,
owner approval; it also bumps the KB generation.

## Partial-failure behaviour

* Ingestion/re-index: new version is written as `staging`, validated, then activated; a crash leaves an inert
  staging copy (`recover_interrupted_reindexes.py`). The archive script takes a JSON backup first and uses
  compare-and-set per chunk, so a failure before the write changes nothing (observed once during the BNSS archive).
* Restore: collection-by-collection with a count check; re-running is safe (skips non-empty collections).

## Escalation

1. On-call engineer → data owner (rollback owner) within 15 min for any data-integrity doubt.
2. Stop the API (`docker compose stop api worker`) before any live restore.
3. Legal owner informed if any answer may have been served from a wrong or inactive source.
