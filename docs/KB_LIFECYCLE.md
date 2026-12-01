# Knowledge-base ingestion and archive lifecycle

Principle: **nothing legal is ever hard-deleted.** A document stops being used by
changing its status; every change is reversible from a JSON backup, bumps the KB
generation (invalidating cached answers), and leaves the source PDF untouched.

## Statuses (all on `embeddings_metadata.metadata.*`)

| Field | Values | Meaning |
|---|---|---|
| `document_status` | `staging` → `active` → `superseded` | `staging`: written but unvalidated (never retrieved). `active`: retrievable. `superseded`: replaced/archived (never retrieved, never cited, never served from cache). Enforced in every retrieval path (`MongoVectorStore._document_status_filter` is not overridable by callers). |
| `review_status` | `approved`, `needs_review`, `rejected` | human/governance gate; retrieval requires `approved`. |
| `verification_status` | `verified`, `machine_verified`, `unverified` | `verified` = human-checked against the official source; `machine_verified` = automated cross-check against the official URL (`docs/SOURCE_VERIFICATION_CHECKLIST.md`). **Retrieval and the cache's source-status gate accept `verified` and `machine_verified`**; the golden-set invariant uses the same definition. |

Current KB (2026-10-08): 61,067 chunks; 60,671 active. Retrievable chunks by verification:
`verified` 41,967; `machine_verified` 897 (BNS Gazette 405, CGST Act 300, BSA Gazette 192).
`machine_verified` is a weaker assurance than human `verified` — see `docs/KNOWN_LIMITATIONS.md`.

## Ingestion (new or changed document)

1. Upload/automation writes chunks with `document_status=staging` under a new `document_id`.
2. Validation (`IndexingPipeline`): chunk count, embeddings, metadata, malware scan, jurisdiction metadata.
3. `activate_version(new, old)`: new → `active`, then old → `superseded` (in that order, so a crash
   leaves both briefly visible rather than neither).
4. `response_cache.bump_generation()` (strict in automation) and BM25/ANN metadata patched
   (`mark_document_status`).
5. Review queue: `scripts/kb_review_cli.py` (approve/reject), `kb_staged_version_review_cli.py`.
A crash leaves an inert `staging` copy; `scripts/recover_interrupted_reindexes.py` resumes.

## Archiving a document (the pattern used for the BNSS duplicate)

```bash
# 0. backup first
PYTHONPATH=. python scripts/backup_mongo.py --output storage/backups/mongo-pre-archive-<stamp>
# 1. preflight + dry run (identity, counts, health of the replacement/official sources)
python scripts/kb_bnss_duplicate_archive.py            # template script: copy and adapt keys
# 2. stop the API (it keeps its own copy of BM25/ANN metadata), then:
python scripts/kb_bnss_duplicate_archive.py --execute  # compare-and-set active→superseded, writes JSON backup,
                                                       # patches BM25/ANN caches, bumps KB generation
# 3. restart; verify with the golden set and the drill invariants
```
Rollback: `python scripts/kb_bnss_duplicate_archive.py --rollback <backup.json> --execute`
(only for a proven regression). Dry run without `--execute` just prints the plan.

**State to preserve (2026-10-08):** `bharatiya-nagarik-suraksha-sanhita-2023-dup`
(`document_id 742f2344-79ef-4e8f-b8e9-f0a3a21427b6`) — 374 chunks `superseded`;
official `BNSS_2023_Official_Gazette.pdf` 405/405 active/approved/verified;
`bnss-commencement-notification-so-848e-2024` active/approved/verified, no `section_number`.
Do not reactivate, delete or copy content from the duplicate. The Statement of
Objects and Reasons existed only in it; ingest the official Bill No. 173 of 2023 separately if needed.

## After any KB change

* generation bump (the scripts do it) → answer cache invalidated; serve-time source check is the backstop;
* run `python scripts/golden_set_runner.py` (and `LIVE_KB_TESTS=1 pytest tests/test_golden_set.py tests/test_schedule_forms_routing.py`);
* `GET /health/index-drift` (admin) – BM25 vs Mongo agreement; fix with `scripts/reconcile_indexes.py --apply`.
