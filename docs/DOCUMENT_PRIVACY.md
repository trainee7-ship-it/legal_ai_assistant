# Uploaded documents: retention and deletion

This describes what happens to a document a person uploads for analysis or
question answering, what "delete" removes, and what it cannot.

## Lifetime

| Upload | Default lifetime | Setting |
| --- | --- | --- |
| Signed-in user's document | Kept until the owner deletes it | `USER_UPLOAD_RETENTION_DAYS` (0 = no limit) |
| Anonymous / session-only upload | Expires after 24 hours | `SESSION_UPLOAD_RETENTION_HOURS` |
| Failed or cancelled upload job (staged file) | 2 hours | `UPLOAD_JOB_RETENTION_HOURS` |

`DOCUMENT_RETENTION_ENABLED=false` turns automatic expiry off entirely. A
background sweeper (`DocumentRetentionScheduler`, every
`DOCUMENT_CLEANUP_INTERVAL_MINUTES`, default 30) removes expired documents and
retries any deletion that previously left work behind. The document list shows
each temporary upload's `expires_at`.

The 24-hour default deliberately applies **only** to uploads with no signed-in
owner. It is not imposed on persistent user documents.

## What deleting a document removes

`DELETE /documents/{document_id}` (owner or owning session only):

1. withdraws every chunk from retrieval immediately (`document_status="deleting"`
   in MongoDB and in the in-memory BM25 and ANN indexes);
2. deletes the indexed text and embeddings;
3. deletes the document's version-ledger rows;
4. deletes any stored formatted transcript;
5. deletes cached analyses and per-section results (Redis);
6. deletes the uploaded file from disk;
7. deletes the document record, last;
8. removes the document from the conversation's list of uploads.

Every step is idempotent. If any required step fails, the API answers **503**
(`document_cleanup_incomplete`) and does **not** report the document as deleted.
The document is already unreachable, its record stays marked
`deletion_state="partial"` with the failed step names, and both the user (by
retrying) and the sweeper complete it later. Deleting a document that is already
gone returns 404.

## What it cannot remove

* **Backups and snapshots** of MongoDB, Redis, PostgreSQL or the upload
  directory, taken before deletion, until they age out under your backup policy.
* **Application and audit logs.** These record the document id, the acting user
  and counts. They never contain document text or question text.
* **Copies held by an external provider.** When enabled, page images may be sent
  to the vision-OCR provider and document text to the language-model provider.
  Their retention follows their own terms. Set `OCR_EXTERNAL_VISION_ALLOWED=false`
  to keep scans off the external vision provider; low-confidence pages are then
  flagged instead of sent out.
* **Cache entries on other nodes** that were never reachable by the deleting
  node. They expire on `DOCUMENT_ANALYSIS_CACHE_TTL_SECONDS` (7 days default).

## Prompt-injection handling

An uploaded document is treated as untrusted data. Text that looks like an
instruction to the AI is, by default, left in place, fenced as data, and
disclosed in the result's `limitations`; the legal text around it is analysed
normally. `DOCUMENT_INJECTION_POLICY=exclude` withholds just the flagged
paragraphs (and says so); `reject` refuses the whole document.
