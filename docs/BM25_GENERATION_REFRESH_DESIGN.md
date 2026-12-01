# BM25 generation refresh: current behaviour and an atomic-swap proposal

Status: **proposal only. Nothing in this file is implemented, and it changes
stale-index semantics, so it needs explicit approval before any code is written.**

## Current behaviour (implemented, 2026-10-13)

`BM25Index.ensure_current_generation()` runs before every lexical leg.

1. Reads `legal:kb-generation` from Redis.
2. If it differs from the generation the in-memory index was built for (or no
   index exists), it takes `self._lock` and rebuilds from Mongo
   (`_rebuild_from_mongo`). Every concurrent request queues behind that lock.
3. `_kb_generation` advances only after a successful rebuild. A failed rebuild
   raises; the lexical leg catches it and returns no keyword results. The
   previous snapshot is never served as current.
4. The snapshot pickle is written in the background from the immutable
   snapshot, so the disk write is not part of the blocking window.
5. Startup now calls `ensure_current_generation()`, so the first request after
   boot does not pay for it.

Why blocking: BM25 `metadatas` carry approval status, `document_status`,
effective/repeal dates and ownership. A stale snapshot could return a
superseded or unapproved provision. The existing design prefers *no* keyword
results over stale ones.

### Measured cost of one mid-run refresh (63,477 chunks, 2026-10-13)

| Part | Time |
|---|---|
| Mongo fetch of `_id`, `text`, `metadata` for every chunk | about 1.6 s |
| `_set_corpus` with term-count reuse for unchanged `(id, text)` | about 1.4 s |
| Remaining orchestration | about 0.4 s |
| **Blocking total** | **about 3.4-3.5 s** |
| Snapshot write (now off the blocking path) | about 2.3 s |

A refresh also stalls the event loop for up to about 0.5 s (unattributed).
Cold build with no prior index is about 14 s. Loading from the disk pickle is
about 13 s, because only texts are persisted and everything is re-tokenised.

### Frequency

`KB_AUTOMATION_ENABLED=false` in `.env`, so there is no periodic bumper.
`bump_generation()` is called from `kb_ingestion_service`, `incremental` reindex
and `admin_operations`, i.e. on document publication events. Redis held 639
at 12:01 and 639 about 20 minutes later. Lifetime increments are known (639);
a per-day rate is not, because nothing timestamps them.

## Proposal: build-aside, atomic swap, with a consistency fence

Goal: remove the ~3.5 s request stall **without** serving metadata older than
the generation that was current when the request began.

1. The generation check stays on the request path. A request that observes a
   generation `G` newer than the loaded index's generation `L` must not use the
   loaded index unless condition (3) holds.
2. On first observing `G > L`, start one background build (single-flight)
   into a *new* `_Snapshot` object. Serving continues from `L`'s snapshot only
   under condition (3).
3. **Fence:** the old snapshot may be used only if no retrieval-relevant change
   has occurred between `L` and `G`. That requires the bumper to say *what*
   changed, not just that something did. Concretely, `bump_generation()` (or its
   callers) would publish a monotonic change log entry:
   `{generation, kind: "additive" | "metadata" | "removal", chunk_ids|source_document}`.
   - `additive` only (new chunks): the old snapshot is a strict subset of the
     truth and every chunk in it is still valid. It may be served while the new
     one builds. Newly ingested chunks are already added incrementally by
     `add_or_update_chunks`.
   - `metadata` or `removal` (approval, supersession, repeal, date change,
     delete): the old snapshot can contain invalid entries, so requests must
     keep blocking (today's behaviour), or the change must be applied to the old
     snapshot in place before the request proceeds (`mark_document_status`,
     `remove_by_source` already do this for known paths).
4. Swap: assign `self._snapshot = new` and `self._kb_generation = G` in one
   statement. Readers already capture `self._snapshot` as one immutable tuple,
   so no reader can observe a half-built index.
5. If the build fails, keep blocking semantics: raise, return no lexical
   results, do not advance `_kb_generation`.

### Consistency requirements that must hold before approval

- Every code path that bumps the generation must classify its change (an
  unclassified bump defaults to "blocking").
- A change classified `additive` must genuinely be additive: re-ingesting a
  document that supersedes an old version is *not* additive.
- ANN (`LocalAnnIndex`) already serves a stale-but-loaded index while it rebuilds
  in the background, so the two lexical/dense legs are already asymmetric; the
  proposal would narrow, not widen, that asymmetry. That existing ANN behaviour
  should be reviewed with the same fence.
- Tests required: removal/supersession bump must still block; additive bump must
  not; a failing build must not advance the generation; concurrent readers during
  a swap never see mismatched ids/texts/metadata.

### Cheaper options that keep today's semantics (no approval needed, not done)

- Persist term-count dictionaries (not only texts) so boot/disk loads stop
  re-tokenising (13 s to a few seconds).
- Fetch `text` only for chunks whose `(id, text-hash)` changed; the ~1.6 s fetch is
  dominated by transferring text for 63k chunks that mostly did not change.
  This needs a per-chunk content hash or version stamp in Mongo, which is a
  schema addition.
