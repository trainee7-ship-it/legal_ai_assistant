# Answer-cache isolation and invalidation

**Guarantee:** a cached answer for one statute is never served as the answer to a
question about another statute, and never replayed if any source it cites is no
longer active, approved and verified.

## Root cause that was fixed (2026-10-08)

`ResponseCache` (`app/cache/response_cache.py`) bucketed entries by *language +
intent* only (section-citation intents also by section number and Act). A
question such as "BNS commencement date" and "BNSS commencement date" are the
same intent, so they shared one bucket; the bucket is searched by embedding
similarity (threshold 0.90) and the two Act names embed almost identically, so
BNSS's cached answer — and its sources — were served for BNS.

## How isolation works now

| Layer | Where | What it does |
|---|---|---|
| Canonical scope in the key | `app/cache/statute_context.py`, `ResponseCache._keys` | Every bucket/entry key includes the statute identity named in the query (`BNS`, `BNSS`, `BSA`, `IPC`, `CRPC`, …) plus any Schedule/Form identifier. Recognises abbreviations, full names, dotted forms (`B.N.S.S.`), case/punctuation variants and Devanagari. A query that names no statute has scope `none` and can only ever see other no-statute entries. Section-citation queries keep their crosswalk-aware identity (`IPC 420` ≡ `BNS 318`). |
| Stamp on the entry | `ResponseCache.store` | `statute_scope`, `kb_generation`, `policy_version` are stored with the answer. |
| Re-validation on every hit | `ResponseCache._entry_is_servable` | Rejects (→ normal retrieval) when: policy version differs; KB generation differs; stored scope ≠ query scope; any cited source belongs to a recognised statute the query did not name, or none belongs to the statute it did name; any cited `source_document` has **no** chunk that is `document_status=active` + `review_status=approved` + `verification_status=verified` (`app/cache/source_status.py`, fails closed if Mongo is unreachable). |
| Generation | `legal:kb-generation` (Redis) | Folded into every key; `bump_generation()` makes all earlier entries unreachable. The stored stamp is checked independently of the key. |
| Policy version | `ANSWER_CACHE_POLICY_VERSION` (now `answer-policy-v20`) | Code-owned. Entries written before v18 have no scope stamp and live under older key prefixes, so they are unreachable. Nothing is deleted; entries age out by TTL. |

Degraded (extractive-fallback) answers are cached for at most
`DEGRADED_ANSWER_TTL_SECONDS` (300 s) so a provider outage does not leave a
poorer answer sticky for 24 h–7 d.

## Invalidation / migration

* **Deploy of this change:** automatic — the policy version bump orphans every
  legacy entry. No manual flush is required. To be explicit anyway:
  `POST /admin/cache/flush` (admin) or `python -c "…bump_generation()"`.
* **KB content or status change** (ingest, archive, supersede, rollback): the
  scripts call `response_cache.bump_generation()`; the serve-time source check
  is the backstop if a manual database edit forgot to.
* **Rollback of this release:** older code ignores the new stamps and uses its
  own key prefix, so rolling back is safe; entries written by the new code are
  simply unused.

## Observability

Counters: `response_cache_hit`, `response_cache_miss`, `response_cache_rejected`,
`response_cache_rejected_{policy_version,generation,scope_mismatch,foreign_statute,no_source_in_requested_statute,source_status}`,
`cross_statute_cache_rejection`, `kb_generation_bumps`. Gauge: `kb_generation`.
Log event: `response_cache_entry_rejected reason=…` (no question text).
**Any non-zero `cross_statute_cache_rejection` means the second line of defence
fired — investigate which entry was mis-keyed; users were not affected.**

## Tests

`tests/test_cache_statute_isolation.py` (45 tests): BNS↔BNSS in both orders, cold
and warm, abbreviation/full-name/case/punctuation variants, section-specific
queries, schedule/form ids, tampered scope, legacy entries, superseded source,
generation change, 100-way concurrent mixed-statute lookups, concurrent stores,
Redis down, Mongo down. The embedder in those tests is deliberately hostile
(every text embeds identically, cosine = 1.0), so isolation can only come from
the scope/validation logic. `tests/test_fallback_cache_safety.py` covers the
rate-limited-LLM + poisoned-cache path end to end.
