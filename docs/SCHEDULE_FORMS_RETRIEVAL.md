# BNSS First Schedule and Second-Schedule forms: retrieval

## What was wrong

Audit of the official `BNSS_2023_Official_Gazette.pdf` chunks (405, all
active/approved/verified):

* All **58 forms** and the **First Schedule** table are present and the row
  text is clean (e.g. `103( 1) Murder. Death or imprisonment for life and fine.
  Cognizable. Non-bailable. Court of Session.`).
* But the chunks carry **no Schedule/form identity**: `section_number` is empty
  or wrong, `chapter` is `XXXIX` for the whole First Schedule, and rows share
  2400-character chunks with ~20 other rows. A natural-language question such
  as "Which court tries section 103 offences per the BNSS First Schedule?" had to
  beat operative-section lookalikes on similarity, and sometimes lost (observed
  refusal 2/5).
* Two further defects surfaced while fixing it: the grounding checks rejected a
  *correct* LLM answer ("Section 103 … Court of Session") because the schedule
  chunk has no section number and its text never says "section 103"; and the
  extractive fallback quoted the *start* of the chunk (rows for s.90) instead of
  the requested row.

## Fix (no data was changed)

`app/rag/schedule_forms.py` parses explicit identifiers and
`MongoVectorStore.find_schedule_form_chunks` fetches the exact official chunk by
matching the row/form header in the chunk text:

| Query shape | Route |
|---|---|
| `BNSS Form No. 12`, `Form 12 of the Second Schedule of BNSS` | Form 12 |
| `Which BNSS form is the warrant of arrest?` | title match against the 58 official titles (`app/rag/bnss_forms.py`); genuine title ties (Forms 18/48) return both |
| `BNSS Form 99` / `Form 0` | `invalid_form` → retrieval returns **nothing** → strict-RAG refusal |
| `… BNSS First Schedule … section 103`, `Is BNS section 303(2) cognizable/bailable?`, `which court tries BNS section 64` | First-Schedule row for that BNS section (several sections allowed) |
| `Explain the BNSS First Schedule` / `Second Schedule` | the schedule's heading/explanatory-notes chunk |
| `Form 16`, `form 12 for a visa`, `Which court tries BNSS section 482`, `Explain section 103 of the BNS` | **not routed** (no BNSS context / operative-section question) |

Guarantees: lookups apply the standard lifecycle gate (`document_status` forced
to `active`, `review_status=approved`, `verification_status=verified`), exclude
notifications, and identify the Act by a whitespace-tolerant name pattern
because the Gazette's `act_name` is mangled by PDF extraction. The archived
duplicate (`document_id 742f2344-…`) is superseded and therefore cannot match
even if a caller asks for it. A chunk that *begins* mid-number (`143( 3)` cut to
`3( 3)`) is not accepted as a row for section 3.

Chunks overlap, so a row usually appears in two chunks: the one with the most
text from the row onward is returned (a second only if the first is short).

Citation: the source label is `<Act> — First Schedule, entry for section 103
(BNSS_2023_Official_Gazette.pdf)` / `… Second Schedule, Form No. 12 (…)`; the
First-Schedule section is carried in `SourceCitation.schedule_ref/schedule_rows`
and is deliberately **not** written into `section` (it is a BNS section, not a
BNSS section). `validate_grounding` and the answer-quality gate treat
`schedule_rows` as support for that BNS section number.

## Acceptance criteria and evidence

| Criterion | Result |
|---|---|
| all 58 forms discoverable by number from the official Gazette only | 58/58 (`tests/test_schedule_forms_routing.py`, `LIVE_KB_TESTS=1`) |
| every form findable by its own official title | 58/58 |
| critical Schedule question passes repeatedly | see the golden-set run in the readiness report (`GS-SCH-01` 10 repetitions) |
| nothing depends on the archived duplicate | live test: 0 duplicate chunks, all `active` |
| wrong-statute / unsupported synthesis | answer must cite the Gazette Schedule entry; checked by golden checks |

## Re-ingestion / rollback

Not required. If the Gazette is ever re-ingested, the routing keeps working
because it matches text, not stored schedule metadata. To strengthen it later,
add `metadata.instrument_part`/`form_number` during ingestion (new field,
additive; back up first with `scripts/backup_mongo.py`).

## Limitations

* Row text is the PDF's column-flattened text; multi-line rows are quoted as
  extracted, so the fallback answer reads like a table row, not a sentence.
* Part II of the First Schedule (offences against other laws) has no per-section
  routing; those questions use normal retrieval.
* "Form N" is only routed with BNSS context (the Act is named or the Second
  Schedule is). A bare "Form 12" is ambiguous by design.
