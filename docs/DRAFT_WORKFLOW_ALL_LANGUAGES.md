# Draft workflow implementation — 10 October 2026

The shared workflow applies to the complete catalogue of **100 templates** and all **24 accepted language modes**. No template or language is excluded from the new intake, confirmation, editor, fact-preservation or review controls.

| Requested improvement | Implemented behavior |
| --- | --- |
| 1. Correct document selection | Recommendations require an explicitly named document, matching issue or requested outcome. Role, matter stage and broad domain alone cannot recommend unrelated documents. Multilingual intent extraction accepts catalogue values only with an actual input evidence quote. Divorce discovery asks about spouses' consent rather than substituting custody. |
| 2. Relevant questions | Open role/outcome questions replace unrelated alphabetic menus. Selected-template field labels retain their specific wording instead of borrowing a generic field's meaning. |
| 3. Confirmation before generation | Direct-name requests and discovery both stop at a factual summary. The document language can be selected before confirmation. Pleading discovery requires both state and district and retains details across separate replies. |
| 4. Factual accuracy | Explicitly labelled values override model extraction. Critical identity/contact/date/amount/particulars and numeric scalar values are retained with bounded matching. Edited phones, dates and amounts are validated; relative dates are not silently resolved by the editor. Unsupported jurisdiction, court-fee payment and timeliness assertions are replaced by confirmation wording. Generation instructions prohibit inferred religion, personal law, consent, finances, residence and evidence. |
| 5. Concise drafting | The generation prompt no longer requires a minimum word/page count. Automatic expansion is off by default. Exact repeated long paragraphs are removed without deleting short party/signature lines. |
| 6. Consistent presentation | Shared native labels, title/heading lookup, bold headings, Unicode-aware list indentation and RTL layout apply throughout the catalogue. Missing public vocabulary is translated from schema metadata, validated and cached; incomplete localization prevents a mixed-language generated/exported document. |
| 7. Editable preview and truthful badges | Review cards show unresolved details and audit excerpts. Source fields and document sections can be edited; body edits are saved locally without an additional model audit. Versions prevent stale edits overwriting newer changes, and current conversation memory stays synchronized. Verified-source/confidence badges appear only for actual verified evidence, never greetings or draft workflow messages. Native intake forms use structured field labels rather than English/Hindi text detection. |

## Language coverage

English, Hinglish, Hindi, Marathi, Gujarati, Bengali, Punjabi, Tamil, Telugu, Kannada, Malayalam, Odia, Urdu, Assamese, Nepali, Konkani, Maithili, Sanskrit, Dogri, Bodo, Sindhi, Kashmiri, Santali and Manipuri.

The public-vocabulary translator receives only fixed interface sentences, catalogue names, field labels, headings, role/stage labels and state names. It does **not** receive user field values, uploads or generated document bodies. Its persistent cache is under the configured operations directory in `draft_locale_cache/`; cache revisions and placeholder/script checks prevent stale or malformed label data from being treated as complete.

## Verification

- 686 targeted Python regression tests passed, covering drafting, discovery, conversation routing, exports, ownership, lifecycle, field editing and all-language policy checks.
- Catalogue-wide matrix checks iterate all 100 templates in each of the 24 language modes for confirmation, source-fact preservation, public localization and local preview text editing.
- PDF creation/text extraction passed in every one of the 24 language modes; fonts are available for every accepted script on this host.
- The frontend behavioral regression exercises native intake forms, source-field edits, section edits, version tokens, history/session isolation and evidence badges across all 24 modes.
- Real configured-provider checks passed for public vocabulary and template-specific field labels in Tamil, Assamese and Urdu. Provider contract tests for the full matrix use mocked translations; they prove coverage and validation behavior, not native linguistic accuracy.
- Changed Python modules pass Ruff; frontend JavaScript passes syntax/behavior checks.

## Practical limits

These checks do not certify every possible generated document or every machine translation as legally or linguistically correct. Native legal-language review remains appropriate, particularly for lesser-used language modes. The existing factual audit is heuristic; review excerpts are advisory, and an empty list is not proof of factual or legal correctness.

The additional full-document cloud audit was rejected by automatic approval review because it would send sensitive document/fact payloads again. It was replaced with local safeguards and preview review; no such additional audit was added.

No browser connection was available for live visual UI inspection. Editor behavior was exercised through the real JavaScript in a DOM test harness; PDF exporters were exercised separately. Local server readiness and served assets are checked after loading the changes.
