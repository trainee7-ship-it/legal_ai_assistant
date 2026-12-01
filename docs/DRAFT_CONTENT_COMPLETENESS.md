# Content completeness, 12 October 2026

The shared policy applies to the full catalogue and all 24 supported language
modes. Page length follows substantive content; typography and pagination are
unchanged by these content checks.

1. The confirmation summary asks for missing background, chronology, earlier
   actions/responses and available supporting documents. These are optional
   additions to the existing required party, fact and relief fields. Users can
   state that none apply or deliberately continue with a brief draft. Field
   questions and controls use the same public-label translation system.
2. Generation requests a clear chronology and distinct factual paragraphs,
   retaining the supplied degree of certainty and integrating source fields.
3. Coverage follows the template's populated fields. Agreements explain only
   supplied obligations, dates and termination terms; other documents cover
   relevant background, events, prior actions, evidence and requested outcome.
4. Local checks measure substantive text density across scripts and look for
   omitted numeric/identifier anchors in narrative source fields. A brief
   draft with sufficient supplied information, or an omitted source anchor,
   gets at most one bounded revision using the original generation prompt.
   No completed document is sent to an additional cloud auditor. A failed,
   timed-out, wrong-language or worse-coverage revision retains the first
   usable draft. Existing factual-integrity guards still run afterward.
5. Approximately one substantive page is a soft quality target when facts
   support it. There is no page ceiling. Sparse information must not cause
   invented facts, generic legal essays, enlarged fonts or repeated prose.
   Resignation, leave, certificate and acknowledgment applications may remain
   naturally short. Source omissions remain reviewable even in short types.

Completeness metadata includes `content_status`, `content_missing_fields` and
localized `content_questions`. The preview displays these questions and brief
or source-coverage findings; source-field edits recompute them. This is a local
heuristic check, not proof of full semantic, legal or linguistic correctness.
Numeric anchors alone cannot verify every qualitative detail or date relation.

Consequences are not added to gain length where impact intake is absent.
Payment-status intake is narrative data and is not appended verbatim under a
long question label in the document. Duplicate recipient prefixes are avoided.

Validation: **825 tests passed**, Ruff passed, and the JavaScript regression
passed in all 24 modes. Catalogue/locale tests cover the shared schema; focused
tests cover rich-source revision, sparse-source/no-padding behavior, short
exceptions, native digits, failed revision preservation and unsupported harm.

Two real drafting-provider runs used fictional, detailed source facts. After
local factual/format guards, the English sample has 357 words and two pages;
the Hindi sample has 373 words and two pages. All four pages were visually
checked. These are examples, not a guarantee that every future input will
produce a full page. The local sample process disabled advisory statutory
retrieval without changing `.env`, database settings or application defaults.
