# Draft engine release status — 2026-10-05

## Decision

The draft engine is staging-ready for the 13 fully localized languages, but the complete
24-language/100-template matrix is not release-green. A release must not label the eleven
body-only languages as fully localized until a native legal-language reviewer approves their
fixed terminology.

## Evidence

- Registry: 100 YAML templates.
- Focused automated suite: 635 passed.
- Deterministic template/language matrix: 2,400 cases; 1,300 passed and 1,100 failed.
- All 1,100 generation failures are the 100 templates × 11 body-only languages and are
  language-quality failures (English structural prose leakage), not crashes.
- Matrix generation errors: 0.
- Report: `output/draft-matrix/implementation-20261005/report.md`.

The export smoke report is also retained in the same result set. Warnings/failures in the
body-only languages are a release gate, not something to suppress.

## Completed work

1. The product distinguishes fully localized and body-only languages and warns users before
   generation.
2. Discovery no longer injects an English paragraph when a detailed translated description
   is unavailable; it uses the safe localized document title where one exists.
3. A registry-driven matrix covers every template and accepted language, with PDF/DOCX/TXT/RTF
   export smoke coverage.
4. Draft QA output is separate from the general 100-question legal-Q&A result set.
5. README and API integration documentation state the current 100-template count and the
   localization boundary.

## Remaining release gate

For Assamese, Nepali, Konkani, Maithili, Sanskrit, Dogri, Bodo, Sindhi, Kashmiri, Santali and
Manipuri, obtain reviewed translations for:

- the closed section-heading registry;
- field labels used by all 100 templates;
- deterministic fallback boilerplate and verification/signature wording;
- discovery descriptions and document titles not already reviewed.

After review, add the approved strings, move a language from `BODY_ONLY_LANGUAGES` to
`FULLY_SUPPORTED_LANGUAGES`, update its registry support flag, and rerun both the 2,400-case
matrix and the real-provider baseline. A language is promoted only when its 100 matrix cells
and required exports pass without English-prose leakage.
